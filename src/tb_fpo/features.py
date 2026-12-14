"""How a task was done: the feature vector psi of an episode and the distance D.

Section 4.2 of the proposal. docs/TASKS.md lists the entries for every task.
"""

import itertools
import typing

import jax
import jax.numpy as jnp
import numpy as np
from mujoco_playground import wrapper

from tb_fpo import evaluation


def distance(z, other):
    return jnp.sqrt(jnp.mean((z - other) ** 2, axis=-1))


def behavior(psi):
    """A policy's behavior z and its spread, from one row per episode.

    Episodes that ended before the robot settled have no psi and are left out. A policy
    with no other kind has infinite spread, which means no behavior.
    """
    shown = jnp.isfinite(psi).all(axis=1)
    psi, n = jnp.where(shown[:, None], psi, 0.0), jnp.maximum(shown.sum(), 1)
    z = psi.sum(axis=0) / n
    spread = jnp.sqrt((shown * distance(psi, z) ** 2).sum() / n)
    return z, jnp.where(shown.any(), spread, jnp.inf)


def _instants(m, length):
    """After how many steps each of the m snapshots is taken.

    The start is left out, as it is the same for every policy. The last one is the end.
    """
    return jnp.arange(1, m + 1) * length // m


def snapshots(m):
    """For start-to-finish tasks: g at m evenly spaced instants, the last at the end."""
    def summarize(g, alive, settle=0):
        return g[_instants(m, g.shape[0]) - 1].reshape(-1)
    return summarize


# The right and the left foot of every pair, as places in the order of `foot_height`.
PAIRS = {"walker": [(0, 1)], "quadruped": [(1, 0), (3, 2)]}


def foot_length(name, env):
    """How long one foot is along the heading when it stands flat, in metres."""
    foot = env.mj_model.geom({"walker": "right_foot", "quadruped": "FR"}[name])
    # The walker's foot is a capsule that lies along the heading, with a radius and half the
    # length between its two round ends. Spot's is a ball, for which that second number is 0.
    return float(2 * foot.size[:2].sum())


def ahead(name, env):
    """How far along the robot's heading each foot is, per pair of feet and with the right one first."""
    model, pairs = env.mj_model, jnp.array(PAIRS[name])
    if name == "walker":
        feet = jnp.array([model.geom(f"{side}_foot").id for side in ("right", "left")])
        # It cannot turn, so forward is always the x axis of the world. The torso's own axis
        # would point up or backward when the walker scoots on its back.
        return lambda data: data.geom_xpos[feet, 0][pairs]
    body = model.body("body").id

    def measure(data):
        forward = data.xmat[body, :2, 0]
        return (data.site_xpos[env._feet_site_id, :2] @ (forward / jnp.linalg.norm(forward)))[pairs]
    return measure


def side(ahead, foot):
    """Per pair of feet 1 if the right one is ahead, -1 if the left one is, and 0 if they are level.

    Feet are never exactly level in a simulator. Without the length of a foot as the limit, a
    bound in which one foot always lands a little ahead would count as a limp.
    """
    apart = ahead[..., 0] - ahead[..., 1]
    return jnp.where(jnp.abs(apart) < foot, 0.0, jnp.sign(apart))


def signals(g):
    """What a gait is averaged over, step by step. `finish` turns the averages into the feature."""
    feet = g["foot_height"].shape[-1]
    # What each foot does alone is the same in a trot and a pace, or in walking and
    # hopping. Only the timing between feet separates them.
    together = jnp.stack([g["foot_down"][..., i] == g["foot_down"][..., j]
                          for i, j in itertools.combinations(range(feet), 2)], axis=-1).astype(float)
    # The squares are there for the deviations.
    return {**g, "together": together, "height^2": g["height"] ** 2, "foot_height^2": g["foot_height"] ** 2}


def finish(mean):
    """The feature vector of a gait, from the mean of every signal."""
    def deviation(name):
        # Never negative, but rounding can take it just below 0.
        return jnp.sqrt(jnp.maximum(mean[f"{name}^2"] - mean[name] ** 2, 0.0))

    parts = [mean["height"], deviation("height"), mean["tilt"], mean["speed"]]
    parts += [mean["heading"]] if "heading" in mean else []
    parts += [mean["foot_height"], deviation("foot_height"), mean["foot_down"], mean["together"]]
    # Which foot leads, and how steadily. It has a sign, so that a limp on the left and one on
    # the right are two behaviors. It was added last and stays last: what was measured before
    # is the rest of the vector.
    parts += [mean["side"]] if "side" in mean else []
    return jnp.concatenate([jnp.atleast_1d(p) for p in parts])


def momentary(g, psi):
    """What one step g of a gait does to the feature, for a gait that has the feature psi so far.

    It is linear in `signals`, and its mean over an episode is the feature of that episode to first order.
    """
    now, feet = finish(signals(g)), g["foot_height"].shape[-1]  # a single step has no deviations yet
    first = 3 + g["speed"].shape[-1] + ("heading" in g)
    mean = jnp.array([0, *range(first, first + feet)])
    deviation = jnp.array([1, *range(first + feet, first + 2 * feet)])
    s = psi[deviation]
    # Around the mean m, a step at x moves the deviation s by ((x - m)^2 - s^2) / 2s. Where nothing has moved
    # so far, s has no slope.
    moved = ((now[mean] - psi[mean]) ** 2 - s**2) / (2 * jnp.where(s > 0, s, 1.0))
    return now.at[deviation].set(s + jnp.where(s > 0, moved, 0.0))


def motion(g, alive, settle=0):
    """For repeating motions: statistics over time, which do not depend on the phase.

    The first `settle` steps are left out. The walker starts in a random pose and often
    has to get up first, which says how the episode began and not how the robot walks.
    """
    g, alive = jax.tree.map(lambda x: x[settle:], g), alive[settle:]
    return finish(jax.tree.map(lambda x: jnp.tensordot(alive, x, axes=1) / alive.sum(), signals(g)))


class Seen(typing.NamedTuple):
    """What a streamed feature remembers about the episode that each robot is in."""

    age: jax.Array  # steps since the robot's last reset
    kept: typing.Any


def _older(seen, done):
    """The robots' ages at this step, and at the start of the next one."""
    # The wrappers have a clock too, but a staggered robot starts with that one moved.
    age = seen.age + 1
    return age, jnp.where(done > 0, 0, age)


class Window:
    """The feature of a gait over the last `size` steps, for training (z_t in Section 5.2).

    Ready at every step from the moment the window is full of steps after `settle`.
    `count` is how many such steps a whole episode has.
    """

    def __init__(self, size, length, settle=0):
        if settle + size > length:
            raise ValueError(f"a window of {size} steps after {settle} does not fit in an episode of {length}")
        self.size, self.settle, self.count = size, settle, length - settle - size + 1

    def start(self, g):
        robots = len(jax.tree.leaves(g)[0])
        return Seen(jnp.zeros(robots, int), jax.tree.map(lambda x: jnp.zeros((self.size, *x.shape)), signals(g)))

    def step(self, seen, g, done):
        """Takes one step of every robot. Returns the memory, psi, and who has a psi."""
        age, next_age = _older(seen, done)
        # Steps of the last episode stay in here after a reset. They are all pushed out
        # by the time the robot is old enough. The means are taken anew at every step,
        # so that one broken step is forgotten once it has left the window.
        kept = jax.tree.map(lambda x, new: jnp.concatenate([x[1:], new[None]]), seen.kept, signals(g))
        psi = jax.vmap(finish)(jax.tree.map(lambda x: x.mean(axis=0), kept))
        return Seen(next_age, kept), psi, age >= self.settle + self.size

    def momentary(self, seen, g, done, psi):
        """For every robot what this step alone adds to a psi, who is charged for it, and for how many steps of an
        episode that is so. The mean over these steps is the change of psi, to first order."""
        age, _ = _older(seen, done)
        return jax.vmap(momentary)(g, psi) - psi, age >= self.settle + self.size, self.count


class Snapshots:
    """The feature of a start-to-finish task, filled in as the episode passes its instants.

    Ready on the last step only, and only if the robot was seen from its first step on.
    """

    count = 1

    def __init__(self, m, length):
        self.length, self.instants = length, _instants(m, length)

    def start(self, g):
        return Seen(jnp.zeros(len(g), int), jnp.zeros((len(g), len(self.instants), g.shape[-1])))

    def step(self, seen, g, done):
        """Takes one step of every robot. Returns the memory, psi, and who has a psi."""
        age, next_age = _older(seen, done)
        kept = jnp.where((age[:, None] == self.instants)[..., None], g[:, None], seen.kept)
        return Seen(next_age, kept), kept.reshape(len(g), -1), (done > 0) & (age == self.length)

    def momentary(self, seen, g, done, psi):
        """As for a gait, but only the steps at which a snapshot is taken add anything, each to its own part of psi."""
        age, _ = _older(seen, done)
        taken, m = age[:, None] == self.instants, len(self.instants)
        added = jnp.where(taken[..., None], g[:, None] - psi.reshape(len(g), m, -1), 0.0)
        return m * added.reshape(len(g), -1), taken.any(axis=1), m

    def so_far(self, seen):
        """psi as far as this episode has filled it, with 0 for the rest, and the share of the episode that is over."""
        taken = (seen.age[:, None] >= self.instants)[..., None]  # what is kept beyond these is of the last episode
        return jnp.where(taken, seen.kept, 0.0).reshape(len(seen.age), -1), seen.age / self.length


class Recorder(wrapper.Wrapper):
    """Keeps g(s) of every step in `info`.

    On the step that ends an episode, the training wrappers replace the physics state by
    the start of the next one, but leave `info` alone. So this goes inside them.
    """

    def __init__(self, env, measure):
        super().__init__(env)
        self._measure = measure

    def reset(self, rng):
        return self._record(self.env.reset(rng))

    def step(self, state, action):
        return self._record(self.env.step(state, action))

    def _record(self, state):
        return state.replace(info={**state.info, "g": self._measure(state.data)})


def _walker(env):
    model = env.mj_model
    torso = model.body("torso").id
    feet = jnp.array([model.geom("right_foot").id, model.geom("left_foot").id])
    radius, half_length = model.geom_size[model.geom("right_foot").id, :2]
    speed = model.sensor("torso_subtreelinvel").adr[0]
    places, foot = ahead("walker", env), foot_length("walker", env)

    def measure(data):
        # The lowest point of each foot, which is a capsule along its own z axis.
        low = data.geom_xpos[feet, 2] - jnp.abs(data.geom_xmat[feet, 2, 2]) * half_length - radius
        return {"height": data.xpos[torso, 2], "tilt": _angle(data.xmat[torso, 2, 2]),
                "speed": data.sensordata[speed : speed + 1], "foot_height": low,
                # The model has no contact sensor. 1 cm allows for soft contact.
                "foot_down": (low < 0.01).astype(float), "side": side(places(data), foot)}
    return measure


def _spot(env):
    model = env.mj_model
    contact = jnp.array([model.sensor(i).adr[0] for i in env._feet_floor_found_sensor])
    places, foot = ahead("quadruped", env), foot_length("quadruped", env)

    def measure(data):
        speed = env.get_local_linvel(data)[:2]
        return {"height": data.qpos[2], "tilt": _angle(env.get_gravity(data)[-1]), "speed": speed,
                "heading": speed[0] / (jnp.linalg.norm(speed) + 1e-6),
                "foot_height": data.site_xpos[env._feet_site_id, 2],
                "foot_down": (data.sensordata[contact] > 0).astype(float), "side": side(places(data), foot)}
    return measure


def _angle(cosine):
    return jnp.arccos(jnp.clip(cosine, -1.0, 1.0))


def _push_t(env):
    return lambda data: jnp.concatenate([data.qpos[:4], jnp.cos(data.qpos[4:5]), jnp.sin(data.qpos[4:5])])


def _hand(env):
    site = env.mj_model.site("attachment_site").id
    return lambda data: data.site_xpos[site]


SNAPSHOTS = {"push_t": 5, "xarm_reach": 8, "point_mass": 8}  # m
TASKS = {"walker": (_walker, motion), "quadruped": (_spot, motion),
         "push_t": (_push_t, snapshots(SNAPSHOTS["push_t"])), "xarm_reach": (_hand, snapshots(SNAPSHOTS["xarm_reach"])),
         "point_mass": (lambda env: lambda data: data.qpos, snapshots(SNAPSHOTS["point_mass"]))}


def recorded(name, env):
    """The task with what its feature is made of kept in `info`, ready for training."""
    return Recorder(env, TASKS[name][0](env))


def stream(name, length, window=None, settle=0):
    """The task's feature for training on episodes of `length` steps. `window` is W, for gaits only."""
    return Snapshots(SNAPSHOTS[name], length) if name in SNAPSHOTS else Window(window, length, settle)


def episodes(name, env, act, key, num_envs, length, push=None, settle=0):
    """Return and unscaled psi of whole episodes, one row per start state."""
    measure, summarize = TASKS[name]
    reward, alive, g = evaluation.rollout(env, act, key, num_envs, length, push, measure(env))
    return (reward * alive).sum(axis=0), jax.vmap(lambda g, a: summarize(g, a, settle), in_axes=1)(g, alive)


def random_episodes(name, env, key, num_envs, length, settle=0, batch=2048):
    """Unscaled psi of episodes in which every action is drawn evenly from its range.

    Episodes that end early are left out. Few of Spot's do, but a fall is so unlike the
    rest that those few made up to 91% of an entry's variance.
    """
    measure, summarize = TASKS[name]

    def run(key, n):
        act = lambda obs, key: jax.random.uniform(key, (n, env.action_size), minval=-1, maxval=1)
        _, alive, g = evaluation.rollout(env, act, key, n, length, record=measure(env))
        return jax.vmap(lambda g, a: summarize(g, a, settle), in_axes=1)(g, alive), alive[-1] > 0

    # In batches, as all robots share one contact buffer of limited size.
    sizes = [min(batch, num_envs - start) for start in range(0, num_envs, batch)]
    run, rows = jax.jit(run, static_argnums=1), []
    for key, n in zip(jax.random.split(key, len(sizes)), sizes):
        psi, finished = run(key, n)
        rows.append(np.asarray(psi)[np.asarray(finished)])
    return np.concatenate(rows)


def scales(name, env, key, num_envs, length, settle=0):
    """What every entry of psi is divided by: its standard deviation over random rollouts.

    Meant to be measured once per task and stored. Measured again on other rollouts, it
    would shift every distance, and delta with it.
    """
    deviation = random_episodes(name, env, key, num_envs, length, settle).std(axis=0)
    if not deviation.all():
        raise ValueError(f"{name}: entry {int(np.flatnonzero(deviation == 0)[0])} never changes")
    return deviation
