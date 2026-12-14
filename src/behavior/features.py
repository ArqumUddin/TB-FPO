"""How a task was done: the feature vector psi of an episode and the distance D."""

import itertools
import typing

import jax
import jax.numpy as jnp
import numpy as np
from mujoco_playground import wrapper

from src.behavior import evaluation


def distance(z, other):
    return jnp.sqrt(jnp.mean((z - other) ** 2, axis=-1))


def behavior(psi):
    """A policy's behavior z and its spread, from one row per episode."""
    shown = jnp.isfinite(psi).all(axis=1)
    psi, n = jnp.where(shown[:, None], psi, 0.0), jnp.maximum(shown.sum(), 1)
    z = psi.sum(axis=0) / n
    spread = jnp.sqrt((shown * distance(psi, z) ** 2).sum() / n)
    return z, jnp.where(shown.any(), spread, jnp.inf)


def _instants(m, length):
    """After how many steps each of the m snapshots is taken."""
    return jnp.arange(1, m + 1) * length // m


def snapshots(m):
    """For start-to-finish tasks: g at m evenly spaced instants, the last at the end."""
    def summarize(g, alive, settle=0):
        return g[_instants(m, g.shape[0]) - 1].reshape(-1)
    return summarize


PAIRS = {"walker": [(0, 1)], "quadruped": [(1, 0), (3, 2)]}


def foot_length(name, env):
    """How long one foot is along the heading when it stands flat, in metres."""
    foot = env.mj_model.geom({"walker": "right_foot", "quadruped": "FR"}[name])
    return float(2 * foot.size[:2].sum())


def ahead(name, env):
    """How far along the robot's heading each foot is, per pair of feet and with the right one first."""
    model, pairs = env.mj_model, jnp.array(PAIRS[name])
    if name == "walker":
        feet = jnp.array([model.geom(f"{side}_foot").id for side in ("right", "left")])
        return lambda data: data.geom_xpos[feet, 0][pairs]
    body = model.body("body").id

    def measure(data):
        forward = data.xmat[body, :2, 0]
        return (data.site_xpos[env._feet_site_id, :2] @ (forward / jnp.linalg.norm(forward)))[pairs]
    return measure


def side(ahead, foot):
    """Per pair of feet 1 if the right one is ahead, -1 if the left one is, and 0 if they are level."""
    apart = ahead[..., 0] - ahead[..., 1]
    return jnp.where(jnp.abs(apart) < foot, 0.0, jnp.sign(apart))


def signals(g):
    """What a gait is averaged over, step by step. `finish` turns the averages into the feature."""
    feet = g["foot_height"].shape[-1]
    together = jnp.stack([g["foot_down"][..., i] == g["foot_down"][..., j]
                          for i, j in itertools.combinations(range(feet), 2)], axis=-1).astype(float)
    return {**g, "together": together, "height^2": g["height"] ** 2, "foot_height^2": g["foot_height"] ** 2}


def finish(mean):
    """The feature vector of a gait, from the mean of every signal."""
    def deviation(name):
        return jnp.sqrt(jnp.maximum(mean[f"{name}^2"] - mean[name] ** 2, 0.0))

    parts = [mean["height"], deviation("height"), mean["tilt"], mean["speed"]]
    parts += [mean["heading"]] if "heading" in mean else []
    parts += [mean["foot_height"], deviation("foot_height"), mean["foot_down"], mean["together"]]
    parts += [mean["side"]] if "side" in mean else []
    return jnp.concatenate([jnp.atleast_1d(p) for p in parts])


def momentary(g, psi):
    """What one step g of a gait does to the feature, for a gait that has the feature psi so far."""
    now, feet = finish(signals(g)), g["foot_height"].shape[-1]
    first = 3 + g["speed"].shape[-1] + ("heading" in g)
    mean = jnp.array([0, *range(first, first + feet)])
    deviation = jnp.array([1, *range(first + feet, first + 2 * feet)])
    s = psi[deviation]
    moved = ((now[mean] - psi[mean]) ** 2 - s**2) / (2 * jnp.where(s > 0, s, 1.0))
    return now.at[deviation].set(s + jnp.where(s > 0, moved, 0.0))


def motion(g, alive, settle=0):
    """For repeating motions: statistics over time, which do not depend on the phase."""
    g, alive = jax.tree.map(lambda x: x[settle:], g), alive[settle:]
    return finish(jax.tree.map(lambda x: jnp.tensordot(alive, x, axes=1) / alive.sum(), signals(g)))


class Seen(typing.NamedTuple):
    """What a streamed feature remembers about the episode that each robot is in."""

    age: jax.Array
    kept: typing.Any


def _older(seen, done):
    """The robots' ages at this step, and at the start of the next one."""
    age = seen.age + 1
    return age, jnp.where(done > 0, 0, age)


class Window:
    """The feature of a gait over the last `size` steps, for training (z_t in Section 5.2)."""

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
        kept = jax.tree.map(lambda x, new: jnp.concatenate([x[1:], new[None]]), seen.kept, signals(g))
        psi = jax.vmap(finish)(jax.tree.map(lambda x: x.mean(axis=0), kept))
        return Seen(next_age, kept), psi, age >= self.settle + self.size

    def momentary(self, seen, g, done, psi):
        """What this step adds to every robot's psi, who is charged for it, and for how many steps of an episode."""
        age, _ = _older(seen, done)
        return jax.vmap(momentary)(g, psi) - psi, age >= self.settle + self.size, self.count


class Snapshots:
    """The feature of a start-to-finish task, filled in as the episode passes its instants."""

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
        """As for a gait, but only the steps at which a snapshot is taken add anything."""
        age, _ = _older(seen, done)
        taken, m = age[:, None] == self.instants, len(self.instants)
        added = jnp.where(taken[..., None], g[:, None] - psi.reshape(len(g), m, -1), 0.0)
        return m * added.reshape(len(g), -1), taken.any(axis=1), m

    def so_far(self, seen):
        """psi as far as this episode has filled it, with 0 for the rest, and the share of the episode that is over."""
        taken = (seen.age[:, None] >= self.instants)[..., None]
        return jnp.where(taken, seen.kept, 0.0).reshape(len(seen.age), -1), seen.age / self.length


class Recorder(wrapper.Wrapper):
    """Keeps g(s) of every step in `info`."""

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
        low = data.geom_xpos[feet, 2] - jnp.abs(data.geom_xmat[feet, 2, 2]) * half_length - radius
        return {"height": data.xpos[torso, 2], "tilt": _angle(data.xmat[torso, 2, 2]),
                "speed": data.sensordata[speed : speed + 1], "foot_height": low,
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


SNAPSHOTS = {"push_t": 5, "xarm_reach": 8, "point_mass": 8}
TASKS = {"walker": (_walker, motion), "quadruped": (_spot, motion),
         "push_t": (_push_t, snapshots(SNAPSHOTS["push_t"])), "xarm_reach": (_hand, snapshots(SNAPSHOTS["xarm_reach"])),
         "point_mass": (lambda env: lambda data: data.qpos, snapshots(SNAPSHOTS["point_mass"]))}


def recorded(name, env):
    """The task with what its feature is made of kept in `info`, ready for training."""
    return Recorder(env, TASKS[name][0](env))


def stream(name, length, window=None, settle=0):
    """The task's feature for training on episodes of `length` steps. `window` is W, for gaits only."""
    return Snapshots(SNAPSHOTS[name], length) if name in SNAPSHOTS else Window(window, length, settle)


def episodes(name, env, act, key, num_envs, length):
    """Return and unscaled psi of whole episodes, one row per start state."""
    measure, summarize = TASKS[name]
    reward, alive, g = evaluation.rollout(env, act, key, num_envs, length, record=measure(env))
    return (reward * alive).sum(axis=0), jax.vmap(lambda g, a: summarize(g, a, 0), in_axes=1)(g, alive)


def random_episodes(name, env, key, num_envs, length, settle=0, batch=2048):
    """Unscaled psi of episodes in which every action is drawn evenly from its range."""
    measure, summarize = TASKS[name]

    def run(key, n):
        act = lambda obs, key: jax.random.uniform(key, (n, env.action_size), minval=-1, maxval=1)
        _, alive, g = evaluation.rollout(env, act, key, n, length, record=measure(env))
        return jax.vmap(lambda g, a: summarize(g, a, settle), in_axes=1)(g, alive), alive[-1] > 0

    sizes = [min(batch, num_envs - start) for start in range(0, num_envs, batch)]
    run, rows = jax.jit(run, static_argnums=1), []
    for key, n in zip(jax.random.split(key, len(sizes)), sizes):
        psi, finished = run(key, n)
        rows.append(np.asarray(psi)[np.asarray(finished)])
    return np.concatenate(rows)


def scales(name, env, key, num_envs, length, settle=0):
    """What every entry of psi is divided by: its standard deviation over random rollouts."""
    deviation = random_episodes(name, env, key, num_envs, length, settle).std(axis=0)
    if not deviation.all():
        raise ValueError(f"{name}: entry {int(np.flatnonzero(deviation == 0)[0])} never changes")
    return deviation
