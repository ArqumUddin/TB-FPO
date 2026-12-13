"""How a task was done: the feature vector psi of an episode and the distance D.

Section 4.2 of the proposal. docs/TASKS.md lists the entries for every task.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np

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


def snapshots(m):
    """For start-to-finish tasks: g at m evenly spaced instants, the last at the end."""
    def summarize(g, alive, settle=0):
        # The start is left out. It is the same for every policy.
        return g[jnp.arange(1, m + 1) * g.shape[0] // m - 1].reshape(-1)
    return summarize


def motion(g, alive, settle=0):
    """For repeating motions: statistics over time, which do not depend on the phase.

    The first `settle` steps are left out. The walker starts in a random pose and often
    has to get up first, which says how the episode began and not how the robot walks.
    """
    g, alive = jax.tree.map(lambda x: x[settle:], g), alive[settle:]

    def mean(x):
        return jnp.tensordot(alive, x, axes=1) / alive.sum()

    def deviation(x):
        # Never negative, but rounding can take it just below 0.
        return jnp.sqrt(jnp.maximum(mean(x**2) - mean(x) ** 2, 0.0))

    feet = g["foot_height"].shape[-1]
    # What each foot does alone is the same in a trot and a pace, or in walking and
    # hopping. Only the timing between feet separates them.
    together = jnp.stack([g["foot_down"][:, i] == g["foot_down"][:, j]
                          for i, j in itertools.combinations(range(feet), 2)], axis=-1).astype(float)
    parts = [mean(g["height"]), deviation(g["height"]), mean(g["tilt"]), mean(g["speed"])]
    parts += [mean(g["heading"])] if "heading" in g else []
    parts += [mean(g["foot_height"]), deviation(g["foot_height"]), mean(g["foot_down"]), mean(together)]
    return jnp.concatenate([jnp.atleast_1d(p) for p in parts])


def _walker(env):
    model = env.mj_model
    torso = model.body("torso").id
    feet = jnp.array([model.geom("right_foot").id, model.geom("left_foot").id])
    radius, half_length = model.geom_size[model.geom("right_foot").id, :2]
    speed = model.sensor("torso_subtreelinvel").adr[0]

    def measure(data):
        # The lowest point of each foot, which is a capsule along its own z axis.
        low = data.geom_xpos[feet, 2] - jnp.abs(data.geom_xmat[feet, 2, 2]) * half_length - radius
        return {"height": data.xpos[torso, 2], "tilt": _angle(data.xmat[torso, 2, 2]),
                "speed": data.sensordata[speed : speed + 1], "foot_height": low,
                # The model has no contact sensor. 1 cm allows for soft contact.
                "foot_down": (low < 0.01).astype(float)}
    return measure


def _spot(env):
    model = env.mj_model
    contact = jnp.array([model.sensor(i).adr[0] for i in env._feet_floor_found_sensor])

    def measure(data):
        speed = env.get_local_linvel(data)[:2]
        return {"height": data.qpos[2], "tilt": _angle(env.get_gravity(data)[-1]), "speed": speed,
                "heading": speed[0] / (jnp.linalg.norm(speed) + 1e-6),
                "foot_height": data.site_xpos[env._feet_site_id, 2],
                "foot_down": (data.sensordata[contact] > 0).astype(float)}
    return measure


def _angle(cosine):
    return jnp.arccos(jnp.clip(cosine, -1.0, 1.0))


def _push_t(env):
    return lambda data: jnp.concatenate([data.qpos[:4], jnp.cos(data.qpos[4:5]), jnp.sin(data.qpos[4:5])])


def _hand(env):
    site = env.mj_model.site("attachment_site").id
    return lambda data: data.site_xpos[site]


TASKS = {"walker": (_walker, motion), "quadruped": (_spot, motion), "push_t": (_push_t, snapshots(5)),
         "xarm_reach": (_hand, snapshots(8)), "point_mass": (lambda env: lambda data: data.qpos, snapshots(8))}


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
