"""Everything the census needs to know about one finished policy."""

import collections

import jax
import jax.numpy as jnp
import numpy as np

from tb_fpo import evaluation, features, quality, scenes

ROBOTS = ("walker", "quadruped")
# The right and the left foot of every pair, as places in the order of `features`.
_PAIRS = {"walker": [(0, 1)], "quadruped": [(1, 0), (3, 2)]}

# What `measurer` gives for every task, for the robots and for the scenes.
_ALWAYS = {"return", "z", "spread"}
_ROBOT = {"energy_per_distance", "recovery", "friction_return", "payload_return", "duty_gap", "lift_gap",
          "lift_gap_share", "lead_gap", "limp", "torso_height", "torso_tilt"}
_SCENE = {"solved", "routes", "clearance"}


def quantities(name, whole=False):
    """The names of all that `measurer` gives, to tell a complete result from an older one."""
    return _ALWAYS | (_ROBOT if name in ROBOTS else _SCENE) | ({"whole_episode"} if whole else set())


def power(data):
    """Watts over all joints. Braking costs effort too, so it does not count as negative."""
    return jnp.abs(data.qfrc_actuator * data.qvel).sum(axis=-1)


def _solved(name, env, reached):
    """Whether the state an episode ends in counts as having done the task."""
    if name == "push_t":
        return lambda d: env.coverage(d) >= scenes.PUSH_T_SUCCESS
    if name == "xarm_reach":
        return lambda d: jnp.linalg.norm(env._to_target(d)) <= reached
    return lambda d: jnp.linalg.norm(d.qpos - jnp.array(scenes.POINT_MASS_GOAL)) <= reached


def _forward_speed(name, env):
    record = features.TASKS[name][0](env)
    return lambda data: record(data)["speed"][0]


def foot_length(name, env):
    """How long one foot is along the heading when it stands flat, in metres."""
    foot = env.mj_model.geom({"walker": "right_foot", "quadruped": "FR"}[name])
    # The walker's foot is a capsule that lies along the heading, with a radius and half the
    # length between its two round ends. Spot's is a ball, for which that second number is 0.
    return float(2 * foot.size[:2].sum())


def feet(name, env):
    """What a limp is measured from, per pair of feet and with the right one first."""
    record, pairs, model = features.TASKS[name][0](env), jnp.array(_PAIRS[name]), env.mj_model
    if name == "walker":
        ground, geoms = 0.0, jnp.array([model.geom(f"{side}_foot").id for side in ("right", "left")])

        def ahead(data):
            # It cannot turn, so forward is always the x axis of the world. The torso's own
            # axis would point up or backward when the walker scoots on its back.
            return data.geom_xpos[geoms, 0]
    else:
        # Its feet are measured at the middle of a ball.
        ground, body = model.geom("FR").size[0], model.body("body").id

        def ahead(data):
            forward = data.xmat[body, :2, 0]
            return data.site_xpos[env._feet_site_id, :2] @ (forward / jnp.linalg.norm(forward))

    def measure(data):
        g = record(data)
        return {"down": g["foot_down"][pairs], "lift": g["foot_height"][pairs] - ground, "ahead": ahead(data)[pairs]}
    return measure


def posture(height, tilt, alive, settle):
    """Mean torso height (m) and tilt (degrees) over the steps that a limp is measured on."""
    alive = alive[settle:]
    mean = lambda x: float((x[settle:] * alive).sum() / alive.sum())  # nan without any step
    return {"torso_height": mean(height), "torso_tilt": float(np.degrees(mean(tilt)))}


def measurer(name, env, make_act, length, settings, scale, push=None, settle=0, whole_scale=None):
    """Compiles the measurements of one task once. Returns `measure(params, key)`.

    `make_act(env, params)` gives the policy for a task, also for one whose robot was
    changed. Taking the parameters as an input is what lets hundreds of policies share
    one compiled simulator.

    `whole_scale` also gives the behavior as it was measured at first, with the start of
    every episode included and in the units of that time.
    """
    n, robot = settings["episodes"], name in ROBOTS
    record, summarize = features.TASKS[name]
    g_of = record(env)
    forward = _forward_speed(name, env) if robot else None
    solved = None if robot else _solved(name, env, settings["reached"])
    feet_of = feet(name, env) if robot else None
    extra = ((lambda d: (power(d), forward(d), feet_of(d), (g_of(d)["height"], g_of(d)["tilt"]))) if robot
             else (lambda d: (d.qpos, solved(d))))

    @jax.jit
    def plain(params, key):
        reward, alive, (g, more) = evaluation.rollout(env, make_act(env, params), key, n, length,
                                                      record=lambda d: (g_of(d), extra(d)))
        psi = [jax.vmap(lambda g, a: summarize(g, a, skip), in_axes=1)(g, alive) for skip in (settle, 0)]
        return (reward * alive).sum(axis=0), psi, alive, more

    if robot:
        r, stride, foot = settings["recovery"], round(settings["stride"] / env.dt), foot_length(name, env)
        at, window, second = r["push_step"], round(r["within"] / env.dt), round(r["averaged_over"] / env.dt)
        # One push: the episode ends before a second one would come.
        if window > at:  # the last step simulated is at + window - 1
            raise ValueError(f"a second push at step {2 * at} would fall inside the recovery window")
        once = push._replace(every=at)
        pushed = jax.jit(lambda params, key: evaluation.rollout(env, make_act(env, params), key, n, at + window,
                                                                once, forward)[1:])

        def scored_on(changed):
            return jax.jit(lambda params, key: evaluation.returns(changed, make_act(changed, params), key, n, length))
        changes = {"friction_return": scored_on(evaluation.with_friction(env, settings["friction"])),
                   "payload_return": scored_on(quality.with_payload(env, settings["payload"]))}

    def measure(params, key):
        returns, (psi, whole), alive, more = plain(params, key)
        z, spread = features.behavior(psi / scale)
        result = {"return": float(returns.mean()), "z": np.asarray(z).tolist(), "spread": float(spread)}
        if whole_scale is not None:
            z, spread = features.behavior(whole / whole_scale)
            result["whole_episode"] = {"z": np.asarray(z).tolist(), "spread": float(spread)}
        if not robot:
            qpos, done = map(np.asarray, more)
            routes, clearance = quality.route_and_clearance(name, env, qpos)
            return {**result, "solved": float(done[-1].mean()), "routes": dict(collections.Counter(routes)),
                    "clearance": float(clearance.min())}
        watts, speed, gait, torso = more
        result["energy_per_distance"] = float(quality.energy_per_distance(watts, speed, alive, env.dt))
        uneven = quality.limp(**gait, alive=alive, settle=settle, stride=stride, foot=foot)
        result.update({k: float(v) for k, v in uneven.items()})
        result.update(posture(*torso, alive, settle))
        result.update({label: float(score(params, key).mean()) for label, score in changes.items()})
        alive, speed = pushed(params, key)
        return {**result, "recovery": float(quality.recovered(speed, alive, at, window, second).mean())}
    return measure
