"""Everything the census needs to know about one finished policy."""

import collections

import jax
import jax.numpy as jnp
import numpy as np

from tb_fpo import evaluation, features, quality, scenes

ROBOTS = ("walker", "quadruped")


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
    extra = (lambda d: (power(d), forward(d))) if robot else (lambda d: (d.qpos, solved(d)))

    @jax.jit
    def plain(params, key):
        reward, alive, (g, more) = evaluation.rollout(env, make_act(env, params), key, n, length,
                                                      record=lambda d: (g_of(d), extra(d)))
        psi = [jax.vmap(lambda g, a: summarize(g, a, skip), in_axes=1)(g, alive) for skip in (settle, 0)]
        return (reward * alive).sum(axis=0), psi, alive, more

    if robot:
        r = settings["recovery"]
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
        result["energy_per_distance"] = float(quality.energy_per_distance(*more, alive, env.dt))
        result.update({label: float(score(params, key).mean()) for label, score in changes.items()})
        alive, speed = pushed(params, key)
        return {**result, "recovery": float(quality.recovered(speed, alive, at, window, second).mean())}
    return measure
