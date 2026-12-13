"""Everything the census needs to know about one finished policy."""

import collections

import jax
import jax.numpy as jnp
import numpy as np

from tb_fpo import evaluation, features, quality

ROBOTS = ("walker", "quadruped")


def power(data):
    """Watts over all joints. Braking costs effort too, so it does not count as negative."""
    return jnp.abs(data.qfrc_actuator * data.qvel).sum(axis=-1)


def _forward_speed(name, env):
    record = features.TASKS[name][0](env)
    return lambda data: record(data)["speed"][0]


def policy(name, env, make_act, key, length, settings, scale, push=None):
    """`make_act(env)` gives the policy for a task, also for one whose robot was changed."""
    n = settings["episodes"]
    record, summarize = features.TASKS[name]
    robot = name in ROBOTS
    forward = _forward_speed(name, env) if robot else None

    @jax.jit
    def plain(key):
        extra = (lambda d: (power(d), forward(d))) if robot else (lambda d: d.qpos)
        g_of = record(env)
        reward, alive, (g, more) = evaluation.rollout(env, make_act(env), key, n, length,
                                                      record=lambda d: (g_of(d), extra(d)))
        return (reward * alive).sum(axis=0), jax.vmap(summarize, in_axes=1)(g, alive), alive, more

    returns, psi, alive, more = plain(key)
    z, spread = features.behavior(psi / scale)
    result = {"return": float(returns.mean()), "z": np.asarray(z).tolist(), "spread": float(spread)}
    if not robot:
        routes, clearance = quality.route_and_clearance(name, env, np.asarray(more))
        return {**result, "routes": dict(collections.Counter(routes)), "clearance": float(clearance.min())}

    result["energy_per_distance"] = float(quality.energy_per_distance(*more, alive, env.dt))
    for label, changed in (("friction_return", evaluation.with_friction(env, settings["friction"])),
                           ("payload_return", quality.with_payload(env, settings["payload"]))):
        result[label] = float(jax.jit(lambda k: evaluation.returns(changed, make_act(changed), k, n, length))(key).mean())

    # One push: the episode ends before a second one would come.
    r = settings["recovery"]
    at, window, second = r["push_step"], round(r["within"] / env.dt), round(r["averaged_over"] / env.dt)
    if window > at:  # the last step simulated is at + window - 1
        raise ValueError(f"a second push at step {2 * at} would fall inside the recovery window")
    once = push._replace(every=at)
    _, alive, speed = jax.jit(lambda k: evaluation.rollout(env, make_act(env), k, n, at + window, once, forward))(key)
    result["recovery"] = float(quality.recovered(speed, alive, at, window, second).mean())
    return result
