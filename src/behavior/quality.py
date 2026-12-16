"""Quality measures that no reward contains, except where docs/TASKS.md says that levels 2 and 3 pay for energy."""

import copy

import jax.numpy as jnp
import mujoco
import numpy as np
from mujoco import mjx

from src.tasks import envs
from src.tasks.scenes import POST_HEIGHT, POST_X


def energy_per_distance(power, speed, alive, dt):
    """Joules per metre over all episodes together. Inputs are per step, time first."""
    distance = (speed * alive).sum() * dt
    return jnp.where(distance > 0, (power * alive).sum() * dt / distance, jnp.nan)


def recovered(speed, alive, push_step, window, second):
    """Per episode, 1 if the robot is back to 80% of its old speed at the window's end."""
    before = speed[push_step - second : push_step].mean(axis=0)
    end = push_step + window
    after = speed[end - second : end].mean(axis=0)
    return ((after >= 0.8 * before) & (alive[end - 1] > 0)).astype(float)


def _over_episodes(gap, steps):
    """One number from one per episode and pair of feet. Every step that counts weighs the same."""
    known = ~jnp.isnan(gap)
    weight = steps[:, None] * known
    return (jnp.where(known, gap, 0.0) * weight).sum() / weight.sum()


def limp(down, lift, side, alive, settle, stride):
    """How unevenly the two feet of a pair are used: 0 is an even gait, 1 is hopping on one leg."""
    down, lift, side, alive = (jnp.asarray(x)[settle:] for x in (down, lift, side, alive))
    steps, on = alive.sum(axis=0), alive[..., None, None]
    duty = (down * on).sum(axis=0) / on.sum(axis=0)
    lead = (side * on[..., 0]).sum(axis=0) / on[..., 0].sum(axis=0)

    count = len(alive) // stride
    cut = lambda x: x[: count * stride].reshape(count, stride, *x.shape[1:])
    peaks = (cut(lift) * (1 - cut(down))).max(axis=1)
    whole = cut(alive).min(axis=1) > 0
    peaks = jnp.where(whole[..., None, None], peaks, jnp.nan)
    peak = jnp.nanmedian(peaks, axis=0) if count else jnp.full(duty.shape, jnp.nan)
    higher, gap = peak.max(axis=-1), jnp.abs(peak[..., 0] - peak[..., 1])
    share = jnp.where(higher == 0, 0.0, gap / higher)

    gaps = {"duty_gap": jnp.abs(duty[..., 0] - duty[..., 1]), "lift_gap": gap, "lift_gap_share": share,
            "lead_gap": jnp.abs(lead)}
    gaps = {name: _over_episodes(value, steps) for name, value in gaps.items()}
    return {**gaps, "limp": (gaps["duty_gap"] + gaps["lift_gap_share"] + gaps["lead_gap"]) / 3}


def with_payload(env, share):
    """The same task with extra weight on the torso, as a share of the robot's mass."""
    model = copy.deepcopy(env.mj_model)
    torso = 1
    old = model.body_mass[torso]
    model.body_mass[torso] = old + share * model.body_mass.sum()
    model.body_inertia[torso] *= model.body_mass[torso] / old
    mujoco.mj_setConst(model, mujoco.MjData(model))
    env = copy.copy(env)
    env._mj_model, env._mjx_model = model, mjx.put_model(model, impl=env.mjx_model.impl.value)
    return envs.quiet(env)


def arm_route(hand):
    """Where the hand last passes the middle post, from its positions over time."""
    passes = np.flatnonzero((hand[:-1, 0] < POST_X) & (hand[1:, 0] >= POST_X))
    if not len(passes):
        return "none"
    _, y, z = hand[passes[-1] + 1]
    return "over" if z > POST_HEIGHT else "left" if y > 0 else "right"


def _point_mass(model, qpos):
    goes_past = np.flatnonzero(qpos[:, 0] > 0)
    route = "none" if not len(goes_past) else "left" if qpos[goes_past[0], 1] > 0 else "right"
    item = model.geom("fragile")
    gap = np.linalg.norm(qpos - item.pos[:2], axis=1) - item.size[0] - model.geom("mass").size[0]
    return route, gap.min()


def _push_t(model, qpos):
    turned = qpos[-1, 4] - np.pi
    item = model.geom("fragile")
    gap = item.pos[0] - item.size[0] - qpos[:, 0] - model.geom("pusher").size[0]
    return "counterclockwise" if turned > 0 else "clockwise", gap.min()


def _arm(model, qpos):
    data, item = mujoco.MjData(model), model.geom("fragile").id
    links = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    hand, gap = [], np.inf
    for q in qpos:
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        hand.append(data.site("attachment_site").xpos.copy())
        gap = min(gap, *(mujoco.mj_geomDistance(model, data, g, item, 1.0, None) for g in links))
    return arm_route(np.array(hand)), gap


_SCENES = {"point_mass": _point_mass, "push_t": _push_t, "xarm_reach": _arm}


def route_and_clearance(name, env, qpos):
    """Per episode, from joint positions over time (T, episodes, nq)."""
    pairs = [_SCENES[name](env.mj_model, qpos[:, i]) for i in range(qpos.shape[1])]
    return [route for route, _ in pairs], np.array([gap for _, gap in pairs])
