"""Every reward the learners are trained on: that of each task, which all methods share, and what a method adds to it.
RePPO is the one method whose extra lives elsewhere, as it adds to the advantage and not to the reward (`RePPO.learn` in
src/method/reppo.py). The hidden utility that the judge grades (`utility` in configs/rounds.yaml, `judge.utility`) is
not a reward and never reaches a learner. docs/TASKS.md says what each term means."""

import jax.numpy as jnp
from mujoco_playground._src.dm_control_suite import walker

WALKER_SPEED = walker.WALK_SPEED
WALKER_PENALTY = 0.05

SPOT_TASK = ("tracking_lin_vel", "tracking_ang_vel")
SPOT_GENERIC = ("torques", "action_rate", "energy")

POINT_MASS_GOAL = (0.6, 0.0)
PUSH_T_GOAL = (0.0, 0.12, 0.0)
PUSH_T_SUCCESS = 0.90


def walker_task(speed):
    """Walker, level 1. `speed` is the forward speed of the body's center of mass."""
    return (5 * jnp.clip(speed / WALKER_SPEED, 0, 1) + 1) / 6


def walker_light(speed, action, last_act):
    """Walker, level 2: level 1 less WALKER_PENALTY times the effort and the change of the action, each from 0 to 1."""
    effort = jnp.mean(action**2)
    change = jnp.mean(((action - last_act) / 2) ** 2)
    return walker_task(speed) - WALKER_PENALTY * (effort + change)


def walker_shaped(env, data, action, info, metrics):
    """Walker, level 3: the shipped reward, (3 * standing + upright) / 4 times (5 * move + 1) / 6. Its formula stays in
    the playground, `PlanarWalker._get_move_reward` in mujoco_playground/_src/dm_control_suite/walker.py."""
    return walker.PlanarWalker._get_move_reward(env, data, action, info, metrics)


def spot_terms(level, shipped):
    """The terms of the shipped reward that Spot keeps on a level, at their shipped coefficients. The others get 0.
    `Joystick._get_reward` in mujoco_playground/_src/locomotion/spot/joystick.py has every term, and `Joystick.step`
    pays clip(dt * sum of coefficient * term, 0, 10000)."""
    return {1: SPOT_TASK, 2: SPOT_TASK + SPOT_GENERIC, 3: tuple(shipped)}[level]


def point_mass(qpos):
    """Point mass: 1 at the goal, down to 0 at a distance of 1.2 and beyond."""
    distance = jnp.linalg.norm(qpos - jnp.array(POINT_MASS_GOAL))
    return 1 - jnp.clip(distance / 1.2, 0, 1)


def push_t(qpos, coverage):
    """Push-T: the reward of ManiSkill's PushT-v1 (Apache-2.0, commit bbf04bd) over 3, and 1 once the block covers
    PUSH_T_SUCCESS of the outline (`PushT.coverage`). `qpos` is the pusher's x and y and the block's x, y and angle."""
    pusher, block = qpos[:2], qpos[2:4]
    goal = jnp.array(PUSH_T_GOAL)
    turned = ((jnp.cos(qpos[4] - goal[2]) + 1) / 2) ** 2 / 2
    placed = (1 - jnp.tanh(5 * jnp.linalg.norm(block - goal[:2]))) ** 2 / 2
    close = jnp.sqrt(1 - jnp.tanh(5 * jnp.linalg.norm(block - pusher))) / 20
    return jnp.where(coverage >= PUSH_T_SUCCESS, 3.0, turned + placed + close) / 3


def xarm_reach(to_target, collision):
    """The arm: how close the hand is to the target, less half a point while the arm touches the table or a post."""
    reach = 1 - jnp.tanh(5 * jnp.linalg.norm(to_target))
    return reach - 0.5 * collision


def kernel_bonus(weight, P, ready, count):
    """Our push, b_t = -(beta / T_gamma) P_k(z), on a step whose feature z is ready, else 0 (`spacing.Bonus`). `weight`
    is beta of the label k, `P` is `spacing.charge`, and `count` is how often an episode is charged, T_gamma."""
    return -jnp.where(ready, weight * P, 0.0) / count


def linear_bonus(due, paid, P, charged, weight, steps, K):
    """Our push delivered along its slope (`spacing.LinearBonus`, end of Section 5.2). A charged step adds
    -weight * P / steps to what the episode is due. It is paid what it is due, but never less than minus the allowance
    weight * (K - 1), and what was paid stays paid if the allowance shrinks. Gives what is due, what is paid so far, and
    this step's pay."""
    due = due - jnp.where(charged, weight * P, 0.0) / steps
    allowance = weight * (K - 1)
    now = jnp.clip(due, jnp.minimum(-allowance, paid), 0.0)
    return due, now, now - paid


def trained_on(reward, reward_scaling, bonus=None, truncation=None, values=None):
    """What FPO++ learns from per step (`fpopp.Trainer`): r_t + b_t, times reward_scaling. On a step that a time limit
    ends, the critic's value V(s, k) stands in for r_t, as the next observation is of another episode. The bonus of that
    step is kept, as the three scenes have no other."""
    reward = reward * reward_scaling
    if bonus is None:
        return reward
    return jnp.where(truncation > 0, values, reward) + bonus * reward_scaling


def smerl(reward, on, alpha, indicator, log_q, K):
    """SMERL's reward (Kumar et al., Eq. 5): r + alpha * 1[J_k >= J* - epsilon] * (log q(k | s') + log K) while its push
    is on. `SMERL.finish` works out the indicator, before `trained_on`. A log q that is not a number adds nothing."""
    recognized = log_q + jnp.log(K)
    return reward + on * alpha * indicator * jnp.where(jnp.isfinite(recognized), recognized, 0.0)
