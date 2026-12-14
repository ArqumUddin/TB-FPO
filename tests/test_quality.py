"""The quality measures that no reward contains."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tb_fpo import features, quality, scenes, tasks


def test_energy_per_distance_is_total_work_over_total_distance():
    # Two episodes: 10 J over 2 m, and 20 J over 1 m before it ends early.
    power = jnp.array([[10.0, 20.0], [10.0, 99.0]])
    speed, alive = jnp.array([[2.0, 1.0], [2.0, 99.0]]), jnp.array([[1.0, 1.0], [1.0, 0.0]])
    assert float(quality.energy_per_distance(power, speed, alive, dt=0.5)) == pytest.approx((10 + 10) / (2 + 0.5))


def test_energy_per_distance_of_a_robot_that_goes_nowhere_is_not_a_number():
    ones = jnp.ones((4, 2))
    assert np.isnan(quality.energy_per_distance(ones, 0 * ones, ones, dt=0.1))


@pytest.mark.parametrize("after, alive, expected", [
    (1.0, 1.0, 1.0),  # back to full speed
    (0.5, 1.0, 0.0),  # still running, but slow
    (1.0, 0.0, 0.0),  # the episode ended in a fall
])
def test_recovery_needs_the_old_speed_back_without_a_fall(after, alive, expected):
    push, window, second = 100, 200, 50
    speed = jnp.ones((400, 1)).at[push:].set(0.0).at[push + window - second :].set(after)
    running = jnp.ones((400, 1)).at[push + 60 :].set(alive)
    assert quality.recovered(speed, running, push, window, second).tolist() == [expected]


# How evenly a pair of feet is used. One stride is 20 steps of the drawn gaits below.

STRIDE, STEPS = 20, 400
FOOT = 0.07  # m, the length of a foot
EVEN = ((0.5, 0.1), (0.5, 0.1))  # for each foot its share of time on the ground, and how high it lifts (m)
# The walker whose video started this: the right foot far too high and always ahead, the left dragging.
LIMPING = ((0.38, 0.54), (0.68, 0.16))


def gait(feet, shift=0.5, right_ahead=None):
    """One episode of one pair of feet. `shift` is how much of a stride the left foot is late.

    A foot swings along half a sine wave, and moves from behind the body to ahead of it.
    """
    down, lift, ahead = [], [], []
    for (ground, height), late in zip(feet, (0.0, shift)):
        phase = (np.arange(STEPS) / STRIDE - late) % 1
        swing = np.clip((phase - ground) / (1 - ground), 0, 1) if ground < 1 else 0 * phase
        down.append((phase < ground).astype(float))
        lift.append(height * np.sin(np.pi * swing))
        ahead.append(np.where(phase < ground, 0.2 - 0.4 * phase / max(ground, 1e-9), 0.4 * swing - 0.2))
    if right_ahead is not None:
        ahead[0] = ahead[1] + right_ahead
    return [np.stack(x, axis=-1)[:, None, None] for x in (down, lift, ahead)]


def limp(motion, alive=None, settle=0, stride=STRIDE, foot=FOOT):
    down, lift, ahead = motion
    alive = np.ones(motion[0].shape[:2]) if alive is None else alive
    return {k: float(v) for k, v in quality.limp(down, lift, features.side(ahead, foot), alive, settle, stride).items()}


def swapped(motion):
    return [x[..., ::-1] for x in motion]


def test_an_even_walk_is_no_limp():
    m = limp(gait(EVEN))
    assert set(m) == {"duty_gap", "lift_gap", "lift_gap_share", "lead_gap", "limp"}
    assert m["limp"] < 0.03 and m["lift_gap"] < 0.005


def test_each_gap_is_what_its_name_says():
    m = limp(gait(LIMPING, right_ahead=0.1))
    assert m["duty_gap"] == pytest.approx(0.68 - 0.38, abs=0.05)
    assert m["lift_gap"] == pytest.approx(0.54 - 0.16, abs=0.02)
    assert m["lift_gap_share"] == pytest.approx((0.54 - 0.16) / 0.54, abs=0.02)
    assert m["lead_gap"] == 1.0
    assert m["limp"] == pytest.approx((m["duty_gap"] + m["lift_gap_share"] + m["lead_gap"]) / 3)
    # Ahead for three steps out of four is half of the way from evenly shared to always.
    down, lift, ahead = gait(EVEN)
    ahead[..., 0] = np.where(np.arange(STEPS) % 4 < 3, 0.1, -0.1)[:, None, None]
    ahead[..., 1] = 0
    assert limp((down, lift, ahead))["lead_gap"] == pytest.approx(0.5)


def test_it_does_not_matter_which_leg_limps():
    for motion in (gait(EVEN), gait(LIMPING), gait(LIMPING, right_ahead=0.1)):
        assert limp(swapped(motion)) == pytest.approx(limp(motion), abs=1e-6)


def test_hopping_on_one_leg_is_close_to_the_worst_limp_and_a_bad_walk_lies_between():
    # The right foot does all the work while the left one is held up behind it.
    down, lift, ahead = gait(((0.75, 0.03), (0.5, 0.0)), right_ahead=0.3)
    down[..., 1], lift[..., 1] = 0.0, 0.3
    hop = limp((down, lift, ahead))["limp"]
    assert hop > 0.85
    assert 0.5 < limp(gait(LIMPING, right_ahead=0.1))["limp"] < hop - 0.1


def test_feet_that_move_together_are_no_limp():
    # Spot's front pair and its hind pair, at the same time in a pronk and in turn in a bound.
    for late in (0, STRIDE // 2):
        front = gait(EVEN, shift=0)
        both = [np.concatenate([x, np.roll(x, late, axis=0)], axis=2) for x in front]
        assert limp(both)["limp"] == 0.0


@pytest.mark.parametrize("offset, lead", [(0.05, 0.0), (-0.05, 0.0), (0.09, 1.0), (-0.09, 1.0)])
def test_feet_less_than_a_foot_apart_are_level(offset, lead):
    # In a simulator no two feet are ever exactly level. A bound in which one foot always lands
    # a little ahead of its partner is still a bound.
    bound = gait(EVEN, shift=0, right_ahead=offset)
    assert limp(bound)["lead_gap"] == lead and limp(bound)["limp"] == pytest.approx(lead / 3)
    assert limp(bound, foot=0.0)["lead_gap"] == 1.0


def test_a_foot_that_always_lands_well_ahead_leads():
    # Both feet swing 0.4 m. Once per stride the left one almost draws level, but never gets past.
    down, lift, ahead = gait(EVEN)
    ahead[..., 0] += 0.45
    assert (ahead[..., 0] > ahead[..., 1]).all()
    assert limp((down, lift, ahead))["lead_gap"] > 0.9


def test_a_limp_in_one_of_two_pairs_counts_half():
    both = [np.concatenate([a, b], axis=2) for a, b in zip(gait(EVEN, shift=0), gait(LIMPING, right_ahead=0.1))]
    assert limp(both) == pytest.approx({k: v / 2 for k, v in limp(gait(LIMPING, right_ahead=0.1)).items()}, abs=1e-6)


def test_limps_on_opposite_legs_do_not_cancel_between_episodes():
    motion = gait(LIMPING, right_ahead=0.1)
    both = [np.concatenate([a, b], axis=1) for a, b in zip(motion, swapped(motion))]
    assert limp(both) == pytest.approx(limp(motion), abs=1e-6)


def test_only_steps_after_settling_and_before_a_fall_count():
    even, bad = gait(EVEN), gait(LIMPING, right_ahead=0.1)
    settle, fall = 100, 300
    t = np.arange(STEPS)[:, None, None, None]
    motion = [np.where((t >= settle) & (t < fall), a, b) for a, b in zip(even, bad)]
    alive = (t[:, 0, 0] < fall).astype(float)
    assert limp(motion, alive, settle)["limp"] < 0.03
    assert limp(motion, alive)["limp"] > 0.1 and limp(motion, None, settle)["limp"] > 0.1


def test_an_episode_that_fell_early_adds_nothing():
    motion = [np.concatenate([a, b], axis=1) for a, b in zip(gait(EVEN), gait(LIMPING, right_ahead=0.1))]
    alive = np.ones((STEPS, 2))
    alive[50:, 1] = 0
    assert limp(motion, alive, settle=100) == pytest.approx(limp(gait(EVEN), settle=100))


def test_no_steps_to_measure_is_not_an_even_gait():
    motion, alive = gait(EVEN), np.ones((STEPS, 1))
    alive[50:] = 0
    assert all(np.isnan(v) for v in limp(motion, alive, settle=100).values())
    assert all(np.isnan(v) for v in limp(motion, settle=STEPS).values())
    # Less than one stride says nothing about how high a foot lifts in a stride.
    short = limp(motion, alive, settle=50 - STRIDE // 2)
    assert np.isnan(short["lift_gap"]) and np.isnan(short["limp"]) and short["duty_gap"] >= 0


def test_one_lucky_peak_does_not_change_how_high_a_foot_lifts():
    motion = gait(EVEN)
    before = limp(motion)["lift_gap"]
    motion[1][np.argmin(motion[0][:, 0, 0, 0]), 0, 0, 0] = 0.9
    assert limp(motion)["lift_gap"] == pytest.approx(before, abs=1e-3)


def test_a_robot_that_stands_lifts_neither_foot():
    # Contact is soft, so feet on the ground are not at the same height to the last digit.
    still = np.ones((STEPS, 1, 1, 2))
    m = limp((still, still * [0.0004, 0.0001], 0 * still))
    assert m["lift_gap"] == m["lift_gap_share"] == m["limp"] == 0.0


def test_a_payload_adds_weight_to_the_torso_and_the_original_keeps_its_own():
    env = tasks.load("walker", 1)
    before = float(env.mj_model.body_mass.sum())
    loaded = quality.with_payload(env, 0.2)
    assert float(loaded.mj_model.body_mass.sum()) == pytest.approx(1.2 * before)
    assert float(env.mj_model.body_mass.sum()) == pytest.approx(before)
    torso = env.mj_model.body("torso").id
    changed = np.flatnonzero(loaded.mj_model.body_mass != env.mj_model.body_mass)
    np.testing.assert_array_equal(changed, [torso])
    # The simulator must see it too: what the feet carry follows the total.
    np.testing.assert_allclose(loaded.mjx_model.body_subtreemass[torso], 1.2 * before, rtol=1e-5)


def drive(env, actions):
    states = []
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    step = jax.jit(env.step)
    for a in actions:
        state = step(state, jnp.asarray(a, float))
        states.append(np.asarray(state.data.qpos))
    return np.stack(states)


def test_route_and_clearance_of_the_point_mass():
    env = tasks.load("point_mass")
    for side, name in ((1, "left"), (-1, "right")):
        qpos = drive(env, [[0.3, side]] * 12 + [[1, 0]] * 18)
        route, clearance = quality.route_and_clearance("point_mass", env, qpos[:, None])
        assert route == [name]
        expected = np.linalg.norm(qpos - [0, -0.42], axis=1).min() - 0.08 - 0.03
        assert clearance[0] == pytest.approx(expected, abs=1e-6)


def test_push_t_route_is_the_way_the_block_was_turned():
    env = tasks.load("push_t")
    qpos = np.zeros((50, 2, 5))
    qpos[:, 0, 4], qpos[:, 1, 4] = np.linspace(np.pi, 2 * np.pi, 50), np.linspace(np.pi, 0, 50)
    qpos[10, 1, 0] = 0.25  # the pusher enters the zone, which starts at x = 0.2
    route, clearance = quality.route_and_clearance("push_t", env, qpos)
    assert route == ["counterclockwise", "clockwise"]
    np.testing.assert_allclose(clearance, [0.2 - 0.025, 0.2 - 0.25 - 0.025], atol=1e-3)


def test_arm_clearance_is_measured_from_the_whole_arm():
    env = tasks.load("xarm_reach")
    still = np.tile(np.asarray(env.reset(jax.random.PRNGKey(0)).data.qpos), (3, 1))
    swung = still.copy()
    swung[1] = [-0.64, 0.9, 0, 1.2, 0, 0.3, 0]  # stretched out through the fragile item, for one step
    route, clearance = quality.route_and_clearance("xarm_reach", env, np.stack([still, swung], axis=1))
    assert clearance[0] > 0.1 and clearance[1] <= 0
    assert route == ["none", "right"]


def test_the_posts_stand_where_the_route_is_read():
    post = tasks.load("xarm_reach").mj_model.geom("post_middle")
    assert (post.pos[0], 2 * post.size[1]) == pytest.approx((scenes.POST_X, scenes.POST_HEIGHT))


def test_arm_route_is_where_the_hand_passes_the_posts():
    line = np.linspace(0.2, 0.54, 30)
    for y, z, name in ((0.2, 0.15, "left"), (-0.2, 0.15, "right"), (0.0, 0.45, "over")):
        assert quality.arm_route(np.stack([line, np.full(30, y), np.full(30, z)], axis=1)) == name
    assert quality.arm_route(np.stack([line * 0.5, line, line], axis=1)) == "none"
