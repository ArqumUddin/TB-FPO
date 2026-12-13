"""The quality measures that no reward contains."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tb_fpo import quality, scenes, tasks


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
