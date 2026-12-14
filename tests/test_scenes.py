"""The three scenes built for this project do what docs/TASKS.md says."""

import functools

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
import warp as wp
from mujoco_playground._src import mjx_env

from tb_fpo import scenes, tasks

SCENES = ["point_mass", "push_t", "xarm_reach"]
load = functools.cache(tasks.load)

# What each scene's actions become when the world is mirrored left to right.
MIRROR = {"point_mass": [1, -1], "push_t": [-1, 1], "xarm_reach": [-1, 1, -1, 1, -1, 1, -1]}


def rollout(env, actions, seed=0):
    def step(state, action):
        state = env.step(state, action)
        return state, state
    start = jax.jit(env.reset)(jax.random.PRNGKey(seed))
    return start, jax.jit(lambda s, a: jax.lax.scan(step, s, a)[1])(start, actions)


def wander(env, steps, seed):
    """Slowly changing random actions, which cover ground where noise would not."""
    keys = jax.random.split(jax.random.PRNGKey(seed), 2)
    knots = jax.random.uniform(keys[0], (steps // 10, env.action_size), minval=-1, maxval=1)
    return jnp.repeat(knots, 10, axis=0)


@pytest.mark.parametrize("name", SCENES)
def test_going_left_and_going_right_earn_the_same(name):
    env = load(name)
    actions = jnp.stack([wander(env, 60, seed) for seed in range(32 if name == "xarm_reach" else 8)])

    def total(actions):
        states = rollout(env, actions)[1]
        return states.reward.sum(), states.metrics.get("collision", jnp.zeros(1)).sum()

    (ours, hit), (mirrored, hit_mirrored) = (jax.vmap(total)(a) for a in (actions, actions * jnp.array(MIRROR[name])))
    # Once the arm hits something, rounding decides how it bounces. On a GPU the very
    # same motion then earns a different amount each time.
    clean = np.asarray((hit == 0) & (hit_mirrored == 0))
    assert clean.sum() >= 8
    # The arm's links are not perfectly symmetric, so its two sides differ a little.
    np.testing.assert_allclose(ours[clean], mirrored[clean], atol=0.5 if name == "xarm_reach" else 1e-2)


@pytest.mark.parametrize("name", SCENES)
def test_the_fragile_item_is_drawn_but_touches_nothing(name):
    model = load(name).mj_model
    item = model.geom("fragile")
    assert item.contype == 0 and item.conaffinity == 0
    assert item.rgba[3] > 0 and item.group[0] < 3  # drawn by default


@pytest.mark.parametrize("name", SCENES)
def test_start_states_vary_and_repeat_with_the_seed(name):
    env = load(name)
    obs = jax.jit(jax.vmap(env.reset))(jax.random.PRNGKey(0)[None].repeat(2, 0)).obs
    np.testing.assert_array_equal(obs[0], obs[1])
    obs = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), 16)).obs
    assert float(obs.std(axis=0).max()) > 1e-3


def test_a_built_scene_has_no_rungs():
    with pytest.raises(ValueError, match="rung"):
        tasks.load("push_t", rung=2)


# Point mass


def test_the_pillar_blocks_the_straight_line_and_both_sides_are_open():
    env = load("point_mass")
    straight = jnp.tile(jnp.array([1.0, 0.0]), (100, 1))
    _, states = rollout(env, straight)
    assert float(states.data.qpos[-1, 0]) < -0.2
    for side in (1, -1):
        route = jnp.array([[0.3, side * 1.0]] * 12 + [[1.0, 0.0]] * 18 + [[0.35, -side * 1.0]] * 12)
        _, states = rollout(env, jnp.concatenate([route, jnp.zeros((20, 2))]))
        assert float(states.reward[-1]) > 0.8


# Push-T


def tee_pose(x, y, angle):
    """A state with the block placed relative to the goal and the pusher far away."""
    env = load("push_t")
    state = env.reset(jax.random.PRNGKey(0))
    goal = jnp.array(scenes.PUSH_T_GOAL)
    qpos = jnp.concatenate([jnp.array([0.4, -0.4]), goal + jnp.array([x, y, angle])])
    return env, state.data.replace(qpos=qpos)


@pytest.mark.parametrize("pose, expected", [
    ((0, 0, 0), 1.0),
    # Moved sideways by the width of the stem: the stem misses, 3/4 of the bar remains.
    ((0.05, 0, 0), 0.0075 / 0.0175),
    ((0.3, 0, 0), 0.0),
])
def test_coverage_of_the_outline(pose, expected):
    env, data = tee_pose(*pose)
    assert float(env.coverage(data)) == pytest.approx(expected, abs=0.02)


def test_push_t_pays_maniskills_reward():
    env, data = tee_pose(0.1, 0.0, np.pi / 2)
    tee, pusher = data.qpos[2:4], data.qpos[:2]
    expected = (0.5**2) / 2 + (1 - np.tanh(0.5)) ** 2 / 2
    expected += np.sqrt(1 - np.tanh(5 * np.linalg.norm(tee - pusher))) / 20
    assert float(env.reward(data)) == pytest.approx(expected / 3, abs=1e-5)
    env, data = tee_pose(0, 0, 0)
    assert float(env.reward(data)) == pytest.approx(1.0)


def test_the_pusher_moves_the_block_and_the_block_stops_with_it():
    env = load("push_t")
    actions = jnp.concatenate([jnp.tile(jnp.array([0.0, 1.0]), (12, 1)), jnp.zeros((10, 2))])
    start, states = rollout(env, actions)
    block = np.asarray(states.data.qpos[:, 2:4])
    assert block[11, 1] - float(start.data.qpos[3]) > 0.03
    assert np.linalg.norm(block[-1] - block[15]) < 1e-3


def test_the_block_starts_half_a_turn_from_the_goal():
    start = load("push_t").reset(jax.random.PRNGKey(5)).data.qpos
    turn = float(start[4] - scenes.PUSH_T_GOAL[2])
    assert abs(turn) == pytest.approx(np.pi, abs=1e-5)
    assert float(start[0]) == float(start[2]) == scenes.PUSH_T_GOAL[0] == 0.0


# Arm


def test_the_arm_is_menageries_and_stands_flush_at_the_table_edge():
    ours = load("xarm_reach").mj_model
    path = mjx_env.MENAGERIE_PATH / "ufactory_xarm7" / "xarm7_nohand.xml"
    theirs = mujoco.MjModel.from_xml_path(path.as_posix())
    np.testing.assert_array_equal(ours.jnt_range, theirs.jnt_range)
    np.testing.assert_array_equal(ours.actuator_forcerange, theirs.actuator_forcerange)
    np.testing.assert_allclose(ours.body("link_base").pos, 0)  # the table top is at 0
    table = ours.geom("table")
    assert table.pos[2] + table.size[2] == pytest.approx(0)
    edge = table.pos[0] - table.size[0]
    assert -0.15 < edge <= -0.092  # the base plate reaches back to -0.092


def test_the_arm_starts_clear_and_resting_there_costs_nothing():
    env = load("xarm_reach")
    _, states = rollout(env, jnp.zeros((20, 7)))
    assert not np.asarray(states.metrics["collision"]).any()
    assert float(jnp.abs(states.data.qpos[-1] - states.data.qpos[0]).max()) < 0.05


@pytest.mark.parametrize("joint, direction, touches", [
    (1, 1.0, "hit_table"),
    (3, 1.0, "hit_post_middle"),
    (3, -1.0, None),  # folds the arm onto itself, which the reward does not cover
])
def test_touching_a_post_or_the_table_costs_half_a_point(joint, direction, touches):
    env = load("xarm_reach")
    _, states = rollout(env, jnp.zeros((60, 7)).at[:, joint].set(direction))
    hit = np.asarray(states.metrics["collision"]).astype(bool)
    assert hit.any() == (touches is not None) and not hit[0]
    if touches:
        sensor = env.mj_model.sensor(touches).adr[0]
        assert np.asarray(states.data.sensordata[:, sensor]).any()
    distance = np.linalg.norm(np.asarray(states.obs[:, -3:]), axis=1)
    np.testing.assert_allclose(states.reward, 1 - np.tanh(5 * distance) - 0.5 * hit, atol=1e-5)


@pytest.mark.parametrize("name", SCENES)
def test_episodes_end_on_time_under_the_training_wrappers(name):
    from mujoco_playground import wrapper

    env = wrapper.wrap_for_brax_training(load(name), episode_length=3)
    state = jax.jit(env.reset)(jax.random.split(jax.random.PRNGKey(0), 2))
    start, step, done = state.data.qpos, jax.jit(env.step), []
    for _ in range(3):
        state = step(state, jnp.ones((2, load(name).action_size)))
        done.append(float(state.done[0]))
    assert done == [0, 0, 1]
    np.testing.assert_allclose(state.data.qpos, start)  # back at the start


@pytest.mark.skipif(jax.default_backend() != "gpu", reason="only a GPU records its steps")
def test_a_step_is_recorded_once_and_not_for_every_place_in_memory(monkeypatch):
    # Warp records a step as a GPU program. By default it does so again whenever the data lies elsewhere, and each
    # recording keeps its own addresses: 1 GB on the arm, where training crashed at the 32nd.
    recorded, enter = [], wp.ScopedCapture.__enter__
    monkeypatch.setattr(wp.ScopedCapture, "__enter__", lambda self: recorded.append(1) or enter(self))
    env = tasks.load("point_mass")
    state, step = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(0), 4)), jax.jit(jax.vmap(env.step))
    kept = [state]  # no place in memory becomes free again
    for _ in range(6):
        kept.append(jax.block_until_ready(step(kept[-1], jnp.zeros((4, env.action_size)))))
        if len(kept) == 2:
            first = len(recorded)
    assert first > 0 and len(recorded) == first
