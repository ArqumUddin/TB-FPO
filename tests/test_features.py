"""The numbers that describe how a task was done, and the distance between them."""

import itertools
import types

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco_playground._src import mjx_env

from tb_fpo import evaluation, features, fpopp, tasks

STEPS = 200
ALIVE = jnp.ones(STEPS)


def gait(phases, shift=0):
    """Four feet that are each down for half of a 20-step stride."""
    t = np.arange(STEPS)[:, None] + shift
    down = ((t + np.array(phases)) % 20 < 10).astype(float)
    return {"height": jnp.full(STEPS, 0.5), "tilt": jnp.zeros(STEPS), "speed": jnp.ones((STEPS, 2)),
            "foot_height": jnp.asarray(0.1 * (1 - down)), "foot_down": jnp.asarray(down)}


TROT, PACE = [0, 10, 10, 0], [0, 10, 0, 10]  # diagonal feet together, same-side feet together


def test_distance_is_the_root_mean_square_gap():
    assert float(features.distance(jnp.zeros(4), jnp.array([2.0, 0, 0, 0]))) == pytest.approx(1.0)


def test_the_same_gait_half_a_stride_later_looks_the_same():
    np.testing.assert_allclose(features.motion(gait(TROT), ALIVE), features.motion(gait(TROT, shift=10), ALIVE),
                               atol=1e-5)


def test_a_trot_and_a_pace_differ_only_in_which_feet_move_together():
    gap = np.abs(np.asarray(features.motion(gait(TROT), ALIVE) - features.motion(gait(PACE), ALIVE)))
    pairs = len(list(itertools.combinations(range(4), 2)))
    assert gap[-pairs:].max() == pytest.approx(1.0) and gap[:-pairs].max() < 1e-5


def test_steps_after_the_end_of_an_episode_are_ignored():
    g = gait(TROT)
    wild = {k: v.at[100:].set(99.0) for k, v in g.items()}
    alive = ALIVE.at[100:].set(0.0)
    np.testing.assert_allclose(features.motion(wild, alive), features.motion(g, alive), atol=1e-5)


def test_snapshots_are_evenly_spaced_and_include_the_end():
    g = jnp.arange(100.0)[:, None] * jnp.array([1.0, 10.0])
    np.testing.assert_array_equal(features.snapshots(4)(g, jnp.ones(100)),
                                  [24, 240, 49, 490, 74, 740, 99, 990])


@pytest.mark.parametrize("name, size", [("walker", 11), ("quadruped", 24), ("push_t", 30),
                                        ("xarm_reach", 24), ("point_mass", 16)])
def test_every_task_is_described_by_as_many_numbers_as_documented(name, size):
    env = tasks.load(name, 1 if name in ("walker", "quadruped") else None)
    act = lambda obs, key: jax.random.uniform(key, (3, env.action_size), minval=-1, maxval=1)
    _, psi = jax.jit(lambda k: features.episodes(name, env, act, k, 3, 40))(jax.random.PRNGKey(0))
    assert psi.shape == (3, size)
    assert np.isfinite(psi).all()


def test_the_two_routes_of_the_point_mass_are_far_apart():
    env = tasks.load("point_mass")

    def go(side):
        def act(obs, key):
            turn = jnp.where(obs[:, 0] < -0.2, side, jnp.where(obs[:, 0] > 0.2, -2 * obs[:, 1], 0.0))
            return jnp.stack([jnp.where(obs[:, 0] < 0.55, 0.6, 0.0), turn], axis=1)
        return features.episodes("point_mass", env, act, jax.random.PRNGKey(0), 4, 100)

    (left, psi_left), (right, psi_right) = go(1.0), go(-1.0)
    np.testing.assert_allclose(left, right, atol=0.1)  # the same return
    assert float(features.distance(psi_left, psi_right).min()) > 5 * float(features.distance(psi_left, psi_left[0]).max())


def test_spread_is_small_only_when_episodes_agree():
    same, split = jnp.ones((10, 4)), jnp.concatenate([jnp.zeros((5, 4)), jnp.ones((5, 4))])
    assert float(features.behavior(same)[1]) == 0
    z, spread = features.behavior(split)
    np.testing.assert_allclose(z, 0.5)
    assert float(spread) == pytest.approx(0.5)


def test_recording_does_not_change_the_returns():
    env = tasks.load("walker", 1, impl="jax")
    act = lambda obs, key: jnp.tanh(obs[:, :6])
    key = jax.random.PRNGKey(3)
    # Kept short: two differently compiled programs round differently, and a falling
    # walker soon amplifies that on a GPU.
    plain = evaluation.returns(env, act, key, 3, 10)
    np.testing.assert_allclose(features.episodes("walker", env, act, key, 3, 10)[0], plain, rtol=1e-3)


def test_random_rollouts_have_unit_variance_after_rescaling():
    env, key = tasks.load("point_mass"), jax.random.PRNGKey(0)
    scale = features.scales("point_mass", env, key, num_envs=64, length=100)
    again = features.random_episodes("point_mass", env, key, num_envs=64, length=100)
    np.testing.assert_allclose(np.std(again / scale, axis=0), 1.0, rtol=1e-3)


def test_an_entry_that_random_rollouts_never_change_is_refused(monkeypatch):
    # Dividing by 0 would make it the only entry that counts.
    stuck = jnp.stack([jnp.arange(8.0), jnp.ones(8)], axis=1)
    monkeypatch.setattr(features, "random_episodes", lambda *args: stuck)
    with pytest.raises(ValueError, match="entry 1"):
        features.scales("point_mass", None, None, 8, 100)


def test_random_rollouts_that_end_early_do_not_set_the_scale():
    # A few of Spot's random episodes end in a fall, and those few would otherwise
    # make up most of the variance.
    env = tasks.load("quadruped", 1)
    key = jax.random.PRNGKey(0)
    act = lambda obs, key: jax.random.uniform(key, (256, env.action_size), minval=-1, maxval=1)
    alive = evaluation.rollout(env, act, jax.random.split(key, 1)[0], 256, 300)[1]
    finished = int((alive[-1] > 0).sum())
    assert 0 < finished < 256
    assert len(features.random_episodes("quadruped", env, key, 256, 300)) == finished


def test_how_an_episode_began_does_not_count_once_the_robot_has_settled():
    g = gait(TROT)
    fallen = {**g, "height": g["height"].at[:60].set(0.1)}
    with_start = features.motion(fallen, ALIVE), features.motion(g, ALIVE)
    assert np.abs(np.asarray(with_start[0] - with_start[1])).max() > 0.05
    np.testing.assert_allclose(features.motion(fallen, ALIVE, settle=60), features.motion(g, ALIVE, settle=60), atol=1e-6)


def test_an_episode_that_ends_before_the_robot_settles_shows_no_behavior():
    psi = jnp.stack([features.motion(gait(TROT), ALIVE.at[n:].set(0.0), settle=60) for n in (200, 150, 40)])
    assert np.isnan(psi[2]).any()
    z, spread = features.behavior(psi)
    np.testing.assert_allclose(z, psi[:2].mean(axis=0), atol=1e-6)
    assert float(spread) < 0.1
    # With no episode left there is no behavior, so it can never join a cluster.
    z, spread = features.behavior(psi[2:])
    assert np.isinf(spread) and np.isfinite(z).all()


def stream(summary, g, done):
    """Feeds time-first records to a streamed feature. Returns psi and whether it was ready, per step and robot."""
    memory, rows = summary.start(jax.tree.map(lambda x: x[0], g)), []
    for t in range(len(done)):
        memory, psi, ready = summary.step(memory, jax.tree.map(lambda x: x[t], g), jnp.asarray(done[t], float))
        rows.append((np.asarray(psi), np.asarray(ready)))
    return tuple(np.stack(x) for x in zip(*rows))


def noisy_gaits(steps, robots, seed=0):
    rng = np.random.default_rng(seed)
    draw = lambda *shape: jnp.asarray(rng.normal(size=(steps, robots, *shape)), jnp.float32)
    return {"height": draw(), "tilt": draw(), "speed": draw(2), "heading": draw(), "foot_height": draw(4),
            "foot_down": (draw(4) > 0).astype(float)}


def ends(steps, robots, at=()):
    done = np.zeros((steps, robots))
    for step, robot in at:
        done[step, robot] = 1
    return done


def test_a_window_over_the_whole_episode_says_the_same_as_motion():
    g = noisy_gaits(40, 3)
    psi, ready = stream(features.Window(size=30, length=40, settle=10), g, ends(40, 3, [(39, 0), (39, 1), (39, 2)]))
    assert not ready[:-1].any() and ready[-1].all()
    for robot in range(3):
        whole = features.motion({k: v[:, robot] for k, v in g.items()}, jnp.ones(40), settle=10)
        np.testing.assert_allclose(psi[-1, robot], whole, rtol=1e-5, atol=1e-6)


def test_a_window_is_ready_once_it_is_full_of_steps_after_settling():
    g, summary = noisy_gaits(20, 1), features.Window(size=5, length=20, settle=8)
    psi, ready = stream(summary, g, ends(20, 1))
    assert ready[:, 0].tolist() == [False] * 12 + [True] * 8
    assert summary.count == 8  # what a whole episode is charged for
    last = features.motion({k: v[10:15, 0] for k, v in g.items()}, jnp.ones(5))
    np.testing.assert_allclose(psi[14, 0], last, rtol=1e-5, atol=1e-6)


def test_streamed_snapshots_are_those_of_the_episode():
    g = jnp.asarray(np.random.default_rng(0).normal(size=(23, 2, 3)), jnp.float32)
    psi, ready = stream(features.Snapshots(m=4, length=23), g, ends(23, 2, [(22, 0), (22, 1)]))
    assert not ready[:-1].any() and ready[-1].all()
    for robot in range(2):
        np.testing.assert_array_equal(psi[-1, robot], features.snapshots(4)(g[:, robot], jnp.ones(23)))


@pytest.mark.parametrize("summary", [features.Window(size=6, length=12, settle=3), features.Snapshots(m=3, length=12)])
def test_nothing_leaks_into_the_next_episode(summary):
    g = noisy_gaits(40, 2)
    g = g if isinstance(summary, features.Window) else g["foot_height"]
    # Robot 0 falls after 11 steps, with a full window, and then runs a whole episode.
    psi, ready = stream(summary, g, ends(40, 2, [(10, 0), (22, 0)]))
    after = jax.tree.map(lambda x: x[11:], g)
    alone, alone_ready = stream(summary, after, ends(29, 2, [(11, 0)]))
    np.testing.assert_array_equal(ready[11:, 0], alone_ready[:, 0])
    assert ready[11:, 0].any()
    np.testing.assert_array_equal(psi[11:, 0][ready[11:, 0]], alone[:, 0][alone_ready[:, 0]])


def test_an_episode_whose_start_was_never_seen_gives_no_snapshots():
    # A staggered robot's first episode ends early, at a time limit it did not reach by itself.
    g = jnp.ones((30, 1, 2))
    _, ready = stream(features.Snapshots(m=3, length=12), g, ends(30, 1, [(6, 0), (18, 0)]))
    assert np.flatnonzero(ready[:, 0]).tolist() == [18]


def test_snapshots_of_the_last_episode_are_hidden_from_the_next_one():
    g, summary = jnp.arange(1.0, 13.0)[:, None, None], features.Snapshots(m=2, length=6)
    memory, rows = summary.start(g[0]), []
    for t in range(12):
        memory = summary.step(memory, g[t], jnp.array([float(t == 5)]))[0]
        psi, over = summary.so_far(memory)
        rows.append([*np.asarray(psi[0]).tolist(), round(6 * float(over[0]))])
    # One row per step: the two snapshots so far, and the steps that the episode has had.
    assert rows == [[0, 0, 1], [0, 0, 2], [3, 0, 3], [3, 0, 4], [3, 0, 5], [0, 0, 0],
                    [0, 0, 1], [0, 0, 2], [9, 0, 3], [9, 0, 4], [9, 0, 5], [9, 12, 6]]


def test_broken_physics_spoils_only_the_windows_that_contain_it():
    g = noisy_gaits(20, 1)
    g["height"] = g["height"].at[7].set(jnp.nan)
    psi, ready = stream(features.Window(size=5, length=20), g, ends(20, 1))
    finite = np.isfinite(psi[:, 0]).all(axis=1)
    assert ready[4:, 0].all()
    assert np.flatnonzero(~finite[4:]).tolist() == [3, 4, 5, 6, 7]


def test_a_window_longer_than_the_episode_is_refused():
    with pytest.raises(ValueError, match="window"):
        features.Window(size=10, length=15, settle=6)


class Counter(mjx_env.MjxEnv):
    """Its physics state is the number of steps taken."""

    def __init__(self):
        pass

    def reset(self, rng):
        return mjx_env.State(jnp.zeros(1), jnp.zeros(1), jnp.zeros(()), jnp.zeros(()), {}, {})

    def step(self, state, action):
        return state.replace(data=state.data + 1, obs=state.data + 1)

    xml_path = mj_model = mjx_model = None
    action_size = 1


def test_the_last_state_of_an_episode_is_recorded_before_the_reset_hides_it():
    env = fpopp.training_env(features.Recorder(Counter(), lambda data: 10 * data),
                             types.SimpleNamespace(episode_length=5))
    state, seen = env.reset(jax.random.split(jax.random.PRNGKey(0), 2)), []
    for _ in range(7):
        state = env.step(state, jnp.zeros((2, 1)))
        seen.append((float(state.data[0, 0]), float(state.info["g"][0, 0])))
    assert seen == [(1, 10), (2, 20), (3, 30), (4, 40), (0, 50), (1, 10), (2, 20)]


@pytest.mark.parametrize("name, size, options", [("walker", 11, {"window": 4, "settle": 2}),
                                                 ("quadruped", 24, {"window": 4, "settle": 2}),
                                                 ("push_t", 30, {}), ("xarm_reach", 24, {}), ("point_mass", 16, {})])
def test_every_task_streams_the_feature_that_is_measured(name, size, options):
    env = tasks.load(name, 1 if name in ("walker", "quadruped") else None)
    length = 8
    wrapped = fpopp.training_env(features.recorded(name, env), types.SimpleNamespace(episode_length=length))
    summary = features.stream(name, length, **options)

    def step(carry, action):
        state, memory = carry
        state = wrapped.step(state, action)
        memory, psi, ready = summary.step(memory, state.info["g"], state.done)
        return (state, memory), (state.info["g"], psi, ready)

    @jax.jit
    def run(key):
        state = wrapped.reset(jax.random.split(key, 2))
        actions = jax.random.uniform(key, (length, 2, env.action_size), minval=-0.1, maxval=0.1)
        return jax.lax.scan(step, (state, summary.start(state.info["g"])), actions)[1]

    g, psi, ready = run(jax.random.PRNGKey(0))
    assert psi.shape == (length, 2, size) and np.asarray(ready)[-1].all()
    first = length - options["window"] if options else 0
    g = jax.tree.map(lambda x: x[first:, 0], g)
    np.testing.assert_allclose(psi[-1, 0], features.TASKS[name][1](g, jnp.ones(length - first)), rtol=1e-4, atol=1e-5)
