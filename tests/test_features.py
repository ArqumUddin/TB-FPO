"""The numbers that describe how a task was done, and the distance between them."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tb_fpo import evaluation, features, tasks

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
