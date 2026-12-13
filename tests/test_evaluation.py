"""Policies are scored over whole episodes, also under a push or changed friction."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco_playground._src import mjx_env

from tb_fpo import evaluation, tasks

STILL = lambda obs, key: jnp.zeros((obs["state"] if isinstance(obs, dict) else obs).shape[:-1] + (6,))


class Countdown(mjx_env.MjxEnv):
    """Pays 1 a step and ends after as many steps as the start state says."""

    def __init__(self):
        pass

    def reset(self, rng):
        left = jax.random.randint(rng, (), 1, 6).astype(float)
        return mjx_env.State(left, left[None], jnp.zeros(()), jnp.zeros(()), {}, {})

    def step(self, state, action):
        left = state.data - 1
        return state.replace(data=left, obs=left[None], reward=jnp.ones(()), done=(left <= 0).astype(float))

    xml_path = mj_model = mjx_model = None
    action_size = 1


def test_nothing_is_counted_after_an_episode_ends():
    env, key = Countdown(), jax.random.PRNGKey(0)
    act = lambda obs, key: jnp.zeros((*obs.shape[:-1], 1))
    lengths = jax.vmap(env.reset)(jax.random.split(jax.random.split(key)[0], 64)).data
    np.testing.assert_array_equal(evaluation.returns(env, act, key, 64, length=20), lengths)
    assert set(np.unique(lengths)) == {1, 2, 3, 4, 5}


def test_the_push_changes_only_the_chosen_speed_at_the_chosen_steps():
    push = evaluation.Push(dof=1, speed=-1.5, every=10)
    data = tasks.load("walker", 1, impl="jax").reset(jax.random.PRNGKey(0)).data
    for step, expected in [(0, 0.0), (5, 0.0), (10, -1.5), (15, 0.0), (20, -1.5)]:
        change = np.asarray(push.apply(data, step).qvel - data.qvel)
        assert change[1] == pytest.approx(expected)
        assert np.count_nonzero(change) == (expected != 0)


@pytest.mark.parametrize("name", ["walker", "quadruped"])
def test_friction_is_scaled_without_touching_the_original(name):
    env = tasks.load(name, 1, impl="jax")
    before = np.array(env.mjx_model.geom_friction), np.array(env.mjx_model.pair_friction)
    slippery = evaluation.with_friction(env, 0.5).mjx_model
    np.testing.assert_allclose(slippery.geom_friction[:, 0], before[0][:, 0] * 0.5)
    np.testing.assert_allclose(slippery.pair_friction[:, :2], before[1][:, :2] * 0.5)
    np.testing.assert_array_equal(env.mjx_model.geom_friction, before[0])


def test_the_simulator_uses_the_changed_friction_where_the_feet_touch():
    # Read from the contacts and not from the model, since a pair's friction overrides
    # that of its geoms. How far a robot slides is no test: it falls, and rounding
    # decides which way.
    env = tasks.load("walker", 1, impl="jax")

    def sliding(env):
        state = jax.jit(env.reset)(jax.random.PRNGKey(1))
        # The walker starts in the air and lands within 40 steps.
        state = jax.jit(lambda s: jax.lax.scan(lambda s, _: (env.step(s, jnp.zeros(6)), None), s, length=40)[0])(state)
        contact = state.data._impl.contact
        return np.unique(np.asarray(contact.friction[:, :2])[np.asarray(contact.dist) < 0])

    normal = sliding(env)
    assert len(normal) and (normal > 0).all()
    np.testing.assert_allclose(sliding(evaluation.with_friction(env, 0.2)), 0.2 * normal, rtol=1e-5)

