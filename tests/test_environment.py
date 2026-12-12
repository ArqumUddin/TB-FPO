"""The installed environment is the one the project was set up around."""

import importlib.metadata as md

import jax
import jax.numpy as jnp
import pytest
from mujoco_playground import registry


def test_mujoco_is_4_0_and_mjx_matches_it():
    assert md.version("mujoco").startswith("4.0.")
    assert md.version("mujoco-mjx") == md.version("mujoco")


def test_jax_default_device_is_the_gpu():
    assert jax.devices()[0].platform == "gpu"


# Both backends are checked because they are separate physics implementations,
# and a version bump can break one while the other keeps working.
@pytest.mark.parametrize("impl", ["jax", "warp"])
def test_walker_steps_in_parallel_with_finite_reward(impl):
    env = registry.load("WalkerWalk", config_overrides={"impl": impl})
    keys = jax.random.split(jax.random.PRNGKey(0), 16)
    state = jax.jit(jax.vmap(env.reset))(keys)
    step = jax.jit(jax.vmap(env.step))
    for _ in range(5):
        state = step(state, jnp.full((16, env.action_size), 0.5))
    assert state.reward.shape == (16,)
    assert bool(jnp.isfinite(state.reward).all())
    assert bool(jnp.isfinite(state.obs).all())
