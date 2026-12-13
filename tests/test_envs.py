"""Environments load without the warnings that flood the log."""

import ctypes

import jax
from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType

from tb_fpo import envs


def _roll(env, num_envs=256, steps=30):
    step = jax.vmap(env.step)

    @jax.jit
    def rollout(state, key):
        def body(state, key):
            action = jax.random.uniform(key, (num_envs, env.action_size), minval=-1, maxval=1)
            return step(state, action), None
        return jax.lax.scan(body, state, jax.random.split(key, steps))[0]

    state = jax.jit(jax.vmap(env.reset))(jax.random.split(jax.random.PRNGKey(0), num_envs))
    jax.block_until_ready(rollout(state, jax.random.PRNGKey(1)))


def test_the_walkers_deliberate_solver_limit_prints_nothing(capfd):
    _roll(envs.load("WalkerWalk", "warp"))
    # The messages come from GPU kernels through C's stdout, which Python does
    # not flush.
    ctypes.CDLL(None).fflush(None)
    assert "limit reached" not in capfd.readouterr().out


def test_warnings_that_mean_dropped_contacts_stay_on():
    mask = OverflowType(envs.load("WalkerWalk", "warp").mjx_model.opt._impl.warn_overflow)
    for needed in (OverflowType.NEFC, OverflowType.NARROWPHASE, OverflowType.BROADPHASE):
        assert needed in mask


def test_the_jax_backend_still_loads():
    assert envs.load("WalkerWalk", "jax").action_size == 6
