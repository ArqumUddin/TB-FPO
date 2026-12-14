"""Scores a trained policy over whole episodes, as trained or under a disturbance."""

import copy
import typing

import jax
import jax.numpy as jnp


class Push(typing.NamedTuple):
    """A sudden change of one root speed: which entry of qvel, by how many m/s, and every how many control steps."""

    dof: int
    speed: float
    every: int

    def apply(self, data, step):
        due = (step > 0) & (step % self.every == 0)
        return data.replace(qvel=data.qvel.at[..., self.dof].add(due * self.speed))


def with_friction(env, scale):
    """The same task with every sliding friction coefficient multiplied."""
    model, env = env.mjx_model, copy.copy(env)
    env._mjx_model = model.tree_replace({
        "geom_friction": model.geom_friction.at[:, 0].multiply(scale),
        "pair_friction": model.pair_friction.at[:, :2].multiply(scale)})
    return env


def rollout(env, act, key, num_envs, length, push=None, record=lambda data: ()):
    """Whole episodes for `act(obs, key)`, which gives a batch of actions."""
    key_reset, key_act = jax.random.split(key)
    state = jax.vmap(env.reset)(jax.random.split(key_reset, num_envs))

    def step(carry, inputs):
        (state, alive), (index, key) = carry, inputs
        if push:
            state = state.replace(data=push.apply(state.data, index))
        state = jax.vmap(env.step)(state, act(state.obs, key))
        return (state, alive * (1 - state.done)), (state.reward, alive, jax.vmap(record)(state.data))

    steps = (jnp.arange(length), jax.random.split(key_act, length))
    return jax.lax.scan(step, (state, jnp.ones(num_envs)), steps)[1]


def returns(env, act, key, num_envs, length, push=None):
    """One return per start state."""
    reward, alive, _ = rollout(env, act, key, num_envs, length, push)
    return (reward * alive).sum(axis=0)
