"""The FPO++ trainer learns tasks whose best action is known."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from mujoco_playground._src import mjx_env

from tb_fpo import flow, fpopp

# GPU runs do not repeat exactly, and finished seeds were seen between -0.06 and
# -0.01, so the bar leaves room for that while staying far above doing nothing.
SOLVED = -0.1


class Target(mjx_env.MjxEnv):
    """Each step pays most for the action equal to the number observed.

    The best return is 0, and always acting 0 earns about -0.83 an episode.
    """

    def __init__(self, dict_obs=False):
        self._dict_obs = dict_obs

    def _obs(self, goal):
        return {"state": goal, "privileged_state": jnp.tile(goal, 2)} if self._dict_obs else goal

    def reset(self, rng):
        goal = jax.random.uniform(rng, (1,), minval=-0.5, maxval=0.5)
        return mjx_env.State(goal, self._obs(goal), jnp.zeros(()), jnp.zeros(()), {}, {"rng": rng})

    def step(self, state, action):
        reward = -jnp.sum((action - state.data) ** 2)
        rng, key = jax.random.split(state.info["rng"])
        goal = jax.random.uniform(key, (1,), minval=-0.5, maxval=0.5)
        return state.replace(data=goal, obs=self._obs(goal), reward=reward, info={**state.info, "rng": rng})

    xml_path = mj_model = mjx_model = None
    action_size = 1


class Delayed(Target):
    """The first action of a three-step episode is paid on the last step.

    Solved only if credit travels back through the critic and the advantages.
    """

    def reset(self, rng):
        data = jnp.zeros(2)  # step count, first action
        return mjx_env.State(data, data[:1], jnp.zeros(()), jnp.zeros(()), {}, {})

    def step(self, state, action):
        count, first = state.data
        first = jnp.where(count == 0, action[0], first)
        done = (count == 2).astype(float)
        data = jnp.array([count + 1, first])
        return state.replace(data=data, obs=data[:1], reward=-done * (first - 0.5) ** 2, done=done)


# FPO++ clips every stored pair on its own, so it moves in small steps: plain FPO
# solves these tasks in 20 iterations, and FPO++ needs several hundred.
CONFIG = fpopp.Config(
    flow=flow.FlowSettings(hidden=(32, 32), activation="silu", output_scale=0.25, flow_steps=10),
    critic_hidden=(64, 64), limits=fpopp.Limits(clip=0.05, loss=20.0, log_ratio=10.0),
    num_pairs=8, learning_rate=1e-3, max_grad_norm=1.0, discount=0.95, gae_lambda=0.95,
    reward_scaling=10.0, value_coef=0.25, num_envs=128, unroll_length=10, batch_size=64,
    num_minibatches=8, num_updates=8, num_timesteps=5_120_000, num_evals=3, num_eval_envs=64,
    episode_length=10)


def final_return(env, **changes):
    result = fpopp.train(env, dataclasses.replace(CONFIG, **changes), seed=0)
    return result.curve[0]["return"], result.curve[-1]["return"]


def test_learns_an_action_that_depends_on_the_observation():
    first, last = final_return(Target())
    assert first < -0.4
    assert last > SOLVED


def test_a_separate_critic_observation_is_used_when_the_task_has_one():
    _, last = final_return(Target(dict_obs=True), policy_obs="state", critic_obs="privileged_state")
    assert last > SOLVED


def test_credit_for_an_early_action_survives_a_real_termination():
    _, last = final_return(Delayed(), episode_length=50)
    assert last > -0.01


def test_evaluation_stops_counting_when_the_episode_ends():
    # The task pays at step 3 and then ends. Counting on past the end would add
    # the same payment again on every further step.
    first, _ = final_return(Delayed(), episode_length=50, num_timesteps=5_120)
    assert first > -(1.5**2)


def test_chunks_are_followed_by_the_observation_that_came_next():
    steps, envs, unroll = 6, 2, 3
    obs = jnp.arange((steps + 1) * envs, dtype=float).reshape(steps + 1, envs, 1)
    chunks = fpopp.split_chunks({"obs": obs[:-1]}, unroll)
    following = fpopp.following_obs(obs, unroll)
    np.testing.assert_array_equal(following[:, 0], chunks["obs"][:, -1, 0] + envs)


def test_steps_taken_are_reported_exactly():
    result = fpopp.train(Target(), dataclasses.replace(CONFIG, num_timesteps=10_240), seed=0)
    assert [p["steps"] for p in result.curve] == [0, 5120, 10240]


def test_a_batch_that_does_not_divide_among_the_robots_is_refused():
    with pytest.raises(ValueError, match="num_envs"):
        dataclasses.replace(CONFIG, num_envs=100)


class Clock(Target):
    """Observes how far into the episode it is, as the wrappers count it."""

    def reset(self, rng):
        state = super().reset(rng)
        return state.replace(data=jnp.zeros(1), obs=jnp.zeros(1))

    def step(self, state, action):
        now = state.data + 1
        return state.replace(data=now, obs=now, reward=jnp.zeros(()))


@pytest.mark.parametrize("staggered", [False, True])
def test_staggered_robots_reach_the_end_of_an_episode_at_different_times(staggered):
    config = dataclasses.replace(CONFIG, staggered=staggered, episode_length=50, num_envs=64)
    env = fpopp.training_env(Clock(), config)
    state = fpopp.first_states(env, config, jax.random.PRNGKey(0))
    step = jax.jit(env.step)
    ends = []
    for _ in range(50):
        state = step(state, jnp.zeros((64, 1)))
        ends.append(int(state.info["truncation"].sum()))
    assert sum(ends) == 64  # once each, whatever the order
    assert max(ends) == 64 if not staggered else max(ends) < 10
    # From then on every robot runs whole episodes again.
    for _ in range(49):
        state = step(state, jnp.zeros((64, 1)))
    assert float(state.obs.max()) == 49
