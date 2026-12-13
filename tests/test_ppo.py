"""The Gaussian PPO baseline goes through the same interface as FPO++."""

import jax
import pytest
from test_fpopp_training import Target

from tb_fpo import evaluation, ppo

SETTINGS = dict(num_timesteps=400_000, num_evals=3, num_envs=256, batch_size=64, num_minibatches=8,
                unroll_length=10, num_updates_per_batch=8, learning_rate=1e-3, entropy_cost=1e-3,
                discounting=0.95, reward_scaling=10.0, normalize_observations=True, num_eval_envs=64,
                episode_length=10, policy_hidden=[32, 32], value_hidden=[64, 64])


def test_ppo_learns_and_its_policy_can_be_scored_afterwards():
    curve, params = ppo.train(Target(), SETTINGS, seed=0)
    act = ppo.policy(Target(), SETTINGS, params)
    assert curve[0]["steps"] == 0 and curve[-1]["steps"] >= 400_000
    assert curve[-1]["return"] > 10 * curve[0]["return"]
    again = evaluation.returns(Target(), act, jax.random.PRNGKey(9), 256, 10).mean()
    assert float(again) == pytest.approx(curve[-1]["return"], abs=0.2)
