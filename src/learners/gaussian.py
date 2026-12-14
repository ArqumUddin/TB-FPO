"""A Gaussian policy trained by PPO (Section 3.1 of the proposal), in the place of the flow policy in fpopp.Trainer.

This is for the control "Gaussian", the complete method on this policy. Only plain PPO may stand beside its results, so
it is the same learner as that of ppo.py: Brax's policy, whose network also gives the standard deviations, Brax's loss,
and its settings in learners.yaml.
"""

import dataclasses
import inspect
import math

import jax
import jax.numpy as jnp
from brax.training.agents.ppo import train as brax_ppo

from src.learners import flow

MIN_DEVIATION = 0.001  # Brax's, which keeps the likelihood finite


@dataclasses.dataclass(frozen=True)
class Settings:
    hidden: tuple[int, ...]
    activation: str


def init(key, settings, obs_size, action_size):
    return flow.init_mlp(key, (obs_size, *settings.hidden, 2 * action_size))


def _mean_and_deviation(params, settings, obs):
    mean, raw = jnp.split(flow.mlp(params, settings.activation, obs), 2, axis=-1)
    return mean, jax.nn.softplus(raw) + MIN_DEVIATION


def act(params, settings, obs, noise):
    """The action that `noise` stands for (Eq. gauss), before squashing. Zero noise is the mean."""
    mean, deviation = _mean_and_deviation(params, settings, obs)
    return mean + deviation * noise


def surprise(params, settings, obs, action, tau, noise):
    """-log pi(a|s) of each action before squashing, where a flow policy has its flow matching loss.

    There is one column, as a likelihood needs no stored pairs. The squashing changes the likelihood of an action by
    the same factor for every policy, so it is left out: PPO only ever looks at the ratio of two of them.
    """
    mean, deviation = _mean_and_deviation(params, settings, obs)
    density = -0.5 * ((action - mean) / deviation) ** 2 - jnp.log(deviation) - 0.5 * math.log(2 * math.pi)
    return -density.sum(axis=-1, keepdims=True)


def entropy(params, settings, obs, noise):
    """The entropy of the squashed action, whose second part is estimated from the action that `noise` stands for."""
    mean, deviation = _mean_and_deviation(params, settings, obs)
    action = mean + deviation * noise
    squashing = 2 * (math.log(2) - action - jax.nn.softplus(-2 * action))  # log of the slope of tanh
    return (0.5 + 0.5 * math.log(2 * math.pi) + jnp.log(deviation) + squashing).sum(axis=-1)


def learner(ppo, staggered):
    """The PPO settings of learners.yaml under the names of fpopp.Config, as a dictionary like the ones of FPO++.

    What learners.yaml does not name, like the clip range, was Brax's default there and is here. `staggered` belongs to
    the method's short rounds and not to PPO, so it is that of FPO++.
    """
    if not ppo["normalize_observations"]:
        raise ValueError("fpopp.Trainer always normalizes the observations")
    s = {**{name: p.default for name, p in inspect.signature(brax_ppo.train).parameters.items()}, **ppo}
    names = {"discount": "discounting", "num_updates": "num_updates_per_batch", **{name: name for name in (
        "learning_rate", "max_grad_norm", "gae_lambda", "reward_scaling", "entropy_cost", "num_envs", "unroll_length",
        "batch_size", "num_minibatches", "num_timesteps", "num_evals", "num_eval_envs", "episode_length")}}
    return {
        "objective": "ppo", "flow": {"hidden": s["policy_hidden"], "activation": "silu"},
        "critic_hidden": s["value_hidden"], **{ours: s[theirs] for ours, theirs in names.items()},
        # The other two limits are for flow matching losses. PPO has none.
        "limits": {"clip": s["clipping_epsilon"], "loss": math.inf, "log_ratio": math.inf},
        "num_pairs": 1, "value_coef": 0.5 * s["vf_loss_coefficient"],  # Brax halves the squared error as well
        "staggered": staggered, **{name: s[name] for name in ("policy_obs", "critic_obs") if name in s}}
