"""Plain FPO, which FPO++ replaces. It is here to check the trainer.

FPO has published scores on Playground and FPO++ has none, so the trainer is first
shown to reach FPO's scores with FPO's own objective. Follows
  https://github.com/akanazawa/fpo, commit 418c255, playground/ (Apache-2.0)
"""

import jax
import jax.numpy as jnp

from src.learners import flow


def matching_loss(params, settings, obs, action, tau, noise):
    """The error in the noise that the policy predicts, one value per stored pair."""
    # That error is tau times the error in the velocity. The authors average over
    # action dimensions, where flow.matching_loss divides by a square root.
    size = action.shape[-1]
    return flow.matching_loss(params, settings, obs, action, tau, noise) * tau**2 / size**0.5


def policy_loss(old_loss, new_loss, advantage, limits):
    """PPO's clipped objective, with one ratio per action from the averaged loss."""
    ratio = jnp.exp(jnp.mean(old_loss, axis=-1) - jnp.mean(new_loss, axis=-1))
    clipped = jnp.clip(ratio, 1 - limits.clip, 1 + limits.clip)
    return -jnp.mean(jnp.minimum(ratio * advantage, clipped * advantage))


def sample_tau(key, shape, settings):
    """Only the flow times that integration visits."""
    return jax.random.randint(key, shape, 0, settings.flow_steps) / settings.flow_steps
