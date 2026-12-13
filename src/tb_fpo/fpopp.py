"""The FPO++ objective (Section 3.4 of the proposal).

policy_loss is ported to JAX from the authors' released code:
  https://github.com/amazon-far/fpo-control, commit 8f460e4,
  isaaclab_experiments/isaaclab_fpo/isaaclab_fpo/algorithms/fpo.py
That file carries this notice:
  Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION. All rights reserved.
  SPDX-License-Identifier: BSD-3-Clause
The license text is in licenses/BSD-3-Clause.txt.
"""

import dataclasses

import jax
import jax.numpy as jnp


@dataclasses.dataclass(frozen=True)
class Limits:
    clip: float
    # The proposal leaves these two out. The authors need them: without a limit,
    # one badly fitted action gives a ratio that swamps the whole batch.
    loss: float
    log_ratio: float


def policy_loss(old_loss, new_loss, advantage, limits):
    """The negated objective. Losses are (..., N), one column per stored pair."""
    advantage = advantage[..., None]
    log_ratio = jnp.minimum(old_loss, limits.loss) - jnp.minimum(new_loss, limits.loss)
    # The value is limited but the gradient passes through, so a pair at the
    # limit is still pulled back.
    limited = jnp.minimum(log_ratio, limits.log_ratio)
    ratio = jnp.exp(log_ratio + jax.lax.stop_gradient(limited - log_ratio))
    better = jnp.minimum(ratio * advantage,
                         jnp.clip(ratio, 1 - limits.clip, 1 + limits.clip) * advantage)
    worse = ratio * advantage - jnp.abs(advantage) / (2 * limits.clip) * (ratio - 1) ** 2
    # Averaged over the pairs, where the proposal sums. Only the overall scale
    # differs, and the authors' learning rate belongs to the average.
    return -jnp.mean(jnp.where(advantage > 0, better, worse))
