"""Plain FPO, kept as the reference that the trainer is checked with."""

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_fpopp_training import CONFIG, SOLVED, Target

from tb_fpo import flow, fpo, fpopp

SETTINGS = flow.FlowSettings(hidden=(16, 16), activation="silu", output_scale=0.25, flow_steps=10)


def test_the_loss_is_the_error_in_the_predicted_noise():
    keys = jax.random.split(jax.random.PRNGKey(0), 4)
    params = flow.init(keys[0], SETTINGS, 4, 3)
    obs, action = jax.random.normal(keys[1], (5, 4)), jax.random.normal(keys[2], (5, 3))
    noise = jax.random.normal(keys[3], (5, 8, 3))
    t = jnp.tile(jnp.arange(1, 9) / 10, (5, 1))
    # As the authors write it: predict noise minus action, then solve for the noise.
    x_t = t[..., None] * noise + (1 - t[..., None]) * action[:, None]
    u = -flow.velocity(params, SETTINGS, jnp.tile(obs[:, None], (1, 8, 1)), x_t, 1 - t)
    expected = jnp.mean((noise - (x_t - t[..., None] * u + u)) ** 2, axis=-1)
    loss = fpo.matching_loss(params, SETTINGS, obs, action, 1 - t, noise)
    np.testing.assert_allclose(loss, expected, rtol=2e-5)


def test_one_ratio_per_action_from_the_averaged_loss():
    old, new = jnp.array([[1.0, 3.0]]), jnp.array([[1.5, 2.49]])
    limits = fpopp.Limits(clip=0.05, loss=20.0, log_ratio=10.0)
    ratio = np.exp(2.0 - 1.995)
    assert float(fpo.policy_loss(old, new, jnp.array([2.0]), limits)) == pytest.approx(-2 * ratio)
    # Past the clip range the gain stops for a good action.
    assert float(fpo.policy_loss(old + 1, new, jnp.array([2.0]), limits)) == pytest.approx(-2 * 1.05)


def test_the_trainer_learns_with_plain_fpo_and_reports_both_ways_of_acting():
    config = dataclasses.replace(CONFIG, objective="fpo", num_timesteps=512_000)
    last = fpopp.train(Target(), config, seed=0).curve[-1]
    assert last["return"] > SOLVED and last["sampled_return"] > SOLVED
    assert last["return"] != last["sampled_return"]


def test_an_unknown_objective_is_refused():
    with pytest.raises(ValueError, match="objective"):
        dataclasses.replace(CONFIG, objective="fpo2")
