"""The FPO++ loss gives the same numbers as the authors' released code."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tb_fpo import flow, fpopp

REFERENCE = np.load(Path(__file__).parent / "data" / "fpopp_reference.npz")
# The authors' network shape and settings for Spot.
SETTINGS = flow.FlowSettings(hidden=(32, 32), activation="elu", output_scale=1.0, flow_steps=64)
LIMITS = fpopp.Limits(clip=0.05, loss=20.0, log_ratio=10.0)


@pytest.fixture(autouse=True)
def double_precision():
    # The reference is in double precision, so that a real difference cannot be
    # mistaken for rounding.
    with jax.enable_x64(True):
        yield


def load(case):
    data = {k.split("/")[1]: jnp.asarray(REFERENCE[k]) for k in REFERENCE.files if k.startswith(case)}
    layers = sum(k.startswith("gw") for k in data)
    data["params"] = [{"w": data[f"w{i}"], "b": data[f"b{i}"]} for i in range(layers)]
    data["grads"] = [{"w": data[f"gw{i}"], "b": data[f"gb{i}"]} for i in range(layers)]
    # The authors count flow time down from noise (t = 1) to action (t = 0). The
    # proposal counts up, and so does this code.
    data["tau"] = 1.0 - data["t"][..., 0]
    return data


@pytest.mark.parametrize("case", ["ordinary", "extreme"])
def test_flow_matching_loss_matches_the_authors(case):
    d = load(case)
    loss = flow.matching_loss(d["params"], SETTINGS, d["obs"], d["action"], d["tau"], d["eps"])
    np.testing.assert_allclose(loss, d["new_loss"], rtol=1e-10)


@pytest.mark.parametrize("case", ["ordinary", "extreme"])
def test_policy_loss_matches_the_authors(case):
    d = load(case)
    loss = fpopp.policy_loss(d["old_loss"], d["new_loss"], d["advantage"], LIMITS)
    np.testing.assert_allclose(loss, d["surrogate"], rtol=1e-10)


@pytest.mark.parametrize("case", ["ordinary", "extreme"])
def test_policy_gradient_matches_the_authors(case):
    d = load(case)

    def loss(params):
        new = flow.matching_loss(params, SETTINGS, d["obs"], d["action"], d["tau"], d["eps"])
        return fpopp.policy_loss(d["old_loss"], new, d["advantage"], LIMITS)

    for ours, theirs in zip(jax.grad(loss)(d["params"]), d["grads"], strict=True):
        np.testing.assert_allclose(ours["w"], theirs["w"], rtol=1e-8)
        np.testing.assert_allclose(ours["b"], theirs["b"], rtol=1e-8)


def test_zero_sampling_matches_the_authors():
    d = load("ordinary")
    action = flow.integrate(d["params"], SETTINGS, d["obs"], jnp.zeros_like(d["action"]))
    np.testing.assert_allclose(action, d["zero_sample_action"], rtol=1e-10)
