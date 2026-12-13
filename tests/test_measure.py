"""One finished policy in, its behavior and quality measures out."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tb_fpo import evaluation, measure, tasks

SETTINGS = {"episodes": 4, "reached": 0.05, "payload": 0.2, "friction": 0.5,
            "recovery": {"push_step": 20, "within": 0.5, "averaged_over": 0.25}}


def test_a_scene_policy_gets_its_route_clearance_and_behavior():
    env = tasks.load("point_mass")

    def left(obs, key):
        turn = jnp.where(obs[:, 0] < -0.2, 1.0, jnp.where(obs[:, 0] > 0.2, -2 * obs[:, 1], 0.0))
        return jnp.stack([jnp.where(obs[:, 0] < 0.55, 0.6, 0.0), turn], axis=1)

    scale = np.full(16, 0.5)
    m = measure.measurer("point_mass", env, lambda env, params: left, 100, SETTINGS, scale)(None, jax.random.PRNGKey(0))
    assert m["routes"] == {"left": 4} and m["clearance"] > 0.5
    assert m["solved"] == 1.0
    idle = measure.measurer("point_mass", env, lambda env, params: lambda obs, key: jnp.zeros((4, 2)), 100, SETTINGS, scale)
    assert idle(None, jax.random.PRNGKey(0))["solved"] == 0.0
    assert len(m["z"]) == 16 and m["spread"] < 0.2
    assert m["return"] == pytest.approx(float(evaluation.returns(env, left, jax.random.PRNGKey(0), 4, 100).mean()), rel=1e-3)
    # z is in the stored units: the mass ends at x = 0.6 m.
    assert m["z"][-2] == pytest.approx(0.6 / 0.5, abs=0.1)


def test_a_robot_policy_gets_every_measure_the_proposal_lists():
    env = tasks.load("walker", 1, impl="jax")
    seen = []

    def make(env, gain):
        seen.append(env)
        return lambda obs, key: jnp.tanh(gain * obs[:, :6])

    measured = measure.measurer("walker", env, make, 60, SETTINGS, np.ones(11),
                                push=evaluation.Push(dof=1, speed=-1.0, every=200))
    m = measured(1.0, jax.random.PRNGKey(0))
    assert {"return", "z", "spread", "energy_per_distance", "recovery", "friction_return", "payload_return"} == set(m)
    assert 0 <= m["recovery"] <= 1
    assert m["payload_return"] != m["return"] != m["friction_return"]
    assert "whole_episode" not in m
    # The policy is rebuilt for every changed robot, so that it acts on the right one.
    assert len({float(e.mj_model.body_mass.sum()) for e in seen}) == 2
    # A second policy reuses the compiled simulator and still gets its own numbers.
    built = len(seen)
    other = measured(-1.0, jax.random.PRNGKey(0))
    assert len(seen) == built and other["return"] != m["return"] and other["recovery"] is not None


def test_power_counts_braking_as_effort():
    data = type("Data", (), {"qfrc_actuator": jnp.array([0.0, 2.0, -3.0]), "qvel": jnp.array([5.0, 1.0, 1.0])})
    assert float(measure.power(data)) == 5.0


def test_a_window_long_enough_for_a_second_push_is_refused():
    env = tasks.load("walker", 1, impl="jax")
    late = {**SETTINGS, "recovery": {"push_step": 20, "within": 0.6, "averaged_over": 0.25}}
    with pytest.raises(ValueError, match="second push"):
        measure.measurer("walker", env, lambda env, params: None, 30, late, np.ones(11),
                         push=evaluation.Push(dof=1, speed=-1.0, every=200))


def test_the_behavior_is_also_measured_with_the_start_included_when_asked():
    env = tasks.load("walker", 1, impl="jax")
    push = evaluation.Push(dof=1, speed=-1.0, every=200)
    make = lambda env, params: lambda obs, key: jnp.tanh(obs[:, :6])
    run = lambda **more: measure.measurer("walker", env, make, 60, SETTINGS, np.ones(11), push, **more)(None, jax.random.PRNGKey(0))
    both, whole = run(settle=30, whole_scale=2 * np.ones(11)), run()
    np.testing.assert_allclose(both["whole_episode"]["z"], np.array(whole["z"]) / 2, rtol=1e-3)
    assert np.abs(np.array(both["z"]) - whole["z"]).max() > 1e-3
