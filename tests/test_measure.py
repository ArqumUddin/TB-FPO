"""One finished policy in, its behavior and quality measures out."""

import jax
import jax.numpy as jnp
import mujoco
import numpy as np
import pytest
from mujoco import mjx

from tb_fpo import evaluation, measure, tasks

GAIT = {"duty_gap", "lift_gap", "lift_gap_share", "lead_gap", "limp", "torso_height", "torso_tilt"}
SCENE = {"return", "z", "spread", "solved", "routes", "clearance"}
SETTINGS = {"episodes": 4, "reached": 0.05, "payload": 0.2, "friction": 0.5, "stride": 0.5,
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
    assert set(m) == measure.quantities("point_mass") == SCENE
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
    listed = {"return", "z", "spread", "energy_per_distance", "recovery", "friction_return", "payload_return"}
    assert listed | GAIT == set(m) == measure.quantities("walker")
    assert 0 <= m["recovery"] <= 1
    # The behavior holds the same two means, here in its own units.
    assert m["torso_height"] == pytest.approx(m["z"][0], rel=1e-3)
    assert m["torso_tilt"] == pytest.approx(np.degrees(m["z"][2]), rel=1e-3)
    assert 0 < m["limp"] < 1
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
    # The gait is measured on the same steps as the behavior.
    assert both["torso_height"] == pytest.approx(both["z"][0], rel=1e-3) != pytest.approx(whole["z"][0], rel=1e-3)
    assert both["limp"] != whole["limp"]
    # What is listed is what decides whether a stored result is complete.
    assert set(both) == measure.quantities("walker", whole=True) == set(whole) | {"whole_episode"}


def test_spot_gets_a_limp_too_and_a_robot_that_stands_lifts_no_foot():
    env = tasks.load("quadruped", 1, impl="jax")
    # Its control step is shorter than the walker's, so the same seconds are more steps.
    settings = {**SETTINGS, "recovery": {**SETTINGS["recovery"], "push_step": 30}}
    m = measure.measurer("quadruped", env, lambda env, params: lambda obs, key: jnp.zeros((4, 12)), 60, settings,
                         np.ones(24), evaluation.Push(dof=1, speed=-1.0, every=200), 20)(None, jax.random.PRNGKey(0))
    assert GAIT < set(m)
    assert m["torso_height"] == pytest.approx(0.46, abs=0.05) and m["torso_tilt"] < 5
    assert m["duty_gap"] < 0.1 and m["lift_gap"] < 0.01


def test_posture_is_that_of_the_steps_that_count():
    # Two episodes of six steps. The first two steps are left out, and the second one falls after four.
    height = jnp.array([[0.0, 0.0], [0.0, 0.0], [1.0, 2.0], [1.0, 2.0], [1.0, 9.0], [1.0, 9.0]])
    alive = jnp.ones((6, 2)).at[4:, 1].set(0)
    m = measure.posture(height, jnp.pi / 2 * height, alive, settle=2)
    assert m == pytest.approx({"torso_height": 8 / 6, "torso_tilt": 90 * 8 / 6})
    # A robot that was never seen is not one that lies flat on the ground.
    assert all(np.isnan(v) for v in measure.posture(height, height, 0 * alive, settle=2).values())


def placed(env, joints, yaw=0.0):
    """The model's first pose with some joints moved and Spot turned, as MuJoCo and MJX see it."""
    data = mujoco.MjData(env.mj_model)
    if env.mj_model.nkey:
        mujoco.mj_resetDataKeyframe(env.mj_model, data, 0)
        data.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    for joint, angle in joints.items():
        data.joint(joint).qpos += angle
    mujoco.mj_forward(env.mj_model, data)
    return data, mjx.put_data(env.mj_model, data, impl="jax")


@pytest.mark.parametrize("name, joint, angle, pairs", [
    ("walker", "{}_hip", 0.4, [["right_foot", "left_foot"]]),
    ("quadruped", "{}_kn", -0.4, [["FR", "FL"], ["HR", "HL"]]),
])
def test_the_right_foot_comes_first_by_the_models_own_names(name, joint, angle, pairs):
    env = tasks.load(name, 1, impl="jax")
    feet_of, floor = measure.feet(name, env), env.mj_model.geom("floor").id
    for pair in pairs:
        for foot, other in (pair, pair[::-1]):
            data, state = placed(env, {joint.format(foot.removesuffix("_foot").lower()): angle})
            found = {k: np.asarray(v) for k, v in feet_of(state).items()}
            distance = lambda f: mujoco.mj_geomDistance(env.mj_model, data, floor, env.mj_model.geom(f).id, 1.0, None)
            lift = np.array([[distance(f) for f in p] for p in pairs])
            np.testing.assert_allclose(found["lift"], lift, atol=1e-4)
            np.testing.assert_allclose(found["ahead"], [[data.geom(f).xpos[0] for f in p] for p in pairs], atol=1e-5)
            # Only the foot whose leg was moved is in the air, so no other order fits.
            np.testing.assert_array_equal(found["down"], [[f != foot for f in p] for p in pairs])
            assert distance(foot) > 0.01 > distance(other)


@pytest.mark.parametrize("name, feet, length", [
    ("walker", ("right_foot", "left_foot"), 0.3), ("quadruped", ("FR", "FL", "HR", "HL"), 0.072)])
def test_one_foot_is_as_long_as_the_model_says_along_the_heading(name, feet, length):
    env = tasks.load(name, 1, impl="jax")
    data, _ = placed(env, {})
    for foot in feet:
        round_end, half = env.mj_model.geom(foot).size[:2]
        # How much of the foot's own long axis points forward while the robot stands.
        forward = abs(data.geom(foot).xmat.reshape(3, 3)[0, 2])
        assert 2 * (round_end + forward * half) == pytest.approx(length, rel=1e-3)
    assert measure.foot_length(name, env) == pytest.approx(length)


def test_ahead_turns_with_spot():
    env = tasks.load("quadruped", 1, impl="jax")

    def lead(yaw):
        ahead = np.asarray(measure.feet("quadruped", env)(placed(env, {"fr_hy": -0.4}, yaw)[1])["ahead"])
        return ahead[:, 0] - ahead[:, 1]
    assert abs(lead(0.0)[0]) > 0.05
    for yaw in (np.pi / 2, np.pi, -2.0):
        np.testing.assert_allclose(lead(yaw), lead(0.0), atol=1e-5)


def test_a_walker_on_its_back_still_has_the_foot_ahead_that_is_further_along():
    env = tasks.load("walker", 1, impl="jax")
    data, state = placed(env, {"rooty": -1.8, "right_hip": 0.4})
    expected = [data.geom(f).xpos[0] for f in ("right_foot", "left_foot")]
    np.testing.assert_allclose(measure.feet("walker", env)(state)["ahead"][0], expected, atol=1e-5)
    assert abs(expected[0] - expected[1]) > 0.05


def test_the_feet_of_a_standing_spot_are_at_no_height():
    # They are measured at the middle of a ball, which is never on the ground itself.
    env = tasks.load("quadruped", 1, impl="jax")
    found = measure.feet("quadruped", env)(placed(env, {})[1])
    np.testing.assert_allclose(found["lift"], 0, atol=0.005)
    assert np.asarray(found["down"]).all()
