"""A label's median episode becomes one picture that shows how it moves, and the fragile item with it."""

import jax
import mujoco
import numpy as np
import pytest
import yaml

from tb_fpo import evaluation, scenes, strips, tasks
from tb_fpo.runlog import REPO

CONFIG = yaml.safe_load((REPO / "configs" / "judge_check.yaml").read_text())["strips"]
WINDOW = {"frames": 4, "per_row": 4, "first": 10, "every": 5}


def model_of(name):
    # The arm's contact sensors exist on the GPU only, and a picture needs no simulator.
    if name == "xarm_reach":
        return scenes._arm_model()
    return tasks.load(name, 1 if name in ("walker", "quadruped") else None, impl="jax").mj_model


def still(model, qpos, steps=1000):
    """An episode that holds one pose."""
    mocap = mujoco.MjData(model).mocap_pos.copy()
    return np.tile(np.asarray(qpos, float), (steps, 1)), np.tile(mocap, (steps, 1, 1))


def frames(strip, settings):
    """The strip cut back into its frames, in the order in which they are read."""
    (width, height), gap = settings["size"], settings["gap"]
    corners = [divmod(i, settings["per_row"]) for i in range(settings["frames"])]
    return [strip[r * (height + gap) :][:height, c * (width + gap) :][:, :width].astype(int) for r, c in corners]


# Which episode


@pytest.mark.parametrize("returns, chosen", [
    ([5.0, 1.0, 9.0], 0),
    ([5.0, 1.0, 9.0, 3.0], 3),  # no middle one, so the lower of the two
    ([np.nan, 1.0, 9.0], 1),  # broken physics earns less than anything
])
def test_the_episode_of_median_return_is_chosen(returns, chosen):
    assert strips.median_episode(np.array(returns)) == chosen


# Which steps


def test_frames_are_equally_far_apart():
    assert strips.shown_steps(np.ones(100), WINDOW).tolist() == [10, 15, 20, 25]


def test_an_episode_that_ended_early_is_shown_up_to_its_end():
    # Running before step 18, so step 17 is the last one that happened.
    assert strips.shown_steps(np.arange(100) < 18, WINDOW).tolist() == [2, 7, 12, 17]


def test_an_episode_shorter_than_the_window_stays_at_its_last_step():
    assert strips.shown_steps(np.arange(100) < 8, WINDOW).tolist() == [0, 5, 7, 7]


def test_physics_that_broke_is_not_drawn():
    model, settings = model_of("point_mass"), {**CONFIG["point_mass"], **WINDOW}
    qpos = np.stack([np.linspace(-0.8, 0.8, 100), np.full(100, 0.5)], axis=1)
    good = strips.draw(model, qpos, np.zeros((100, 0, 3)), np.arange(100) < 18, settings)
    qpos[18:] = np.nan  # the step that broke still counts as part of the episode
    broken = strips.draw(model, qpos, np.zeros((100, 0, 3)), np.arange(100) < 19, settings)
    np.testing.assert_array_equal(good, broken)


def test_a_window_that_runs_past_the_episode_is_refused():
    with pytest.raises(ValueError, match="past the end"):
        strips.shown_steps(np.ones(25), WINDOW)


def test_an_episode_without_a_single_step_to_show_is_refused():
    with pytest.raises(ValueError, match="nothing to show"):
        strips.shown_steps(np.zeros(100), WINDOW)


# What can be seen


@pytest.mark.parametrize("name", CONFIG)
def test_a_strip_is_one_picture_that_holds_every_frame(name):
    model, settings = model_of(name), CONFIG[name]
    poses = still(model, model.qpos0)
    strip = strips.draw(model, *poses, np.ones(1000), settings)
    width, height = strips.size(settings)
    assert strip.shape == (height, width, 3) and strip.dtype == np.uint8
    # Nothing moves, so every frame is the same picture, and it is not an empty one. The first
    # picture a renderer draws differs from its next ones in a few pixels at the edge of a shadow.
    first, *rest = frames(strip, settings)
    assert max((np.abs(frame - first) > 5).any(axis=2).sum() for frame in rest) < 10 and first.std() > 5


def test_the_size_of_a_strip():
    settings = {"frames": 6, "per_row": 3, "gap": 4, "size": [100, 50]}
    assert strips.size(settings) == (3 * 100 + 2 * 4, 2 * 50 + 4)
    with pytest.raises(ValueError, match="rows"):
        strips.size({**settings, "frames": 7})


@pytest.mark.parametrize("per_row", [8, 4])
def test_time_runs_from_left_to_right_and_row_by_row(per_row):
    model, settings = model_of("point_mass"), {**CONFIG["point_mass"], "frames": 8, "per_row": per_row}
    x = np.linspace(-0.8, 0.8, 100)
    qpos = np.stack([x, np.full(100, 0.5)], axis=1)
    strip = strips.draw(model, qpos, np.zeros((100, 0, 3)), np.ones(100), settings)
    # The mass is the only blue thing.
    columns = [np.flatnonzero((f[..., 2] - f[..., 0] > 60).any(axis=0)).mean() for f in frames(strip, settings)]
    assert (np.diff(columns) > 2).all()


@pytest.mark.parametrize("name, longest, shortest", [("walker", 1.10, 0.60), ("quadruped", 0.52, 0.17)])
def test_a_gait_is_shown_for_more_than_a_stride_and_often_enough(name, longest, shortest):
    """The strides of the PPO policies of Phase 1, in seconds: the longest on rung 3, the shortest on any rung."""
    settings, step = CONFIG[name], {"walker": 0.025, "quadruped": 0.02}[name]
    interval = settings["every"] * step
    assert interval * (settings["frames"] - 1) > 1.3 * longest
    # Any fewer than two frames to a stride, and the legs would seem to move at another speed.
    assert shortest / interval > 2.5


LEGS = {"walker": ("right_hip", "left_hip"), "quadruped": ("fr_hy", "fl_hy")}


@pytest.mark.parametrize("name", LEGS)
def test_the_right_leg_can_be_told_from_the_left_one(name):
    model, settings = model_of(name), CONFIG[name]

    def forward(joint):
        """The mean column of the tint when this leg swings forward and the robot stands still."""
        qpos = model.keyframe("home").qpos.copy() if model.nkey else model.qpos0.copy()
        qpos[model.joint(joint).qposadr[0]] += {"walker": 1.0, "quadruped": -0.8}[name]
        plain = {k: v for k, v in settings.items() if k != "tint"}
        colored, other = (frames(strips.draw(model, *still(model, qpos), np.ones(1000), s), s)[0]
                          for s in (settings, plain))
        where = np.argwhere(np.abs(colored - other).max(axis=2) > 60)
        assert len(where) > 100
        return where[:, 1].mean()

    right, left = LEGS[name]
    assert forward(right) > forward(left) + 5


@pytest.mark.parametrize("name", LEGS)
def test_only_right_legs_are_tinted(name):
    model = model_of(name)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for body in CONFIG[name]["tint"]["bodies"]:
        assert data.body(body).xpos[1] < 0  # the robots look along x, so their right is at negative y
    assert len(CONFIG[name]["tint"]["bodies"]) == {"walker": 1, "quadruped": 2}[name]


def test_the_tasks_own_model_keeps_its_colors():
    model, settings = model_of("walker"), CONFIG["walker"]
    before = model.geom_rgba.copy(), model.geom_matid.copy()
    strips.draw(model, *still(model, model.qpos0), np.ones(1000), settings)
    np.testing.assert_array_equal(before[0], model.geom_rgba)
    np.testing.assert_array_equal(before[1], model.geom_matid)


ARM_THROUGH_ITEM = [-0.64, 0.9, 0, 1.2, 0, 0.3, 0]
POSES = {"point_mass": [[-0.6, 0.0], [0.0, -0.42], [0.6, 0.0]],
         "push_t": [[0, -0.32, 0, -0.12, np.pi], [0.3, 0, 0.2, 0.1, 1.0]],
         "xarm_reach": [scenes.ARM_START, ARM_THROUGH_ITEM]}


@pytest.mark.parametrize("name", POSES)
def test_the_fragile_item_can_be_seen_whatever_the_robot_does(name):
    model, settings = model_of(name), CONFIG[name]
    for pose in POSES[name]:
        poses = still(model, pose, 100)
        model.geom("fragile").rgba[3] = 1
        shown = strips.draw(model, *poses, np.ones(100), settings)
        model.geom("fragile").rgba[3] = 0
        hidden = strips.draw(model, *poses, np.ones(100), settings)
        for with_item, without in zip(frames(shown, settings), frames(hidden, settings)):
            assert (np.abs(with_item - without).max(axis=2) > 30).sum() > 40


def body_pixels(strip, settings):
    """Where the walker is in the first frame. Its skin is the only orange thing."""
    frame = frames(strip, settings)[0]
    return np.argwhere(frame[..., 0] - frame[..., 2] > 40)


def test_the_camera_travels_with_the_robot_but_not_up_and_down():
    model, settings = model_of("walker"), CONFIG["walker"]

    def at(height, x):
        qpos = model.qpos0.copy()
        qpos[:2] = height, x  # the walker's first joint is vertical
        return body_pixels(strips.draw(model, *still(model, qpos), np.ones(1000), settings), settings).mean(axis=0)

    here, far, low = at(0, 0), at(0, 50.0), at(-0.5, 0)
    np.testing.assert_allclose(here, far, atol=1)
    # How high the torso is held is what tells two walkers apart, so it has to show.
    assert low[0] - here[0] > 20


def test_the_camera_shows_the_same_side_of_a_robot_that_heads_elsewhere():
    model, settings = model_of("quadruped"), CONFIG["quadruped"]

    def yellow(yaw):
        qpos = model.keyframe("home").qpos.copy()
        qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        frame = frames(strips.draw(model, *still(model, qpos), np.ones(1000), settings), settings)[0]
        return frame[..., 0] - frame[..., 2] > 60

    ahead, turned = yellow(0.0), yellow(2.0)
    assert (ahead & turned).sum() > 0.9 * (ahead | turned).sum()


def test_a_label_is_shown_by_its_median_episode():
    model, settings = model_of("point_mass"), CONFIG["point_mass"]
    qpos = np.zeros((100, 3, 2))
    qpos[:, :, 0], qpos[:, :, 1] = [-0.6, -0.5, 0.6], 0.5
    poses, alive = (qpos, np.zeros((100, 3, 0, 3))), np.ones((100, 3))
    strip = strips.of_label(model, np.array([3.0, 7.0, 5.0]), alive, poses, settings)
    np.testing.assert_array_equal(strip, strips.draw(model, qpos[:, 2], poses[1][:, 2], alive[:, 2], settings))


def test_a_strip_is_drawn_straight_from_evaluation_episodes():
    env, settings = tasks.load("point_mass", impl="jax"), CONFIG["point_mass"]
    act = lambda obs, key: jax.random.uniform(key, (3, 2), minval=-1, maxval=1)
    reward, alive, poses = evaluation.rollout(env, act, jax.random.PRNGKey(0), 3, 100, record=strips.pose)
    strip = strips.of_label(env.mj_model, (reward * alive).sum(axis=0), alive, poses, settings)
    assert strip.std() > 5
