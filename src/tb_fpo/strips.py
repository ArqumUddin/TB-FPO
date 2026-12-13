"""One picture per label for a judge that looks (Section 5.5 of the proposal).

A label is represented by its evaluation episode of median return, drawn as frames at equal
intervals and joined into one strip, which is read row by row. One image would show a
posture and not a motion.
"""

import copy
import os

import mujoco
import numpy as np
from mujoco.rendering.classic import gl_context


def pose(data):
    """What a picture needs to know about one moment. For `record` of evaluation.rollout."""
    return data.qpos, data.mocap_pos


def median_episode(returns):
    """The episode of median return. Of an even number, the lower of the two in the middle,
    as their mean is nobody's episode."""
    order = np.argsort(np.nan_to_num(np.asarray(returns, float), nan=-np.inf), kind="stable")
    return int(order[(len(order) - 1) // 2])


def shown_steps(alive, settings):
    """The steps to draw, from whether the episode was still running before each step."""
    span = settings["every"] * (settings["frames"] - 1)
    if settings["first"] + span >= len(alive):
        raise ValueError(f"the last frame, step {settings['first'] + span}, is past the end of the episode")
    running = np.flatnonzero(alive)
    if not len(running):
        raise ValueError("the episode has nothing to show")
    # If it ended early, the window moves back to end with it. How it ended matters, and the
    # time between frames has to stay what the judge is told.
    last = running[-1]
    start = max(min(settings["first"], last - span), 0)
    return np.minimum(start + settings["every"] * np.arange(settings["frames"]), last)


def size(settings):
    """Width and height of a strip in pixels."""
    rows, rest = divmod(settings["frames"], settings["per_row"])
    if rest:
        raise ValueError(f"{settings['frames']} frames do not fill whole rows of {settings['per_row']}")
    (width, height), gap = settings["size"], settings["gap"]
    return settings["per_row"] * (width + gap) - gap, rows * (height + gap) - gap


def _tinted(model, tint):
    """A copy of the model with some bodies, and all that hangs on them, in one color.

    Both legs of a robot look alike otherwise, and which of them does what cannot be seen.
    """
    model, bodies = copy.deepcopy(model), {model.body(name).id for name in tint["bodies"]}
    for body in range(model.nbody):  # a body always comes after the one it hangs on
        if model.body_parentid[body] in bodies:
            bodies.add(body)
    geoms = np.isin(model.geom_bodyid, list(bodies))
    model.geom_matid[geoms], model.geom_rgba[geoms] = -1, tint["color"]  # a material would hide the color
    return model


def _renderer(model, width, height):
    # MuJoCo picks its drawing library once, when it is first imported, and by default one that
    # needs a screen. A training machine may have none. A choice made by MUJOCO_GL stays.
    if "MUJOCO_GL" not in os.environ:
        from mujoco.egl import GLContext
        gl_context.GLContext = GLContext
    return mujoco.Renderer(model, height, width)


def _camera(model, data, settings):
    """The camera for the first frame. Only its position follows the robot after that."""
    camera = mujoco.MjvCamera()
    camera.distance, camera.azimuth, camera.elevation = (settings[k] for k in ("distance", "azimuth", "elevation"))
    if settings.get("turn"):
        forward = data.body(settings["follow"]).xmat[[0, 3]]
        camera.azimuth += np.degrees(np.arctan2(forward[1], forward[0]))
    return camera


def draw(model, qpos, mocap, alive, settings):
    """The strip of one episode, from its poses over time."""
    alive = np.asarray(alive, bool) & np.isfinite(qpos).all(axis=1)
    if "tint" in settings:
        model = _tinted(model, settings["tint"])
    data, view, (width, height) = mujoco.MjData(model), settings["camera"], settings["size"]
    strip = np.full((*size(settings)[::-1], 3), 255, np.uint8)
    with _renderer(model, width, height) as renderer:
        for i, step in enumerate(shown_steps(alive, settings)):
            data.qpos[:], data.mocap_pos[:] = qpos[step], mocap[step]
            mujoco.mj_forward(model, data)
            if i == 0:
                camera = _camera(model, data, view)
            camera.lookat[:] = view["lookat"]
            if "follow" in view:
                # The center of mass moves more evenly than the body itself.
                camera.lookat[:2] += data.body(view["follow"]).subtree_com[:2]
            renderer.update_scene(data, camera)
            row, column = divmod(i, settings["per_row"])
            top, left = row * (height + settings["gap"]), column * (width + settings["gap"])
            strip[top : top + height, left : left + width] = renderer.render()
    return strip


def of_label(model, returns, alive, poses, settings):
    """The strip of a label, from all its evaluation episodes, time first as evaluation.rollout gives them."""
    i = median_episode(returns)
    return draw(model, *(np.asarray(x)[:, i] for x in poses), np.asarray(alive)[:, i], settings)
