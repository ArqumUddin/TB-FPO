"""Draws the start of every task, to check by eye that each scene looks right."""

import jax
import mujoco
import numpy as np
from PIL import Image

from src.tasks import tasks

VIEWS = {("walker", 3): ["side"], ("quadruped", 3): ["track"], ("point_mass", None): ["scene"],
         ("push_t", None): ["scene"], ("xarm_reach", None): ["scene", "top"]}


def draw(env, data, camera, width=640, height=480):
    model = env.mj_model
    frame = mujoco.MjData(model)
    frame.qpos[:] = np.asarray(data.qpos)
    if model.nmocap:
        frame.mocap_pos[:] = np.asarray(data.mocap_pos)
    mujoco.mj_forward(model, frame)
    with mujoco.Renderer(model, height, width) as renderer:
        renderer.update_scene(frame, camera)
        return renderer.render()


def draw_all(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for (name, rung), cameras in VIEWS.items():
        env = tasks.load(name, rung)
        data = jax.jit(env.reset)(jax.random.PRNGKey(0)).data
        for camera in cameras:
            path = folder / f"{name}_{camera}.png"
            Image.fromarray(draw(env, data, camera)).save(path)
            print(path)
