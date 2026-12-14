"""The scenes built for this project: point mass, Push-T, and the arm."""

from pathlib import Path

import jax
import jax.numpy as jnp
import mujoco
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx.warp.types import GraphMode
from mujoco_playground._src import mjx_env

ASSETS = Path(__file__).parent / "assets"

POINT_MASS_GOAL = (0.6, 0.0)
PUSH_T_GOAL = (0.0, 0.12, 0.0)
PUSH_T_SUCCESS = 0.90
ARM_START = (0.0, -0.5, 0.0, 0.1, 0.0, 0.6, 0.0)
ARM_TARGET = (0.54, 0.0, 0.12)
POST_X, POST_HEIGHT = 0.36, 0.35


class Scene(mjx_env.MjxEnv):
    def __init__(self, model, config):
        super().__init__(config_dict.create(**config))
        self._mj_model = model
        on_gpu = self._config.impl == "warp" and jax.default_backend() == "gpu"
        staged = {"graph_mode": GraphMode.WARP_STAGED} if on_gpu else {}
        self._mjx_model = mjx.put_model(model, impl=self._config.impl, **staged)

    def _start(self, qpos, **fields):
        c = self._config
        data = mjx_env.make_data(self._mj_model, qpos=qpos, impl=c.impl, naconmax=c.naconmax,
                                 naccdmax=c.naccdmax, njmax=c.njmax, **fields)
        return mjx.forward(self._mjx_model, data)

    def _first(self, data, *metrics):
        zero = jnp.zeros(())
        return mjx_env.State(data, self._obs(data), zero, zero, {name: zero for name in metrics}, {})

    def _next(self, state, data, reward, **metrics):
        broken = jnp.isnan(data.qpos).any() | jnp.isnan(data.qvel).any()
        return state.replace(data=data, obs=self._obs(data), reward=reward,
                             done=broken.astype(float), metrics={**state.metrics, **metrics})

    @property
    def xml_path(self):
        return str(ASSETS)

    @property
    def action_size(self):
        return self._mjx_model.nu

    @property
    def mj_model(self):
        return self._mj_model

    @property
    def mjx_model(self):
        return self._mjx_model


def _config(impl, ctrl_dt, sim_dt, episode_length, contacts, njmax):
    return dict(impl=impl, ctrl_dt=ctrl_dt, sim_dt=sim_dt, episode_length=episode_length,
                action_repeat=1, naconmax=contacts * 4096, naccdmax=contacts * 4096, njmax=njmax)


class PointMass(Scene):
    def __init__(self, impl):
        super().__init__(mujoco.MjModel.from_xml_path(str(ASSETS / "point_mass.xml")),
                         _config(impl, ctrl_dt=0.05, sim_dt=0.01, episode_length=100, contacts=4, njmax=16))

    def reset(self, rng):
        x = jax.random.uniform(rng, (), minval=-0.7, maxval=-0.5)
        return self._first(self._start(jnp.array([x, 0.0])))

    def step(self, state, action):
        data = mjx_env.step(self._mjx_model, state.data, action, self.n_substeps)
        distance = jnp.linalg.norm(data.qpos - jnp.array(POINT_MASS_GOAL))
        return self._next(state, data, 1 - jnp.clip(distance / 1.2, 0, 1))

    def _obs(self, data):
        return jnp.concatenate([data.qpos, data.qvel])


_JOIN = 0.042857 - 0.025


def _tee_points():
    """Evenly spread points that fill the block, in its own frame."""
    cell = 0.05 / 6

    def fill(x0, x1, y0, y1):
        x = jnp.arange(round((x1 - x0) / cell)) * cell + x0 + cell / 2
        y = jnp.arange(round((y1 - y0) / cell)) * cell + y0 + cell / 2
        return jnp.stack(jnp.meshgrid(x, y), axis=-1).reshape(-1, 2)

    return jnp.concatenate([fill(-0.1, 0.1, _JOIN, _JOIN + 0.05), fill(-0.025, 0.025, _JOIN - 0.15, _JOIN)])


class PushT(Scene):
    """Push-T with the reward of ManiSkill's PushT-v1 (Apache-2.0, commit bbf04bd)."""

    def __init__(self, impl):
        super().__init__(mujoco.MjModel.from_xml_path(str(ASSETS / "push_t.xml")),
                         _config(impl, ctrl_dt=0.1, sim_dt=0.01, episode_length=100, contacts=8, njmax=32))
        self._points = _tee_points()

    def reset(self, rng):
        block, pusher = jax.random.uniform(rng, (2,), minval=-0.03, maxval=0.03)
        qpos = jnp.array([0.0, -0.32 + pusher, 0.0, -0.12 + block, jnp.pi])
        data = self._start(qpos, ctrl=qpos[:2])
        return self._first(data, "success")

    def step(self, state, action):
        target = state.data.qpos[:2] + 0.05 * action
        data = mjx_env.step(self._mjx_model, state.data, target, self.n_substeps)
        success = (self.coverage(data) >= PUSH_T_SUCCESS).astype(float)
        return self._next(state, data, self.reward(data), success=success)

    def coverage(self, data):
        """The share of the outline that the block covers."""
        x, y, angle = data.qpos[2:5] - jnp.array(PUSH_T_GOAL)
        c, s = jnp.cos(angle), jnp.sin(angle)
        points = self._points @ jnp.array([[c, s], [-s, c]]) + jnp.array([x, y])
        px, py = jnp.abs(points[:, 0]), points[:, 1]
        bar = (px <= 0.1) & (py >= _JOIN) & (py <= _JOIN + 0.05)
        stem = (px <= 0.025) & (py >= _JOIN - 0.15) & (py <= _JOIN)
        return jnp.mean(bar | stem)

    def reward(self, data):
        pusher, block = data.qpos[:2], data.qpos[2:4]
        goal = jnp.array(PUSH_T_GOAL)
        turned = ((jnp.cos(data.qpos[4] - goal[2]) + 1) / 2) ** 2 / 2
        placed = (1 - jnp.tanh(5 * jnp.linalg.norm(block - goal[:2]))) ** 2 / 2
        close = jnp.sqrt(1 - jnp.tanh(5 * jnp.linalg.norm(block - pusher))) / 20
        success = self.coverage(data) >= PUSH_T_SUCCESS
        return jnp.where(success, 3.0, turned + placed + close) / 3

    def _obs(self, data):
        angle = data.qpos[4]
        return jnp.concatenate([data.qpos[:4], jnp.array([jnp.cos(angle), jnp.sin(angle)]), data.qvel[:2]])


def _arm_model():
    mjx_env.ensure_menagerie_exists()
    scene = mujoco.MjSpec.from_file(str(ASSETS / "xarm_reach.xml"))
    arm = mujoco.MjSpec.from_file(str(mjx_env.MENAGERIE_PATH / "ufactory_xarm7" / "xarm7_nohand.xml"))
    arm.body("link_base").pos = [0, 0, 0]
    arm.delete(arm.keys[0])
    scene.worldbody.add_frame().attach_body(arm.body("link_base"), "", "")
    for name in ("table", "post_middle", "post_left", "post_right"):
        scene.add_sensor(name=f"hit_{name}", type=mujoco.mjtSensor.mjSENS_CONTACT,
                         objtype=mujoco.mjtObj.mjOBJ_XBODY, objname="link1",
                         reftype=mujoco.mjtObj.mjOBJ_GEOM, refname=name, intprm=[1, 0, 1])
    return scene.compile()


class XArmReach(Scene):
    def __init__(self, impl):
        super().__init__(_arm_model(),
                         _config(impl, ctrl_dt=0.05, sim_dt=0.005, episode_length=100, contacts=16, njmax=96))
        self._hand = self._mj_model.site("attachment_site").id
        self._hits = jnp.array([self._mj_model.sensor(i).adr[0] for i in range(self._mj_model.nsensor)])

    def reset(self, rng):
        key_arm, key_target = jax.random.split(rng)
        bend = jax.random.uniform(key_arm, (3,), minval=-0.05, maxval=0.05)
        qpos = jnp.array(ARM_START).at[jnp.array([1, 3, 5])].add(bend)
        shift = jax.random.uniform(key_target, (2,), minval=-0.02, maxval=0.02)
        target = jnp.array(ARM_TARGET).at[jnp.array([0, 2])].add(shift)
        data = self._start(qpos, ctrl=qpos, mocap_pos=target)
        return self._first(data, "collision")

    def step(self, state, action):
        low, high = self._mj_model.actuator_ctrlrange.T
        target = jnp.clip(state.data.ctrl + 0.1 * action, low, high)
        data = mjx_env.step(self._mjx_model, state.data, target, self.n_substeps)
        collision = (data.sensordata[self._hits] > 0).any().astype(float)
        reach = 1 - jnp.tanh(5 * jnp.linalg.norm(self._to_target(data)))
        return self._next(state, data, reach - 0.5 * collision, collision=collision)

    def _to_target(self, data):
        return data.mocap_pos[0] - data.site_xpos[self._hand]

    def _obs(self, data):
        return jnp.concatenate([data.qpos, data.qvel, data.ctrl - data.qpos,
                                data.site_xpos[self._hand], self._to_target(data)])
