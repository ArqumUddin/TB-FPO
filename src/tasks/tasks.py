"""Every task by name, and the two robots on the three levels of the reward ladder. src/rewards.py has every reward."""

import functools

import jax.numpy as jnp
from mujoco_playground import dm_control_suite, locomotion
from mujoco_playground._src import mjx_env
from mujoco_playground._src.dm_control_suite import walker
from mujoco_playground._src.locomotion.spot import joystick

from src import rewards
from src.tasks import envs, scenes

SPOT_COMMAND = (1.0, 0.0, 0.0)


class Walker(walker.PlanarWalker):
    def __init__(self, level, config_overrides):
        super().__init__(move_speed=rewards.WALKER_SPEED, config_overrides=config_overrides,
                         config=dm_control_suite.get_default_config("WalkerWalk"))
        self._get_reward = {1: self._task, 2: self._light, 3: functools.partial(rewards.walker_shaped, self)}[level]

    def reset(self, rng):
        state = super().reset(rng)
        return state.replace(info={**state.info, "last_act": jnp.zeros(self.action_size)})

    def step(self, state, action):
        state = super().step(state, action)
        return state.replace(info={**state.info, "last_act": action})

    def _task(self, data, action, info, metrics):
        return rewards.walker_task(self._speed(data))

    def _light(self, data, action, info, metrics):
        return rewards.walker_light(self._speed(data), action, info["last_act"])

    def _speed(self, data):
        return data.sensordata[self.mj_model.sensor("torso_subtreelinvel").adr[0]]


class Spot(joystick.Joystick):
    def __init__(self, level, config_overrides, vary_command=False):
        self._vary_command = vary_command
        config = locomotion.get_default_config("SpotFlatTerrainJoystick")
        used = rewards.spot_terms(level, config.reward_config.scales)
        for term in config.reward_config.scales:
            if term not in used:
                config.reward_config.scales[term] = 0.0
        mjx_env.ensure_menagerie_exists()
        super().__init__(task="flat_terrain", config=config, config_overrides=config_overrides)

    def sample_command(self, rng):
        return super().sample_command(rng) if self._vary_command else jnp.array(SPOT_COMMAND)


_LADDER = {"walker": Walker, "quadruped": Spot}
_SCENES = {"point_mass": scenes.PointMass, "push_t": scenes.PushT, "xarm_reach": scenes.XArmReach}


def load(name, level=None, impl="warp", vary_command=False):
    if vary_command and name != "quadruped":
        raise ValueError(f"{name} has no command to vary")
    if name in _SCENES:
        if level is not None:
            raise ValueError(f"{name} has one standard reward and no level")
        return envs.quiet(_SCENES[name](impl))
    if level not in (1, 2, 3):
        raise ValueError(f"level must be 1, 2 or 3, not {level}")
    options = {"vary_command": True} if vary_command else {}
    return envs.quiet(_LADDER[name](level, {"impl": impl}, **options))
