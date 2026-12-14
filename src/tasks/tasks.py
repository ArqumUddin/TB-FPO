"""Every task by name, and the two robots on the three rungs of the reward ladder.

docs/TASKS.md lists every term and coefficient. They were fixed before any run and
are never adjusted.
"""

import jax.numpy as jnp
from mujoco_playground import dm_control_suite, locomotion
from mujoco_playground._src import mjx_env
from mujoco_playground._src.dm_control_suite import walker
from mujoco_playground._src.locomotion.spot import joystick

from src.tasks import envs, scenes

WALKER_SPEED = walker.WALK_SPEED
# The most each penalty can take from a reward whose maximum is 1 per step.
WALKER_PENALTY = 0.05

SPOT_COMMAND = (1.0, 0.0, 0.0)  # forward, sideways, turning
_SPOT_TASK = ("tracking_lin_vel", "tracking_ang_vel")
_SPOT_GENERIC = ("torques", "action_rate", "energy")


class Walker(walker.PlanarWalker):
    def __init__(self, rung, config_overrides):
        super().__init__(move_speed=WALKER_SPEED, config_overrides=config_overrides,
                         config=dm_control_suite.get_default_config("WalkerWalk"))
        # The parent picks its reward by assigning this attribute.
        self._get_reward = {1: self._task, 2: self._light, 3: self._get_move_reward}[rung]

    def reset(self, rng):
        state = super().reset(rng)
        return state.replace(info={**state.info, "last_act": jnp.zeros(self.action_size)})

    def step(self, state, action):
        state = super().step(state, action)
        return state.replace(info={**state.info, "last_act": action})

    def _task(self, data, action, info, metrics):
        # The reward of the MPC-Injection experiment. It is also the shipped
        # reward without the factor that pays for standing.
        speed = data.sensordata[self.mj_model.sensor("torso_subtreelinvel").adr[0]]
        return (5 * jnp.clip(speed / WALKER_SPEED, 0, 1) + 1) / 6

    def _light(self, data, action, info, metrics):
        # Actions lie in [-1, 1], so both means lie in [0, 1].
        effort = jnp.mean(action**2)
        change = jnp.mean(((action - info["last_act"]) / 2) ** 2)
        return self._task(data, action, info, metrics) - WALKER_PENALTY * (effort + change)


class Spot(joystick.Joystick):
    def __init__(self, rung, config_overrides, vary_command=False):
        self._vary_command = vary_command
        config = locomotion.get_default_config("SpotFlatTerrainJoystick")
        used = {1: _SPOT_TASK, 2: _SPOT_TASK + _SPOT_GENERIC, 3: tuple(config.reward_config.scales)}[rung]
        for term in config.reward_config.scales:
            if term not in used:
                config.reward_config.scales[term] = 0.0
        # Playground's own loader fetches the robot's meshes, and this class does
        # not go through it.
        mjx_env.ensure_menagerie_exists()
        super().__init__(task="flat_terrain", config=config, config_overrides=config_overrides)

    def sample_command(self, rng):
        # The shipped task draws a new command every 200 steps, one in ten of
        # them "stand still". Scoring on those would mix several behaviors in one
        # episode. Training needs them: from a standstill the reward for speed is
        # almost flat at 1 m/s, and PPO on rung 3 then never starts to walk.
        return super().sample_command(rng) if self._vary_command else jnp.array(SPOT_COMMAND)


_LADDER = {"walker": Walker, "quadruped": Spot}
_SCENES = {"point_mass": scenes.PointMass, "push_t": scenes.PushT, "xarm_reach": scenes.XArmReach}


def load(name, rung=None, impl="warp", vary_command=False):
    if vary_command and name != "quadruped":
        raise ValueError(f"{name} has no command to vary")
    if name in _SCENES:
        if rung is not None:
            raise ValueError(f"{name} has one standard reward and no rung")
        return envs.quiet(_SCENES[name](impl))
    if rung not in (1, 2, 3):
        raise ValueError(f"rung must be 1, 2 or 3, not {rung}")
    options = {"vary_command": True} if vary_command else {}
    return envs.quiet(_LADDER[name](rung, {"impl": impl}, **options))
