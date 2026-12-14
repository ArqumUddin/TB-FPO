"""Loads the simulated tasks."""

from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType
from mujoco_playground import registry

_SOLVER_CAPS = OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS


def quiet(env):
    if env.mjx_model.impl.value == "warp":
        mask = env.mjx_model.opt._impl.warn_overflow & ~int(_SOLVER_CAPS)
        env._mjx_model = env.mjx_model.tree_replace({"opt._impl.warn_overflow": mask})
    return env


def load(name, impl="warp", **overrides):
    return quiet(registry.load(name, config_overrides={"impl": impl, **overrides}))
