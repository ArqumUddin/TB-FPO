"""Loads the simulated tasks."""

from mujoco.mjx.third_party.mujoco_warp._src.types import OverflowType
from mujoco_playground import registry

# Playground caps the solver at one or two iterations on purpose, for speed, so
# reaching the cap is normal. Warp reports it from inside the GPU kernels, once
# per robot and physics step: one benchmark printed 38 million lines. Every
# other warning means contacts or constraints were dropped, and stays on.
_SOLVER_CAPS = OverflowType.ITERATIONS | OverflowType.LS_ITERATIONS


def quiet(env):
    if env.mjx_model.impl.value == "warp":
        mask = env.mjx_model.opt._impl.warn_overflow & ~int(_SOLVER_CAPS)
        # Environments expose the model read-only and offer no setting for this.
        env._mjx_model = env.mjx_model.tree_replace({"opt._impl.warn_overflow": mask})
    return env


def load(name, impl="warp", **overrides):
    return quiet(registry.load(name, config_overrides={"impl": impl, **overrides}))
