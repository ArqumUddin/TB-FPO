"""Drawn motions that a person would call different ways to do a task."""

import jax.numpy as jnp
import numpy as np

from src.behavior import features
from src.tasks import scenes

STEPS, STRIDE = 1000, 25

TROT, PACE, BOUND = (0, 0.5, 0.5, 0), (0, 0.5, 0, 0.5), (0, 0, 0.5, 0.5)
WALK, HOP = (0, 0.5), (0, 0)


def _feet(name, lift_off, step_height, shift, limp):
    """Every foot is down for half of the stride and swings along half a sine wave."""
    phase = (np.arange(STEPS)[:, None] / STRIDE + np.array(lift_off) + shift) % 1
    right, left = np.array(features.PAIRS[name]).T
    height = np.full(len(lift_off), step_height)
    height[left] /= 2 if limp else 1
    return {"foot_height": jnp.asarray(height * np.sin(2 * np.pi * phase).clip(0)),
            "foot_down": jnp.asarray((phase >= 0.5).astype(float)), "side": _side(lift_off, shift, right, left, limp)}


def _side(lift_off, shift, right, left, limp):
    """Who is ahead while every foot swings forward in the air and is carried back on the ground."""
    phase = (np.arange(2 * STEPS)[:, None] / (2 * STRIDE) + np.array(lift_off) + shift) % 1
    place = np.where(phase < 0.5, 2 * phase, 2 - 2 * phase)
    place[:, right] += 2 if limp else 0
    side = features.side(jnp.stack([place[:, right], place[:, left]], axis=-1), 0.0)
    return side.reshape(STEPS, 2, -1).mean(axis=1)


def spot_gait(lift_off, step_height=0.06, shift=0.0, limp=False):
    still = jnp.ones(STEPS)
    speed = jnp.tile(jnp.array([1.0, 0.0]), (STEPS, 1))
    return features.motion({"height": 0.46 * still, "tilt": 0 * still, "speed": speed,
                            "heading": still, **_feet("quadruped", lift_off, step_height, shift, limp)}, still)


def walker_gait(lift_off, step_height=0.1, shift=0.0, height=1.2, limp=False):
    still = jnp.ones(STEPS)
    return features.motion({"height": height * still, "tilt": 0 * still, "speed": jnp.ones((STEPS, 1)),
                            **_feet("walker", lift_off, step_height, shift, limp)}, still)


def _progress():
    """From 0 to 1 in the first half of a 100-step episode. The rest is spent at the goal."""
    return np.minimum(np.arange(1, 101) / 50, 1)


def _around(start, end, *sideways):
    """A half-sine detour between two points, at its widest halfway."""
    p = _progress()[:, None]
    straight = (1 - p) * np.array(start) + p * np.array(end)
    return [straight + np.sin(np.pi * p) * np.array(s) for s in sideways]


def _point_mass():
    paths = _around((-0.6, 0.0), scenes.POINT_MASS_GOAL, (0.0, 0.3), (0.0, -0.3))
    return [features.snapshots(8)(jnp.asarray(path), None) for path in paths]


def _arm():
    paths = _around((0.23, 0.0, 0.2), scenes.ARM_TARGET, (0.0, 0.19, 0.0), (0.0, -0.19, 0.0), (0.0, 0.0, 0.25))
    return [features.snapshots(8)(jnp.asarray(path), None) for path in paths]


def _push_t():
    """The block slides to the outline while it turns by half a turn either way."""
    p, motions = _progress(), []
    for side in (1, -1):
        block = np.stack([0 * p, -0.12 + 0.24 * p], axis=1)
        pusher = block + np.stack([side * 0.1 * np.sin(np.pi * p), -0.1 + 0 * p], axis=1)
        angle = np.pi + side * np.pi * p
        g = np.concatenate([pusher, block, np.cos(angle)[:, None], np.sin(angle)[:, None]], axis=1)
        motions.append(features.snapshots(5)(jnp.asarray(g), None))
    return motions


MOTIONS = {"walker": lambda: [walker_gait(WALK), walker_gait(HOP), walker_gait(WALK, limp=True)],
           "quadruped": lambda: [*(spot_gait(g) for g in (TROT, PACE, BOUND)), spot_gait(TROT, limp=True)],
           "push_t": _push_t, "xarm_reach": _arm, "point_mass": _point_mass}
