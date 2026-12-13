"""Delta is fixed from drawn reference motions, before any trained policy is looked at."""

import json

import numpy as np
import pytest
import yaml

from tb_fpo import features, references
from tb_fpo.runlog import REPO

SCALES = {k: np.array(v) for k, v in json.loads((REPO / "configs/feature_scales.json").read_text()).items()}
CENSUS = yaml.safe_load((REPO / "configs/census.yaml").read_text())


@pytest.mark.parametrize("name", list(features.TASKS))
def test_delta_is_half_the_distance_of_the_two_closest_reference_motions(name):
    motions = references.MOTIONS[name]()
    gaps = [float(features.distance(a / SCALES[name], b / SCALES[name]))
            for i, a in enumerate(motions) for b in motions[i + 1 :]]
    assert CENSUS["delta"][name] == pytest.approx(min(gaps) / 2, rel=0.01)


def far(name, a, b):
    return float(features.distance(a / SCALES[name], b / SCALES[name])) >= CENSUS["delta"][name]


def test_small_changes_of_one_gait_are_the_same_behavior():
    trot = references.spot_gait(references.TROT)
    assert not far("quadruped", trot, references.spot_gait(references.TROT, shift=0.25))
    assert not far("quadruped", trot, references.spot_gait(references.TROT, step_height=0.07))
    walk = references.walker_gait(references.WALK)
    assert not far("walker", walk, references.walker_gait(references.WALK, step_height=0.12))
    assert not far("walker", walk, references.walker_gait(references.WALK, height=1.17))


def test_a_scooting_walker_is_a_different_behavior():
    # The proposal's own example: the same speed with the torso held low.
    assert far("walker", references.walker_gait(references.WALK), references.walker_gait(references.WALK, height=0.8))
