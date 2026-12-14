"""Delta is fixed from drawn reference motions, before any trained policy is looked at."""

import json

import numpy as np
import pytest
import yaml

from tb_fpo import features, references
from tb_fpo.runlog import REPO

SCALES = {k: np.array(v) for k, v in json.loads((REPO / "configs/feature_scales.json").read_text()).items()}
CENSUS = yaml.safe_load((REPO / "configs/census.yaml").read_text())


def closest(motions, scale):
    gaps = [float(features.distance((a / scale), (b / scale))) for i, a in enumerate(motions) for b in motions[i + 1 :]]
    return min(gaps)


@pytest.mark.parametrize("name", list(features.TASKS))
def test_delta_is_half_the_distance_of_the_two_closest_reference_motions(name):
    assert CENSUS["delta"][name] == pytest.approx(closest(references.MOTIONS[name](), SCALES[name]) / 2, rel=0.01)


@pytest.mark.parametrize("name, size", [("walker", 11), ("quadruped", 24)])
def test_the_delta_from_before_belongs_to_the_gaits_and_entries_of_that_time(name, size):
    gaits = [m[:size] for m in references.MOTIONS[name]()[:-1]]  # the limp stands last
    assert CENSUS["without_side"]["delta"][name] == pytest.approx(closest(gaits, SCALES[name][:size]) / 2, rel=0.01)


@pytest.mark.parametrize("name, draw, even, together", [
    ("walker", references.walker_gait, [references.WALK], [references.HOP]),
    ("quadruped", references.spot_gait, [references.TROT, references.PACE], [references.BOUND])])
@pytest.mark.parametrize("shift", [0.0, 0.25, 0.3])
def test_no_foot_leads_in_a_drawn_gait_except_in_a_limp(name, draw, even, together, shift):
    pairs = len(features.PAIRS[name])
    for lift_off in even + together:
        np.testing.assert_allclose(draw(lift_off, shift=shift)[-pairs:], 0, atol=1e-6)
        np.testing.assert_allclose(draw(lift_off, shift=shift, limp=True)[-pairs:], 1, atol=1e-6)


def test_a_limp_changes_only_the_lift_of_the_left_feet_and_who_leads():
    # Entries of Spot: 6 for the torso, then per foot FL, FR, HL, HR the height, its deviation and
    # the time on the ground, then 6 for pairs of feet and 2 for who leads.
    even, limp = (np.asarray(references.spot_gait(references.TROT, limp=x)) for x in (False, True))
    changed = np.flatnonzero(np.abs(even - limp) > 1e-6).tolist()
    assert changed == [6, 8, 10, 12, 24, 25]
    np.testing.assert_allclose(limp[[6, 8, 10, 12]], even[[6, 8, 10, 12]] / 2, rtol=1e-5)
    even, limp = (np.asarray(references.walker_gait(references.WALK, limp=x)) for x in (False, True))
    assert np.flatnonzero(np.abs(even - limp) > 1e-6).tolist() == [5, 7, 11]


def test_a_limp_is_another_behavior_than_the_even_gait():
    assert far("walker", references.walker_gait(references.WALK), references.walker_gait(references.WALK, limp=True))
    assert far("quadruped", references.spot_gait(references.TROT), references.spot_gait(references.TROT, limp=True))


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
