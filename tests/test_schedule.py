"""Confidence and what it controls (Sections 5.6, 5.7 and 5.9)."""

import math

import numpy as np
import pytest

from tb_fpo import schedule

# The figure "The schedule evaluated on an invented history" of the proposal. Its caption
# gives the settings, and the share of the counter that each of the two switches keeps.
N0, RHO_MIN, RHO_MAX, YBAR, K, W_MAX = 4, 0.15, 1.0, 1.0, 4, 0.75
SWITCHES = {6: 0.80, 11: 0.05}
CONFIDENCE = [0.000, 0.200, 0.333, 0.429, 0.500, 0.556, 0.500, 0.556, 0.600, 0.636, 0.667, 0.091, 0.259, 0.375, 0.459,
              0.524, 0.574, 0.615, 0.649]
RADIUS = [1.000, 0.830, 0.717, 0.636, 0.575, 0.528, 0.575, 0.528, 0.490, 0.459, 0.433, 0.923, 0.780, 0.681, 0.609,
          0.555, 0.512, 0.477, 0.448]
SHARE = [0.250, 0.350, 0.417, 0.464, 0.500, 0.528, 0.500, 0.528, 0.550, 0.568, 0.583, 0.295, 0.380, 0.438, 0.480,
         0.512, 0.537, 0.558, 0.575]


def history():
    """The counter n after every round. A switch is given by the distance that keeps the stated share."""
    n = 0.0
    yield n
    for round_ in range(1, len(CONFIDENCE)):
        if round_ in SWITCHES:
            n = schedule.switch(n, RHO_MAX * math.sqrt(-2 * math.log(SWITCHES[round_])), RHO_MAX)
        else:
            n = schedule.hold(n)
        yield n


def test_the_history_drawn_in_the_proposal_comes_out_number_by_number():
    # The figure rounds to three digits, half of the last one is 0.0005.
    for i, n in enumerate(history()):
        c = schedule.confidence(n, N0)
        rho = schedule.radius(schedule.openness(c, YBAR), RHO_MIN, RHO_MAX)
        w = schedule.shares(c, K, W_MAX, favorite=2)
        assert c == pytest.approx(CONFIDENCE[i], abs=0.000501), f"confidence, round {i}"
        assert rho / RHO_MAX == pytest.approx(RADIUS[i], abs=0.000501), f"radius, round {i}"
        assert w[2] == pytest.approx(SHARE[i], abs=0.000501), f"share, round {i}"


def test_confidence_starts_at_zero_reaches_half_at_n0_and_never_one():
    assert [schedule.confidence(n, 4) for n in (0, 4)] == [0.0, 0.5]
    assert schedule.confidence(1e6, 4) < 1


def test_a_near_successor_inherits_the_counter_and_a_far_one_does_not():
    assert schedule.retention(0.0, rho_max=2.0) == 1.0
    assert schedule.retention(2.0, rho_max=2.0) == pytest.approx(math.exp(-0.5))
    assert schedule.switch(6.0, 2.0, rho_max=2.0) == pytest.approx(6 * math.exp(-0.5))
    # A favorite without behavior is at no distance from its successor that could be measured.
    assert schedule.switch(6.0, math.inf, rho_max=2.0) == 0.0


def test_the_mean_grade_starts_at_zero_and_moves_by_alpha():
    first = schedule.smooth(0.0, 0.8, alpha=0.25)
    assert first == pytest.approx(0.2)
    assert schedule.smooth(first, 0.4, alpha=0.25) == pytest.approx(0.75 * 0.2 + 0.25 * 0.4)


@pytest.mark.parametrize("c, ybar, x", [
    (0.9, 0.9, 0.1),  # proven and well graded
    (0.2, 0.9, 0.8),  # unproven
    (0.9, 0.2, 0.8),  # proven, but poorly graded
    (0.0, 0.0, 1.0),
])
def test_the_search_closes_only_if_the_favorite_is_proven_and_well_graded(c, ybar, x):
    assert schedule.openness(c, ybar) == pytest.approx(x)


def test_the_radius_runs_between_its_limits():
    assert [schedule.radius(x, 1.0, 5.0) for x in (0.0, 0.5, 1.0)] == [1.0, 3.0, 5.0]


def test_the_allowance_runs_from_the_tolerance_to_its_ceiling():
    epsilon, e_max, K = 30.0, 300.0, 4
    assert schedule.floor_weight(epsilon, K) == 10.0
    assert [schedule.weight(x, epsilon, e_max, K) for x in (0.0, 0.5, 1.0)] == [10.0, 55.0, 100.0]
    assert schedule.weight(1.0, epsilon, e_max, K) * (K - 1) == e_max


def test_a_ceiling_below_the_tolerance_is_refused():
    # The weight would otherwise grow as the search closes.
    with pytest.raises(ValueError, match="e_max"):
        schedule.weight(0.5, epsilon=30.0, e_max=20.0, K=4)


@pytest.mark.parametrize("c", [0.0, 0.3, 0.99])
def test_shares_sum_to_one_and_challengers_get_equal_parts(c):
    w = schedule.shares(c, 5, 0.6, favorite=1)
    assert w.sum() == pytest.approx(1)
    assert w[1] == pytest.approx(0.2 + 0.4 * c)
    assert np.delete(w, 1) == pytest.approx((1 - w[1]) / 4)


def stop(c=0.0, ybar=0.0, judge_fits=True, simulation_fits=True):
    return schedule.stop(c, ybar, c_stop=0.75, y_stop=0.5, judge_fits=judge_fits, simulation_fits=simulation_fits)


def test_training_goes_on_until_the_favorite_is_both_proven_and_well_graded():
    assert stop(c=0.9, ybar=0.4) is None
    assert stop(c=0.7, ybar=0.9) is None
    assert stop(c=0.75, ybar=0.5) == ("confident", True)


def test_training_stops_when_a_budget_runs_out():
    assert stop(c=0.1, ybar=0.6, judge_fits=False) == ("budget", True)
    assert stop(c=0.1, ybar=0.6, simulation_fits=False) == ("simulation budget", True)


@pytest.mark.parametrize("out_of", ["judge_fits", "simulation_fits"])
def test_running_out_with_a_poor_grade_means_no_acceptable_behavior(out_of):
    assert stop(c=0.99, ybar=0.49, **{out_of: False}).acceptable is False


def test_a_favorite_that_is_done_in_the_last_affordable_round_counts_as_confident():
    assert stop(c=0.8, ybar=0.6, judge_fits=False, simulation_fits=False).reason == "confident"
