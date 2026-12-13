"""The gate (Section 5.4): return decides first, and the judge sees ties only."""

import math
import subprocess
import sys

import numpy as np
import pytest

from tb_fpo import gate

EPSILON, DELTA, J_REF = 2.0, 1.0, 100.0  # exact in binary, so that the boundaries are too
NO_BEHAVIOR = math.inf


def sorted_into(J, position, spread, favorite_spread=0.0, J_favorite=J_REF):
    """The bin of one challenger. The favorite stands at 0 and behavior runs along one line."""
    z = np.array([[0.0] * 4, [position] * 4])
    names = gate.bins(np.array([J_favorite, J]), z, np.array([favorite_spread, spread]), 0, J_REF, EPSILON, DELTA)
    assert names[0] == "favorite"
    return names[1]


@pytest.mark.parametrize("J, position, spread, expected", [
    (102.5, 3.0, 0.0, "ahead"),
    (102.0, 3.0, 0.0, "rival"),  # ahead only by more than epsilon
    (98.0, 3.0, 0.0, "rival"),  # behind only by more than epsilon
    (97.5, 3.0, 0.0, "behind"),
    (100.0, 0.75, 0.0, "duplicate"),
    (100.0, -1.0, 0.0, "rival"),  # at distance delta it is a different behavior
    (100.0, 1.0, 0.5, "rival"),  # a spread of delta/2 is still one behavior
    (100.0, 1.0, 0.625, "mixed"),
    # Return goes first, then distance, then spread.
    (102.5, 0.0, 9.0, "ahead"),
    (97.5, 0.0, 9.0, "behind"),
    (100.0, 0.75, 9.0, "duplicate"),
])
def test_every_bin_and_its_boundaries(J, position, spread, expected):
    assert sorted_into(J, position, spread) == expected


def test_the_band_lies_around_the_stand_in_and_not_around_the_sitting_favorite():
    assert sorted_into(97.5, 3.0, 0.0, J_favorite=96.0) == "behind"
    assert sorted_into(101.0, 3.0, 0.0, J_favorite=96.0) == "rival"


def test_the_favorite_may_be_any_label():
    z = np.array([[3.0] * 4, [0.0] * 4, [0.5] * 4])
    assert gate.bins(np.full(3, 100.0), z, np.zeros(3), 2, J_REF, EPSILON, DELTA) == ["rival", "duplicate", "favorite"]


@pytest.mark.parametrize("favorite_at", [0.0, 3.0])
def test_a_policy_without_behavior_is_never_a_rival(favorite_at):
    # Its z is a row of zeros, which may or may not be near the favorite.
    z = np.array([[favorite_at] * 4, [0.0] * 4])
    names = gate.bins(np.full(2, 100.0), z, np.array([0.0, NO_BEHAVIOR]), 0, J_REF, EPSILON, DELTA)
    assert names == ["favorite", "mixed"]


def test_nothing_is_a_duplicate_of_a_favorite_without_behavior():
    assert sorted_into(100.0, 0.0, 0.1, favorite_spread=NO_BEHAVIOR) == "rival"


@pytest.mark.parametrize("J", [math.nan, math.inf, -math.inf])
def test_a_return_from_broken_physics_is_behind(J):
    assert sorted_into(J, 3.0, 0.0) == "behind"


@pytest.mark.parametrize("position, spread", [(math.nan, 0.0), (3.0, math.nan)])
def test_a_behavior_that_is_not_a_number_is_never_a_rival(position, spread):
    assert sorted_into(100.0, position, spread) in ("duplicate", "mixed")


def test_distances_from_the_favorite_are_infinite_without_a_behavior():
    z, spread = np.array([[0.0] * 4, [2.0] * 4, [0.0] * 4]), np.array([0.1, 0.1, NO_BEHAVIOR])
    assert gate.gaps(z, spread, 0).tolist() == [0.0, 2.0, math.inf]
    assert gate.gaps(z, spread, 2).tolist() == [math.inf, math.inf, 0.0]


def rivals_at(*positions):
    return ["favorite"] + ["rival"] * len(positions), np.array([[0.0] * 4] + [[x] * 4 for x in positions])


def test_close_rivals_are_one_behavior_and_the_top_earner_stands_for_it():
    names, z = rivals_at(3.0, 3.5, -3.0)
    assert gate.clusters(names, np.array([100.0, 99.0, 101.0, 100.0]), z, DELTA) == [[2, 1], [3]]


def test_rivals_at_distance_delta_are_two_behaviors():
    names, z = rivals_at(3.0, 4.0)
    assert gate.clusters(names, np.array([100.0, 99.0, 101.0]), z, DELTA) == [[2], [1]]


def test_only_rivals_are_clustered():
    names, z = rivals_at(3.0, 3.1, 3.2, 3.3, 3.4)
    names[2:] = ["ahead", "behind", "duplicate", "mixed"]
    assert gate.clusters(names, np.full(6, 100.0), z, DELTA) == [[1]]
    assert gate.clusters(["favorite", "behind"], np.full(2, 100.0), z[:2], DELTA) == []


def test_the_stand_in_is_the_highest_return_of_any_favorite():
    J_ref = -math.inf  # no favorite has been measured yet
    for J_favorite, expected in ((90.0, 90.0), (95.0, 95.0), (93.0, 95.0), (math.nan, 95.0), (math.inf, 95.0)):
        J_ref = gate.stand_in(J_ref, J_favorite)
        assert J_ref == expected


def by_return(names, J):
    return gate.installed_by_return(names, np.array(J), names.index("favorite"), J_REF, EPSILON)


def test_the_top_earner_ahead_is_installed_without_the_judge():
    assert by_return(["favorite", "ahead", "ahead", "rival"], [100.0, 103.0, 104.0, 101.0]) == 2


def test_ahead_goes_before_the_slipped_favorite():
    assert by_return(["rival", "ahead", "favorite"], [101.0, 103.0, 90.0]) == 1


def test_a_slipped_favorite_is_replaced_by_the_top_earning_rival():
    assert by_return(["favorite", "rival", "rival", "mixed"], [97.5, 99.0, 100.0, 102.0]) == 2
    assert by_return(["favorite", "rival"], [math.nan, 99.0]) == 1


def test_a_favorite_exactly_epsilon_below_the_stand_in_has_not_slipped():
    assert by_return(["favorite", "rival"], [98.0, 100.0]) is None


def test_the_favorite_holds_when_every_label_drops_out_also_if_it_has_slipped():
    assert by_return(["favorite", "behind", "duplicate", "mixed"], [90.0, 91.0, 100.0, 100.0]) is None


def test_a_switch_below_the_band_is_an_error():
    gate.check_switch(98.0, J_REF, EPSILON)
    for J in (97.5, math.nan):
        with pytest.raises(RuntimeError, match="Proposition 2"):
            gate.check_switch(J, J_REF, EPSILON)


def test_judged_switches_cannot_wear_the_return_down_step_by_step():
    # Each rival earns 1.5 less than the favorite before it, which is within epsilon.
    favorite, J_ref, installed = 100.0, -math.inf, [100.0]
    for _ in range(10):
        J_ref = gate.stand_in(J_ref, favorite)
        z = np.array([[0.0] * 4, [3.0] * 4])
        names = gate.bins(np.array([favorite, favorite - 1.5]), z, np.zeros(2), 0, J_ref, EPSILON, DELTA)
        if names[1] == "rival":  # and the judge always prefers it
            favorite -= 1.5
            installed.append(favorite)
    assert installed == [100.0, 98.5]


def test_no_sequence_of_switches_goes_below_the_stand_in_minus_epsilon():
    # Proposition 2 under the worst judge there is: it always installs the rival that earns least.
    rng, K, routes = np.random.default_rng(0), 4, {"return": 0, "judge": 0}
    for _ in range(200):
        favorite, J_ref, best_ever = 0, -math.inf, -math.inf
        for _ in range(20):
            J, z = 100 + rng.normal(0, 2, K), rng.normal(0, 1, (K, 4))
            spread = rng.choice([0.1, 0.9, NO_BEHAVIOR], K)
            best_ever = max(best_ever, J[favorite])
            J_ref = gate.stand_in(J_ref, J[favorite])
            assert J_ref == best_ever
            names = gate.bins(J, z, spread, favorite, J_ref, EPSILON, DELTA)
            new, route = gate.installed_by_return(names, J, favorite, J_ref, EPSILON), "return"
            if new is None:
                new = min((c[0] for c in gate.clusters(names, J, z, DELTA)), key=lambda j: J[j], default=None)
                route = "judge"
            if new is not None:
                gate.check_switch(J[new], J_ref, EPSILON)
                assert new != favorite and J[new] >= best_ever - EPSILON
                best_ever, J_ref, favorite = max(best_ever, J[new]), gate.stand_in(J_ref, J[new]), new
                routes[route] += 1
    assert min(routes.values()) > 100  # both kinds of switch were really tried


def test_the_rules_run_without_jax():
    # They are used beside a training job and should not touch the GPU.
    code = "import sys; from tb_fpo import gate, judge, schedule, direction; sys.exit('jax' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
