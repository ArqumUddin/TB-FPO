"""Past verdicts point the search (Section 5.8), as far as they can be trusted."""

import math

import numpy as np
import pytest

from tb_fpo import census, direction

pytestmark = pytest.mark.filterwarnings("error")  # a division by zero is a warning in numpy
STRENGTH = 0.1
SETTINGS = {"strength": STRENGTH, "eta_max": 0.8, "L_min": 4}


def planted(L=40, d=8, M=4, seed=0, scale=1.0):
    """Verdicts of a noisy judge who likes one direction."""
    rng = np.random.default_rng(seed)
    wanted = direction.random_units(1, d, rng)[0]
    gaps = rng.normal(0, 1, (L, d))
    y = rng.binomial(M, 1 / (1 + np.exp(-3 * gaps @ wanted))) / M
    return scale * gaps, y, wanted


def test_a_planted_direction_is_recovered():
    gaps, y, wanted = planted()
    found = direction.estimate(gaps, y, **SETTINGS)
    assert np.linalg.norm(found.g) == pytest.approx(1)
    assert found.g @ wanted > 0.9
    assert found.accuracy > 0.8 and found.eta == pytest.approx(0.8 * (2 * found.accuracy - 1))


@pytest.mark.parametrize("scale", [0.01, 1.0, 100.0])
def test_the_fit_minimizes_the_regularized_logistic_loss(scale):
    # The loss is strictly convex, so a slope of zero is the one minimum. The scales cover
    # the distances of all tasks: about 1 for the arm, about 20 for the quadruped.
    gaps, y, _ = planted(scale=scale)
    g = direction.fit(gaps, y, STRENGTH)
    slope = gaps.T @ (1 / (1 + np.exp(-gaps @ g)) - y) + STRENGTH * g
    assert np.abs(slope).max() < 1e-4 * np.abs(gaps.T @ (0.5 - y)).max()


def test_the_labels_are_soft():
    # One comparison, almost no regularization: the model answers as often as the judge did.
    g = direction.fit(np.array([[2.0, 0.0]]), np.array([0.75]), 1e-9)
    assert 1 / (1 + math.exp(-2 * g[0])) == pytest.approx(0.75, abs=1e-4)
    assert g[1] == 0.0


def test_there_is_no_intercept():
    # Without one it cannot matter which of the two behaviors was the favorite.
    gaps, y, _ = planted()
    assert direction.fit(-gaps, 1 - y, STRENGTH) == pytest.approx(direction.fit(gaps, y, STRENGTH), abs=1e-5)


def test_accuracy_is_counted_on_comparisons_left_out_of_the_fit():
    # Worked out by hand: the others point up every time, and the last rival was up and lost.
    gaps, y = np.array([[2.0], [2.0], [-2.0], [1.0]]), np.array([1.0, 0.75, 0.0, 0.25])
    assert direction.accuracy(gaps, y, STRENGTH) == 0.75


def test_verdicts_of_a_coin_are_not_predicted():
    # With more entries than comparisons the fit explains every verdict it has seen.
    rng, left_out = np.random.default_rng(0), []
    for _ in range(40):
        gaps, y = rng.normal(0, 1, (12, 20)), rng.integers(0, 2, 12).astype(float)
        assert (((gaps @ direction.fit(gaps, y, STRENGTH)) > 0) == (y > 0.5)).all()
        left_out.append(direction.accuracy(gaps, y, STRENGTH))
    assert 0.35 < np.mean(left_out) < 0.6


def test_draws_are_skipped_in_the_accuracy_but_used_in_the_fit():
    gaps, y = np.array([[1.0, 0.0], [2.0, 0.0], [-1.0, 0.0]]), np.array([1.0, 1.0, 0.0])
    assert direction.accuracy(gaps, y, STRENGTH) == 1.0
    more, with_draws = np.vstack([gaps, [[5.0, 0.0], [0.0, 1.0]]]), np.append(y, [0.5, 0.5])
    assert direction.accuracy(more, with_draws, STRENGTH) == 1.0
    assert 0 < direction.fit(more, with_draws, STRENGTH)[0] < direction.fit(gaps, y, STRENGTH)[0]


def test_directedness_grows_from_a_coin_to_a_perfect_model():
    assert direction.directedness(1.0, L=10, eta_max=0.8, L_min=4) == 0.8
    assert direction.directedness(0.75, L=10, eta_max=0.8, L_min=4) == pytest.approx(0.4)


@pytest.mark.parametrize("acc", [0.5, 0.3, 0.0])
def test_directedness_is_zero_for_a_model_no_better_than_a_coin(acc):
    assert direction.directedness(acc, L=10, eta_max=0.8, L_min=4) == 0.0


def test_directedness_is_zero_below_the_minimum_number_of_comparisons():
    assert direction.directedness(1.0, L=3, eta_max=0.8, L_min=4) == 0.0
    assert direction.directedness(1.0, L=4, eta_max=0.8, L_min=4) == 0.8
    gaps, y = np.array([[1.0]] * 4), np.ones(4)
    assert [direction.estimate(gaps[:L], y[:L], **SETTINGS).eta for L in (3, 4)] == [0.0, 0.8]


@pytest.mark.parametrize("gaps, y", [
    (np.random.default_rng(0).normal(0, 1, (10, 3)), np.full(10, 0.5)),  # all draws
    (np.zeros((10, 3)), np.tile([1.0, 0.0], 5)),  # all rivals stood where the favorite did
    (np.zeros((10, 3)), np.ones(10)),  # also if every one of them won
    (np.zeros((0, 3)), np.zeros(0)), ([], []),  # no verdict yet
    ([[1.0, 0.0]] * 10, [1.0, 0.0] * 5),  # the verdicts cancel out
])
@pytest.mark.parametrize("L_min", [0, 4])
def test_verdicts_that_point_nowhere_leave_the_search_undirected(gaps, y, L_min):
    found = direction.estimate(gaps, y, STRENGTH, eta_max=0.8, L_min=L_min)
    assert found.eta == 0.0 and found.accuracy <= 0.5
    assert direction.targets(np.zeros(3), found, 1.0, favorite=0, K=4, rng=np.random.default_rng(0)) == {}


def test_a_comparison_with_a_label_without_behavior_teaches_nothing():
    z, spread = np.array([[1.0, 2.0], [4.0, 6.0], [0.0, 0.0]]), np.array([0.1, 0.1, math.inf])
    assert direction.separation(z, spread, rival=1, favorite=0).tolist() == [3.0, 4.0]
    missing = direction.separation(z, spread, rival=1, favorite=2)
    assert np.isnan(missing).all()
    gaps, y, _ = planted(L=6, d=2)
    plain = direction.estimate(gaps, y, **SETTINGS)
    padded = direction.estimate(np.vstack([gaps, missing]), np.append(y, 1.0), **SETTINGS)
    assert padded.g == pytest.approx(plain.g) and padded[1:] == plain[1:]
    # Nor does it count towards the minimum.
    gaps, y = np.vstack([[[1.0, 0.0]] * 3, missing]), np.ones(4)
    assert direction.estimate(gaps, y, **SETTINGS).eta == 0.0


def found(eta, g=(0.6, 0.8, 0.0)):
    return direction.Direction(np.array(g), accuracy=1.0, eta=eta)


@pytest.mark.parametrize("eta", [0.1, 0.5, 1.0])
def test_targets_lie_on_the_ring(eta):
    z_favorite, rho = np.array([5.0, -2.0, 1.0]), 1.7
    targets = direction.targets(z_favorite, found(eta), rho, favorite=1, K=5, rng=np.random.default_rng(0))
    assert len(targets) == 3
    for t in targets.values():
        assert census.distance(t, z_favorite) == pytest.approx(rho)


def test_a_target_mixes_the_direction_with_a_random_one_by_the_directedness():
    zeta = direction.random_units(2, 3, np.random.default_rng(5))
    targets = direction.targets(np.zeros(3), found(0.7), 2.0, favorite=0, K=4, rng=np.random.default_rng(5))
    for t, random in zip(targets.values(), zeta):
        mixed = 0.7 * np.array([0.6, 0.8, 0.0]) + 0.3 * random
        assert t == pytest.approx(2.0 * math.sqrt(3) * mixed / np.linalg.norm(mixed))


def test_fully_directed_challengers_all_go_the_same_way():
    targets = direction.targets(np.zeros(3), found(1.0), 1.0, favorite=0, K=4, rng=np.random.default_rng(0))
    for t in targets.values():
        assert t == pytest.approx(math.sqrt(3) * np.array([0.6, 0.8, 0.0]))


@pytest.mark.parametrize("K", [2, 3, 4, 6])
def test_the_scout_is_a_challenger_and_is_never_directed(K):
    for favorite in range(K):
        scout = direction.scout_label(K, favorite)
        assert scout in set(range(K)) - {favorite}
        targets = direction.targets(np.zeros(3), found(1.0), 1.0, favorite, K, np.random.default_rng(0))
        assert set(targets) == set(range(K)) - {favorite, scout}


def test_without_a_scout_every_challenger_is_directed():
    targets = direction.targets(np.zeros(3), found(1.0), 1.0, 2, 4, np.random.default_rng(0), scout=False)
    assert set(targets) == {0, 1, 3}


def test_the_undirected_control_has_no_targets_whatever_the_verdicts_say():
    gaps, y, _ = planted()
    undirected = direction.estimate(gaps, y, STRENGTH, eta_max=0.0, L_min=4)
    assert undirected.eta == 0.0 and undirected.accuracy > 0.8
    assert direction.targets(np.zeros(8), undirected, 1.0, 0, 4, np.random.default_rng(0)) == {}


def test_the_random_direction_control_replaces_the_direction_and_nothing_else():
    gaps, y, _ = planted()
    fitted = direction.estimate(gaps, y, **SETTINGS)
    control = direction.estimate(gaps, y, **SETTINGS, fixed=3.0 * np.eye(8)[2])
    assert control.g.tolist() == np.eye(8)[2].tolist()
    assert control[1:] == fitted[1:]


def test_random_directions_have_length_one_and_no_preferred_side():
    units = direction.random_units(20_000, 3, np.random.default_rng(0))
    assert np.linalg.norm(units, axis=1) == pytest.approx(np.ones(20_000))
    assert np.abs(units.mean(axis=0)).max() < 0.02
    assert (units**2).mean(axis=0) == pytest.approx(np.full(3, 1 / 3), abs=0.01)


def test_the_cosine_compares_the_direction_with_the_way_to_the_wanted_behavior():
    here = np.array([1.0, 1.0, 0.0])
    assert direction.cosine(np.array([0.6, 0.8, 0.0]), here, wanted=here + [3.0, 0.0, 0.0]) == pytest.approx(0.6)
    assert direction.cosine(np.array([0.6, 0.8, 0.0]), here, wanted=here - [6.0, 8.0, 0.0]) == pytest.approx(-1)


@pytest.mark.parametrize("g, here, wanted", [
    (np.eye(2)[0], np.zeros(2), None),  # nobody knows where the wanted behavior is
    (np.zeros(2), np.zeros(2), np.ones(2)),  # the verdicts point nowhere
    (np.eye(2)[0], np.ones(2), np.ones(2)),  # it is already there
])
def test_there_is_no_cosine_where_one_of_the_two_directions_is_missing(g, here, wanted):
    assert direction.cosine(g, here, wanted) is None
