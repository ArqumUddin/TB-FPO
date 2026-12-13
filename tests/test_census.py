"""Final policies are grouped by behavior, and a tie is read off the groups."""

import numpy as np
import pytest

from tb_fpo import census

DELTA = 1.0


def policies(*groups):
    """Each group is (count, position, return, spread) along one feature axis."""
    z = np.concatenate([np.full((n, 4), x) + 0.01 * np.arange(n)[:, None] for n, x, _, _ in groups])
    returns = np.concatenate([np.full(n, r) for n, _, r, _ in groups])
    return z, returns, np.concatenate([np.full(n, s) for n, _, _, s in groups])


def test_two_behaviors_with_equal_return_are_a_tie():
    z, returns, spread = policies((12, 0.0, 100.0, 0.1), (8, 3.0, 99.0, 0.1))
    result = census.count(z, returns, spread, DELTA, tolerance=0.03)
    assert [(c.share, c.mean_return) for c in result.clusters] == [(0.6, 100.0), (0.4, 99.0)]
    assert result.tie


def test_a_behavior_that_earns_too_little_is_no_tie():
    z, returns, spread = policies((12, 0.0, 100.0, 0.1), (8, 3.0, 96.0, 0.1))
    result = census.count(z, returns, spread, DELTA, tolerance=0.03)
    assert len(result.clusters) == 2 and not result.tie


def test_behaviors_closer_than_delta_count_as_one():
    z, returns, spread = policies((5, 0.0, 100.0, 0.1), (5, 0.8, 100.0, 0.1))
    result = census.count(z, returns, spread, DELTA, tolerance=0.03)
    assert len(result.clusters) == 1 and not result.tie


def test_a_chain_of_small_steps_does_not_join_two_distant_behaviors():
    z, returns, spread = policies(*[(1, 0.6 * i, 100.0, 0.1) for i in range(8)])
    result = census.count(z, returns, spread, DELTA, tolerance=0.03)
    assert len(result.clusters) > 1 and result.tie


def test_a_policy_that_mixes_behaviors_has_none():
    z, returns, spread = policies((10, 0.0, 100.0, 0.1), (5, 3.0, 100.0, 0.9))
    result = census.count(z, returns, spread, DELTA, tolerance=0.03)
    assert len(result.clusters) == 1 and not result.tie
    assert result.mixed_share == pytest.approx(1 / 3)
    assert result.clusters[0].share == pytest.approx(2 / 3)  # of all seeds


def test_members_point_back_to_the_policies():
    z, returns, spread = policies((2, 3.0, 90.0, 0.1), (3, 0.0, 100.0, 0.1))
    clusters = census.count(z, returns, spread, DELTA, tolerance=0.03).clusters
    assert [sorted(c.members) for c in clusters] == [[2, 3, 4], [0, 1]]
