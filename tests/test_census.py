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


def test_the_distance_is_the_root_mean_square_gap():
    # Four entries or one, the same gap in each gives the same distance.
    assert census.distance(np.zeros(4), np.full(4, 3.0)) == 3.0
    assert census.distance(np.zeros((2, 4)), np.array([2.0, 0.0, 0.0, 0.0])).tolist() == [1.0, 1.0]


@pytest.mark.parametrize("positions, with_the_first", [
    ((), []), ((5.0,), [True]), ((0.0, 0.8), [True, True]), ((0.0, 3.0, 0.1), [True, False, True])])
def test_groups_are_numbered_also_when_there_are_too_few_to_compare(positions, with_the_first):
    groups = census.group(np.array([[x] * 4 for x in positions]).reshape(-1, 4), DELTA)
    assert [g == groups[0] for g in groups] == with_the_first


def measured(learner, position, score, recovery, spread=0.1, n=1):
    return [{"learner": learner, "z": [position] * 4, "spread": spread, "return": score, "recovery": recovery}] * n


def test_the_report_gives_each_learners_share_of_every_behavior():
    rows = (measured("ppo", 0.0, 100.0, 0.5, n=3) + measured("ppo", 3.0, 99.0, 1.0, n=1)
            + measured("fpopp", 3.0, 99.0, 0.8, n=1) + measured("fpopp", 0.0, 100.0, 0.5, spread=0.9, n=1))
    text = census.report("walker, rung 1", rows, DELTA, tolerance=0.03)
    assert "Tie: **yes**" in text
    # The spread of the last policy is too large for it to have a behavior.
    assert "| A | 75% (3 of 4) | 0% (0 of 2) | 100.0 | 0.50 |" in text
    assert "| B | 25% (1 of 4) | 50% (1 of 2) | 99.0 | 0.90 |" in text
    assert "| no single behavior | 0% (0 of 4) | 50% (1 of 2) | 100.0 | 0.50 |" in text


def test_routes_are_counted_over_all_episodes_of_a_behavior():
    rows = [{"learner": "ppo", "z": [0.0] * 4, "spread": 0.1, "return": 1.0, "routes": r, "clearance": c}
            for r, c in (({"left": 4}, 0.3), ({"left": 3, "none": 1}, -0.1))]
    text = census.report("point_mass", rows, DELTA, tolerance=0.03)
    assert "Tie: **no**" in text and "left 88%, none 12%" in text
    assert "| -0.10 |" in text  # the closest any of them came


def test_equal_scores_of_policies_that_fail_the_task_are_not_called_a_tie():
    def rows(solved):
        return [{"learner": "ppo", "z": [x] * 4, "spread": 0.1, "return": 19.0, "routes": {"none": 4}, "clearance": 0.2,
                 "solved": solved} for x in (0.0, 0.0, 3.0)]
    failed, solved = (census.report("xarm_reach", rows(x), DELTA, tolerance=0.03) for x in (0.0, 1.0))
    assert "Tie: **no**, no behavior solves the task" in failed and "| 0% | none 100% |" in failed
    assert "Tie: **yes**" in solved and "| 100% | none 100% |" in solved


def test_the_report_also_says_what_the_first_measurement_would_have_found():
    # With the start of the episodes included, every policy here looks mixed.
    rows = [{**r, "whole_episode": {"z": r["z"], "spread": 0.9}}
            for r in measured("ppo", 0.0, 100.0, 0.5, n=3) + measured("ppo", 3.0, 99.0, 1.0, n=2)]
    text = census.report("walker, rung 3", rows, DELTA, tolerance=0.03, whole_delta=DELTA)
    assert "Tie: **yes**" in text
    assert "With the first steps included: no tie, 0 behaviors, 100% of policies with no single behavior." in text
