"""The judge (Section 5.5): what it answers, how answers become a verdict, and what they cost."""

import json
import math

import numpy as np
import pytest
from scipy.stats import binom

from tb_fpo import judge

GOOD, BAD = judge.Clip(0.9), judge.Clip(0.2)


class Scripted(judge.Judge):
    """Gives fixed answers and remembers what it was shown."""

    def __init__(self, answers=(), grade=0.5):
        super().__init__()
        self.answers, self.fixed_grade, self.seen = list(answers), grade, []

    def _compare(self, first, second):
        self.seen.append((first, second))
        return self._say(self.answers.pop(0))

    def _grade(self, clip):
        return self._say(self.fixed_grade)

    def _say(self, answer):
        if answer is None:
            raise judge.Unreadable("no clear answer")
        return answer


def test_the_oracle_always_names_the_better_clip():
    oracle = judge.SimulatedJudge(p=1.0, seed=0)
    assert [oracle.compare(GOOD, BAD) for _ in range(50)] == [0] * 50
    assert [oracle.compare(BAD, GOOD) for _ in range(50)] == [1] * 50


@pytest.mark.parametrize("p", [0.5, 0.7, 0.85])
def test_the_simulated_judge_is_right_with_probability_p_in_either_order(p):
    simulated, n = judge.SimulatedJudge(p, seed=1), 20_000
    for pair, right in (((GOOD, BAD), 0), ((BAD, GOOD), 1)):
        share = np.mean([simulated.compare(*pair) == right for _ in range(n)])
        assert share == pytest.approx(p, abs=4 * math.sqrt(p * (1 - p) / n))


def test_answers_to_the_same_question_are_independent():
    simulated = judge.SimulatedJudge(p=0.7, seed=2)
    right = np.array([simulated.compare(GOOD, BAD) == 0 for _ in range(20_000)], float)
    assert abs(np.corrcoef(right[:-1], right[1:])[0, 1]) < 4 / math.sqrt(len(right))


def test_the_oracle_calls_two_equal_clips_a_draw():
    assert judge.vote(judge.SimulatedJudge(p=1.0, seed=0), GOOD, GOOD, M=4) == 2


def test_the_simulated_grade_is_the_hidden_utility():
    assert judge.SimulatedJudge(p=0.5, seed=0).grade(BAD) == 0.2


@pytest.mark.parametrize("grade", [-0.1, 1.1, math.nan])
def test_a_grade_outside_zero_to_one_is_refused(grade):
    with pytest.raises(ValueError, match="grade"):
        Scripted(grade=grade).grade(GOOD)


def test_every_call_is_counted_comparisons_and_grades_alike():
    simulated = judge.SimulatedJudge(p=0.85, seed=0)
    judge.vote(simulated, GOOD, BAD, M=4)
    simulated.grade(GOOD)
    assert simulated.calls == 5


def test_an_interrupted_judge_continues_with_the_same_answers():
    simulated = judge.SimulatedJudge(p=0.6, seed=3)
    judge.vote(simulated, GOOD, BAD, M=8)
    saved = json.loads(json.dumps(simulated.state()))  # as it comes back from a file
    uninterrupted = [simulated.compare(GOOD, BAD) for _ in range(200)]
    resumed = judge.SimulatedJudge(p=0.6, seed=99)
    resumed.restore(saved)
    assert [resumed.compare(GOOD, BAD) for _ in range(200)] == uninterrupted
    assert resumed.calls == simulated.calls == 208


def test_half_of_the_answers_are_given_in_each_order():
    scripted = Scripted(answers=[0, 0, 0, 0])
    # Always "the first one": a judge swayed by the order alone ends in a draw.
    assert judge.vote(scripted, GOOD, BAD, M=4) == 2
    assert scripted.seen.count((GOOD, BAD)) == scripted.seen.count((BAD, GOOD)) == 2


def test_the_vote_counts_the_answers_for_the_rival():
    # The rival is shown first, second, first, second.
    assert judge.vote(Scripted(answers=[0, 1, 0, 1]), GOOD, BAD, M=4) == 4
    assert judge.vote(Scripted(answers=[1, 0, 1, 0]), GOOD, BAD, M=4) == 0
    assert judge.vote(Scripted(answers=[0, 1, 0, 0]), GOOD, BAD, M=4) == 3


@pytest.mark.parametrize("answers, asked", [([None], 1), ([0, 1, None], 3), ([0, 1, 0, None], 4)])
def test_a_pairing_with_an_unreadable_answer_has_no_verdict(answers, asked):
    scripted = Scripted(answers=answers)
    assert judge.vote(scripted, GOOD, BAD, M=4) is None
    # Nothing can save the pairing any more, so no further question is paid for.
    assert scripted.calls == asked


def test_only_an_unreadable_answer_is_forgiven():
    class Broken(judge.Judge):
        def _compare(self, first, second):
            raise ConnectionError("gone")
    with pytest.raises(ConnectionError):
        judge.vote(Broken(), GOOD, BAD, M=4)


def test_a_grade_that_cannot_be_read_is_none():
    assert judge.rate(Scripted(grade=0.4), GOOD) == 0.4
    assert judge.rate(Scripted(grade=None), GOOD) is None


@pytest.mark.parametrize("M", [0, 3])
def test_a_number_of_answers_that_cannot_be_split_in_half_is_refused(M):
    with pytest.raises(ValueError, match="even"):
        judge.vote(Scripted(), GOOD, BAD, M)


J = np.array([10.0, 11.0, 12.0, 9.0])


def test_a_rival_wins_with_more_than_half_of_the_answers():
    assert judge.winner({1: 3}, J, M=4) == 1


def test_a_draw_keeps_the_favorite():
    assert judge.winner({1: 2, 2: 2}, J, M=4) is None


def test_without_rivals_nobody_wins():
    assert judge.winner({}, J, M=4) is None


def test_the_favorite_stays_ahead_of_a_rival_without_a_verdict():
    assert judge.winner({1: None}, J, M=4) is None
    assert judge.winner({1: 3, 2: None}, J, M=4) == 1


def test_most_votes_win_even_against_a_higher_return():
    assert judge.winner({1: 4, 2: 3, 3: 3}, J, M=4) == 1


def test_return_decides_between_equal_votes():
    assert judge.winner({1: 3, 2: 3, 3: 3}, J, M=4) == 2


@pytest.mark.parametrize("M, expected", [(4, 0.084), (8, 0.058)])
def test_an_inferior_rival_wins_as_often_as_the_proposal_says(M, expected):
    # Single answers are right with probability 0.7, so 0.3 go to the worse rival.
    exact = sum(binom.pmf(v, M, 0.3) for v in range(M + 1) if judge.winner({1: v}, J, M) == 1)
    assert round(exact, 3) == expected
    assert exact <= math.exp(-2 * M * 0.2**2)  # the bound of Proposition 3
    simulated, n = judge.SimulatedJudge(p=0.7, seed=4), 20_000
    wins = np.mean([judge.winner({1: judge.vote(simulated, BAD, GOOD, M)}, J, M) == 1 for _ in range(n)])
    assert wins == pytest.approx(exact, abs=4 * math.sqrt(exact * (1 - exact) / n))


def test_a_round_starts_only_if_its_worst_case_still_fits():
    # With K=4 and M=4: three rivals with four answers each, and one grade.
    assert judge.round_fits(calls=87, K=4, M=4, Q=100)
    assert not judge.round_fits(calls=88, K=4, M=4, Q=100)


def test_the_worst_case_counts_every_try():
    assert judge.round_fits(calls=74, K=4, M=4, Q=100, tries=2)
    assert not judge.round_fits(calls=75, K=4, M=4, Q=100, tries=2)


def test_the_budget_is_never_exceeded():
    rng, K, M, Q = np.random.default_rng(0), 4, 4, 150
    simulated = judge.SimulatedJudge(p=0.85, seed=0)
    while judge.round_fits(simulated.calls, K, M, Q):
        for _ in range(rng.integers(K)):
            judge.vote(simulated, GOOD, BAD, M)
        simulated.grade(GOOD)
    assert Q - (M * (K - 1) + 1) < simulated.calls <= Q


SPEC = [{"quantity": "height", "low": 0.5, "high": 1.5, "weight": 3.0},
        {"quantity": "energy", "low": 400.0, "high": 200.0, "weight": 1.0}]  # less is better


def test_the_utility_is_the_weighted_mean_of_scaled_quantities():
    assert judge.utility({"height": 1.0, "energy": 250.0}, SPEC) == pytest.approx((3 * 0.5 + 0.75) / 4)


def test_each_term_is_clipped_before_the_mean():
    # A very tall walker cannot make up for wasted energy.
    assert judge.utility({"height": 99.0, "energy": 9999.0}, SPEC) == pytest.approx(0.75)
    assert judge.utility({"height": -99.0, "energy": 0.0}, SPEC) == pytest.approx(0.25)


def test_a_term_may_name_an_entry_of_the_behavior():
    spec = [{"entry": 1, "low": 0.0, "high": 4.0, "weight": 1.0}]
    assert judge.utility({"z": [9.0, 1.0, 9.0]}, spec) == pytest.approx(0.25)


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("low, high", [(0.0, 1.0), (1.0, 0.0)])
def test_a_value_that_could_not_be_measured_earns_nothing(value, low, high):
    terms = {"low": low, "high": high, "weight": 1.0}
    assert judge.utility({"energy": value}, [{"quantity": "energy", **terms}]) == 0.0
    assert judge.utility({"z": [value]}, [{"entry": 0, **terms}]) == 0.0


def test_a_policy_without_behavior_earns_nothing_for_its_placeholder():
    # Its z is all zeros, which would look ideal where small is good.
    spec = [{"entry": 0, "low": 1.0, "high": 0.0, "weight": 1.0}]
    assert judge.utility({"z": [0.0], "spread": 0.1}, spec) == 1.0
    assert judge.utility({"z": [0.0], "spread": math.inf}, spec) == 0.0
