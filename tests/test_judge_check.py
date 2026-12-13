"""The offline check of the judge (Section 7.1) on judges whose faults are known, and the estimate."""

import math

import numpy as np
import pytest
import yaml

from tb_fpo import judge, judge_check, prompts, vlm
from tb_fpo.runlog import REPO

EDGES = [0, 1, 2, 4]


class Stub(judge.Judge):
    """Answers with the given function of the two clips."""

    def __init__(self, answer):
        super().__init__()
        self._compare = answer


def pairs(n=400, seed=0):
    """Pairs with random utilities, as many at each whole distance from 0 to 5."""
    rng = np.random.default_rng(seed)
    return [judge_check.Pair(judge.Clip(a), judge.Clip(b), distance=i % 6 + 0.5)
            for i, (a, b) in enumerate(rng.random((n, 2)))]


def test_the_oracle_is_always_right_and_agrees_with_itself():
    result = judge_check.check(judge.SimulatedJudge(p=1.0, seed=0), pairs(), EDGES)
    assert result.accuracy == (1.0, 400) and result.agreement == (1.0, 400)


def test_a_judge_that_always_picks_the_first_strip_is_found_out():
    result = judge_check.check(Stub(lambda first, second: 0), pairs(), EDGES)
    # Right half of the time, like a coin, but a coin would agree with itself half of the time.
    assert result.accuracy == (0.5, 400) and result.agreement == (0.0, 400)
    assert all(share.value == 0.5 for share in result.by_distance.values())


def test_the_simulated_judge_scores_its_p():
    p, n = 0.85, 20_000
    result = judge_check.check(judge.SimulatedJudge(p, seed=1), pairs(n), EDGES)
    assert result.accuracy.value == pytest.approx(p, abs=0.01)
    assert result.agreement.value == pytest.approx(p**2 + (1 - p) ** 2, abs=0.015)


def test_every_pair_is_asked_once_in_each_order():
    seen = []
    first, second = judge.Clip(0.2), judge.Clip(0.8)
    judge_check.check(Stub(lambda a, b: seen.append((a, b)) or 0), [judge_check.Pair(first, second, 1.0)], EDGES)
    assert seen == [(first, second), (second, first)]


def test_accuracy_is_split_by_distance_with_the_number_of_pairs():
    # Right about behaviors that are far apart, wrong about those that are close.
    clips = {i: (judge.Clip(0.2 + i / 100), judge.Clip(0.8 + i / 100)) for i in range(6)}
    given = [judge_check.Pair(*clips[i], distance=d) for i, d in enumerate([0.0, 0.5, 1.0, 1.9, 4.0, 9.0])]
    far = [clip for i in (4, 5) for clip in clips[i]]

    def answer(first, second):
        right = int(second.utility > first.utility)
        return right if first in far else 1 - right

    result = judge_check.check(Stub(answer), given, EDGES)
    assert result.by_distance[(0, 1)] == (0.0, 2) and result.by_distance[(1, 2)] == (0.0, 2)
    assert math.isnan(result.by_distance[(2, 4)].value) and result.by_distance[(2, 4)].pairs == 0
    assert result.by_distance[(4, math.inf)] == (1.0, 2)
    assert result.accuracy == (pytest.approx(1 / 3), 6)


def test_a_pair_below_the_first_edge_is_an_error():
    with pytest.raises(ValueError, match="distance"):
        judge_check.check(judge.SimulatedJudge(1.0, 0), [judge_check.Pair(judge.Clip(0), judge.Clip(1), 0.5)], [1, 2])


def test_two_equally_good_clips_have_no_right_answer():
    equal = judge_check.Pair(judge.Clip(0.5), judge.Clip(0.5), 1.0)
    result = judge_check.check(Stub(lambda a, b: 0), [equal, *pairs(6)], EDGES)
    assert result.accuracy.pairs == 6 and result.agreement.pairs == 7


def test_human_labels_are_compared_with_the_judge_and_with_the_utility():
    better, worse = judge.Clip(0.9), judge.Clip(0.1)
    given = [judge_check.Pair(better, worse, 1.0, human=0), judge_check.Pair(better, worse, 1.0, human=1),
             judge_check.Pair(worse, better, 1.0, human=1), judge_check.Pair(better, worse, 1.0)]
    result = judge_check.check(judge.SimulatedJudge(1.0, 0), given, EDGES)
    assert result.against_human == (pytest.approx(2 / 3), 3)
    # How often the people themselves agree with the hidden utility.
    assert result.human_accuracy == (pytest.approx(2 / 3), 3)


def test_without_human_labels_nothing_is_made_up():
    result = judge_check.check(judge.SimulatedJudge(1.0, 0), pairs(6), EDGES)
    assert result.against_human.pairs == 0 and math.isnan(result.against_human.value)
    assert "| Accuracy against human labels | not measured | 0 |" in judge_check.report(result)


def test_an_unreadable_reply_is_counted_and_is_neither_right_nor_wrong(tmp_path):
    first, second = ("CHOICE: %s\nREASON: Tidier." % word for word in ("first", "second"))
    replies = iter([first, "Hard to say.", "Both.", first, second, first])
    strip = np.zeros((2, 2, 3), np.uint8)
    given = [judge_check.Pair(judge.Clip(0.1, strip), judge.Clip(0.9, strip), 1.0)] * 3
    asked = vlm.VLMJudge(prompts.Task("Carry.", 8, 0.1), 6, tmp_path, lambda text, images: next(replies))
    result = judge_check.check(asked, given, EDGES)
    assert result.unreadable == 2 and asked.calls == 6
    # Only the pair with both answers counts.
    assert result.accuracy == (1.0, 1) and result.agreement == (1.0, 1)
    assert "2 questions" in judge_check.report(result)


def test_the_report_gives_every_share_with_its_number_of_pairs():
    text = judge_check.report(judge_check.check(judge.SimulatedJudge(1.0, 0), pairs(12), EDGES))
    assert "| Accuracy against the hidden utility | 1.00 | 12 |" in text
    assert "| Agreement with itself, order swapped | 1.00 | 12 |" in text
    assert "| Accuracy at distance 2 to 4 | 1.00 | 4 |" in text
    assert "| Accuracy at distance 4 and more | 1.00 | 4 |" in text


# The estimate

PLAN = {
    "strips": {"a": {"frames": 16, "per_row": 8, "gap": 4, "size": [190, 100]},
               "b": {"frames": 2, "per_row": 2, "gap": 0, "size": [10, 20]}},
    "tries": 3,
    "check": {"tasks": ["a", "b"], "pairs_per_bin": {"guess": 10}, "distance_edges": EDGES},
    "final_runs": {"tasks": {"a": {"rungs": [1, 2, 3], "seeds": 20}, "b": {"seeds": 10}},
                   "K": 4, "M": 4, "rounds": {"guess": 30}},
}


def test_the_number_of_calls_and_images():
    check, final = judge_check.estimate(PLAN)
    # Four bins of ten pairs, each asked in both orders, two strips to a question.
    assert check == {"a": {"comparisons": 80, "grades": 0, "calls": 80, "images": 160},
                     "b": {"comparisons": 80, "grades": 0, "calls": 80, "images": 160}}
    # 60 runs of 30 rounds, each with 4 * 3 comparisons and one grade.
    assert final["a"] == {"comparisons": 21600, "grades": 1800, "calls": 23400, "images": 45000}
    assert final["b"] == {"comparisons": 3600, "grades": 300, "calls": 3900, "images": 7500}


def test_every_number_comes_from_the_config():
    plan = {**PLAN, "final_runs": {**PLAN["final_runs"], "M": 8, "K": 3, "rounds": 10}}
    assert judge_check.estimate(plan)[1]["b"]["comparisons"] == 10 * 10 * 8 * 2


def test_guesses_are_marked_as_guesses():
    text = judge_check.request(PLAN)
    assert "| Rounds per run | 30 | **guess** |" in text and "| Pairs per distance range | 10 | **guess** |" in text
    assert "| Labels, K | 4 | chosen |" in text
    known = judge_check.request({**PLAN, "final_runs": {**PLAN["final_runs"], "rounds": 12}})
    assert "| Rounds per run | 12 | chosen |" in known


def test_the_request_has_the_totals_the_size_of_the_images_and_no_prices():
    text = judge_check.request(PLAN)
    assert "27,460" in text  # 160 + 27,300 calls
    assert "a 1548 x 204 with 16 frames" in text and "b 20 x 20 with 2 frames" in text
    assert "no price" in text.lower()
    assert not any(sign in text for sign in ("$", "€", "USD"))


def test_the_request_says_what_unreadable_replies_could_add():
    text = judge_check.request(PLAN)
    assert "| Tries per question | 3 | chosen |" in text
    assert "82,380 calls" in text  # three times 27,460, if every question needed all its tries
    assert "39 questions a round" in text  # what a round has to find free in the budget: 3 * (4 * 3 + 1)


def test_the_projects_own_plan_can_be_estimated():
    plan = yaml.safe_load((REPO / "configs" / "judge_check.yaml").read_text())
    check, final = judge_check.estimate(plan)
    assert set(final) <= set(plan["strips"]) and set(check) <= set(plan["descriptions"])
    text = judge_check.request(plan)
    assert f"{sum(row['calls'] for part in (check, final) for row in part.values()):,}" in text
