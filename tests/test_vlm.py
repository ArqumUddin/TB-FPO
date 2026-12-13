"""The VLM judge: what it sends, what it keeps, and that it never asks more than it may.

No model is asked here. The function that would send a question is replaced by a list of replies.
"""

import json

import numpy as np
import pytest
from PIL import Image

from tb_fpo import judge, prompts, vlm

TASK = prompts.Task("Carry the cup to the shelf.", frames=8, interval=0.1)
BETTER = judge.Clip(0.9, np.full((4, 6, 3), 200, np.uint8))
WORSE = judge.Clip(0.1234, np.full((4, 6, 3), 50, np.uint8))
FIRST, SECOND = "CHOICE: first\nREASON: It spills less.", "CHOICE: second\nREASON: It is tidier."
GRADE = "GRADE: 0.7\nREASON: It spills a little."


class Sender:
    """Stands in for the paid call: hands out replies and remembers the questions."""

    def __init__(self, *replies):
        self.replies, self.sent = list(replies), []

    def __call__(self, text, images):
        self.sent.append((text, images))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def entries(directory):
    return [json.loads(p.read_text()) for p in sorted(directory.glob("*.json"))]


@pytest.fixture
def ask(tmp_path):
    def make(*replies, cap=100, tries=1):
        sender = Sender(*replies)
        return vlm.VLMJudge(TASK, cap, tmp_path, sender, tries), sender
    return make


def test_without_an_approved_budget_there_is_no_judge(tmp_path):
    with pytest.raises(vlm.NoBudget, match="budget.*approv"):
        vlm.VLMJudge(TASK, 100, tmp_path)
    assert list(tmp_path.iterdir()) == []


def test_it_answers_like_every_other_judge(ask):
    j, _ = ask(FIRST, SECOND, GRADE)
    assert isinstance(j, judge.Judge)
    assert (j.compare(BETTER, WORSE), j.compare(BETTER, WORSE), j.grade(BETTER)) == (0, 1, 0.7)
    assert j.calls == 3


def test_a_vote_shows_the_strips_in_both_orders(ask):
    j, sender = ask(FIRST, SECOND, FIRST, SECOND)
    assert judge.vote(j, rival=BETTER, favorite=WORSE, M=4) == 4
    shown = [[image[0, 0, 0] for image in images] for _, images in sender.sent]
    assert shown == [[200, 50], [50, 200], [200, 50], [50, 200]]


def test_the_hidden_utility_is_never_sent(ask):
    j, sender = ask(FIRST, GRADE)
    j.compare(WORSE, BETTER)
    j.grade(WORSE)
    assert sender.sent[0][0] == prompts.comparison(TASK) and sender.sent[1][0] == prompts.grading(TASK)
    assert [len(images) for _, images in sender.sent] == [2, 1]
    assert all(type(image) is np.ndarray for _, images in sender.sent for image in images)


def test_no_question_is_sent_once_the_cap_is_reached(ask):
    j, sender = ask(FIRST, GRADE, FIRST, GRADE, cap=2)
    j.compare(BETTER, WORSE)
    j.grade(BETTER)
    for question in (lambda: j.compare(BETTER, WORSE), lambda: j.grade(BETTER)):
        with pytest.raises(vlm.CapReached, match="2"):
            question()
    assert len(sender.sent) == 2 and j.calls == 2


def test_a_clip_without_a_strip_is_refused_before_anything_is_sent(ask):
    j, sender = ask(FIRST)
    with pytest.raises(ValueError, match="strip"):
        j.compare(BETTER, judge.Clip(0.5))
    assert sender.sent == [] and j.calls == 0


def test_justifications_are_kept_next_to_the_verdicts(ask, tmp_path):
    j, _ = ask(SECOND, GRADE)
    j.compare(WORSE, BETTER)
    j.grade(WORSE)
    comparison, grade = entries(tmp_path)
    assert (comparison["kind"], comparison["answer"], comparison["reason"]) == ("compare", 1, "It is tidier.")
    assert (grade["kind"], grade["answer"], grade["reason"]) == ("grade", 0.7, "It spills a little.")
    # Stored with the hidden preference, so that every verdict can be scored later.
    assert comparison["utility"] == [0.1234, 0.9] and grade["utility"] == [0.1234]
    assert comparison["reply"] == SECOND and TASK.description in comparison["prompt"]
    # A person can look at what the judge looked at.
    for name, clip in zip(comparison["strips"], (WORSE, BETTER)):
        np.testing.assert_array_equal(np.asarray(Image.open(tmp_path / name)), clip.strip)
    assert len(list(tmp_path.glob("*.png"))) == 2  # the same strip is kept once


def test_an_unreadable_reply_is_recorded_as_an_error_and_is_no_vote(ask, tmp_path):
    j, _ = ask("Both are fine.")
    with pytest.raises(judge.Unreadable):
        j.compare(BETTER, WORSE)
    (entry,) = entries(tmp_path)
    assert entry["reply"] == "Both are fine." and "Unreadable" in entry["error"]
    assert "answer" not in entry
    assert j.calls == 1  # it was asked, so it is paid


def test_an_unreadable_reply_is_asked_again_and_every_try_is_paid_and_kept(ask, tmp_path):
    j, sender = ask("Both are fine.", SECOND, "Hm.", GRADE, tries=2)
    assert j.compare(WORSE, BETTER) == 1 and j.grade(BETTER) == 0.7
    assert j.calls == len(sender.sent) == 4
    assert [("error" in e, e.get("answer")) for e in entries(tmp_path)] == [
        (True, None), (False, 1), (True, None), (False, 0.7)]
    # The same question, word for word and in the same order.
    (text, images), (again, shown) = sender.sent[:2]
    assert text == again and all(a is b for a, b in zip(images, shown))


def test_after_the_last_try_the_answer_stays_unreadable(ask):
    j, sender = ask("Hm.", "Hm.", "Hm.", tries=3)
    with pytest.raises(judge.Unreadable):
        j.compare(BETTER, WORSE)
    assert j.calls == len(sender.sent) == 3


def test_a_second_try_is_not_sent_beyond_the_cap(ask):
    j, sender = ask(FIRST, "Hm.", FIRST, cap=2, tries=2)
    j.compare(BETTER, WORSE)
    with pytest.raises(vlm.CapReached):
        j.compare(BETTER, WORSE)
    assert j.calls == len(sender.sent) == 2


def test_only_unreadable_replies_are_tried_again(ask):
    j, sender = ask(ConnectionError("gone"), FIRST, tries=2)
    with pytest.raises(ConnectionError):
        j.compare(BETTER, WORSE)
    assert len(sender.sent) == 1


def test_a_judge_that_never_asks_is_refused(ask):
    with pytest.raises(ValueError, match="tries"):
        ask(tries=0)


def test_one_bad_reply_does_not_stop_a_vote(ask):
    j, _ = ask(FIRST, "Hm.", "Hm.", tries=2)
    votes = {1: judge.vote(j, rival=BETTER, favorite=WORSE, M=4)}
    assert votes == {1: None} and judge.winner(votes, {1: 10.0}, M=4) is None


def test_a_question_that_fails_on_its_way_is_counted_and_recorded(ask, tmp_path):
    j, _ = ask(ConnectionError("gone"))
    with pytest.raises(ConnectionError):
        j.grade(BETTER)
    (entry,) = entries(tmp_path)
    assert "gone" in entry["error"] and "answer" not in entry
    assert j.calls == 1


def test_a_question_is_on_record_before_it_is_sent(tmp_path):
    def send(text, images):
        assert len(entries(tmp_path)) == 1
        raise KeyboardInterrupt  # the run is stopped while it waits for the reply
    with pytest.raises(KeyboardInterrupt):
        vlm.VLMJudge(TASK, 100, tmp_path, send).grade(BETTER)
    assert vlm.VLMJudge(TASK, 100, tmp_path, send).calls == 1


def test_a_restart_does_not_reset_the_cap(ask):
    j, _ = ask(FIRST, FIRST, cap=2)
    before = j.state()
    j.compare(BETTER, WORSE)
    j.compare(BETTER, WORSE)
    resumed, sender = ask(FIRST, cap=2)
    resumed.restore(before)  # an older state than what has been spent since
    assert resumed.calls == 2
    with pytest.raises(vlm.CapReached):
        resumed.compare(BETTER, WORSE)
    assert sender.sent == []
