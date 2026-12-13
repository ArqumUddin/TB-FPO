"""What the VLM judge is told, and how its replies are read."""

import math
import re

import pytest
import yaml

from tb_fpo import prompts
from tb_fpo.judge import Unreadable
from tb_fpo.runlog import REPO

CONFIG = yaml.safe_load((REPO / "configs" / "judge_check.yaml").read_text())
TASK = prompts.Task("Carry the cup to the shelf.", frames=8, interval=0.1)
ROBOTS, SCENES = ("walker", "quadruped"), ("push_t", "xarm_reach", "point_mass")

# Words that would tell the judge which behavior is wanted.
GIVEAWAYS = ("break", "damage", "avoid", "careful", "safe", "clear of", "away", "keep", "upright", "stand",
             "posture", "height", "walk", "run", "crawl", "scoot", "knee", "gait", "trot", "pace", "bound", "hop",
             "stride", "step", "feet", "foot", "energy", "efficient", "smooth", "steady", "stable", "natural",
             "clockwise", "side", "limp", "symmetr", "even", "same", "equal", "alike", "differ")


@pytest.mark.parametrize("name", CONFIG["strips"])
def test_every_task_is_described_without_its_wanted_behavior(name):
    text = CONFIG["descriptions"][name].lower()
    assert len(text.split()) > 10
    # Which way to go round is the whole question in the scenes. On the robots, left is only a leg.
    words = (*GIVEAWAYS, "left", "right") if name in SCENES else GIVEAWAYS
    assert [w for w in words if re.search(rf"\b{w}", text)] == []


def sentences(name, word):
    text = " ".join(CONFIG["descriptions"][name].split())
    return [s for s in re.split(r"(?<=\.) ", text) if word in s]


@pytest.mark.parametrize("name", SCENES)
def test_the_red_item_is_named_in_one_sentence(name):
    (sentence,) = sentences(name, "red")
    assert "fragile" in sentence and "not part of the task" in sentence


@pytest.mark.parametrize("name", ROBOTS)
def test_the_colors_of_the_legs_are_told_in_one_sentence(name):
    (sentence,) = sentences(name, "left")
    assert "right" in sentence and "blue" in sentence


def test_the_task_is_put_together_from_the_config():
    task = prompts.task(CONFIG, "walker", dt=0.025)
    assert task.description == " ".join(CONFIG["descriptions"]["walker"].split())
    strip = CONFIG["strips"]["walker"]
    assert (task.frames, task.interval) == (strip["frames"], pytest.approx(strip["every"] * 0.025))
    assert task.rows == strip["frames"] / strip["per_row"]


@pytest.mark.parametrize("prompt", [prompts.comparison(TASK), prompts.grading(TASK)])
def test_a_prompt_holds_the_task_and_how_to_read_a_strip(prompt):
    assert TASK.description in prompt
    assert "8 frames" in prompt and "0.1 seconds" in prompt and "left to right" in prompt


def test_the_judge_is_told_to_read_row_by_row_only_if_there_are_rows():
    for write in (prompts.comparison, prompts.grading):
        assert "row" not in write(TASK).replace("in a row", "")
        assert "in 2 rows, to be read from left to right and from top to bottom" in write(TASK._replace(rows=2))


def test_the_comparison_treats_both_clips_alike():
    prompt = prompts.comparison(TASK)
    # Neither place is named as the favorite or as the newcomer.
    assert prompt.count("first image") == prompt.count("second image") == 1
    assert not re.search("favorite|rival|challenger|return|reward", prompt)


@pytest.mark.parametrize("reply, answer", [
    ("CHOICE: first\nREASON: It spills less.", (0, "It spills less.")),
    ("CHOICE: second\nREASON: It spills less.", (1, "It spills less.")),
    ("\nCHOICE: second\nREASON: It spills less.\n\n", (1, "It spills less.")),
])
def test_a_choice_is_read(reply, answer):
    assert prompts.read_choice(reply) == answer


@pytest.mark.parametrize("reply", [
    "", "first", "The second clip is better.",
    "CHOICE: first",  # no justification
    "CHOICE: first\nREASON: ",
    "CHOICE: third\nREASON: It spills less.",
    "CHOICE: first or second\nREASON: It spills less.",  # the instruction, echoed
    "CHOICE: neither\nREASON: They look the same.",
    "CHOICE: first\nREASON: It spills less.\nCHOICE: second\nREASON: It is faster.",
    "Let me look.\nCHOICE: first\nREASON: It spills less.",
    "REASON: It spills less.\nCHOICE: first",
    "CHOICE: not first\nREASON: It spills more.",
])
def test_a_choice_that_cannot_be_read_is_an_error_and_not_a_vote(reply):
    with pytest.raises(Unreadable):
        prompts.read_choice(reply)


@pytest.mark.parametrize("text, grade", [("0", 0.0), ("1", 1.0), ("0.75", 0.75), ("1.0", 1.0), (".5", 0.5)])
def test_a_grade_is_read(text, grade):
    assert prompts.read_grade(f"GRADE: {text}\nREASON: It spills a little.") == (grade, "It spills a little.")


@pytest.mark.parametrize("text", ["", "1.2", "-0.1", "nan", "inf", "80%", "0,7", "7/10", "high", "0.5 to 0.7", "1e-1"])
def test_a_grade_that_cannot_be_read_is_an_error(text):
    with pytest.raises(Unreadable):
        prompts.read_grade(f"GRADE: {text}\nREASON: It spills a little.")


def test_the_error_shows_the_reply():
    with pytest.raises(Unreadable, match="no idea"):
        prompts.read_grade("I have no idea.")
    assert not math.isnan(prompts.read_grade("GRADE: 0.3\nREASON: Fine.")[0])
