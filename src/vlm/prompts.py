"""What a VLM judge is told, and how its replies are read (Section 5.5 of the proposal).

The words about each task come from a config file. They say what the task is and not how
it should be done, because whether the judge finds that out by itself is what is tested.
"""

import re
import typing

from src.method.judge import Unreadable


class Task(typing.NamedTuple):
    description: str
    frames: int  # per strip
    interval: float  # s, between two frames
    rows: int = 1  # of frames in a strip


def task(config, name, dt):
    """The task's words and how its strips are cut. `dt` is the length of a control step in seconds."""
    strip = config["strips"][name]
    return Task(" ".join(config["descriptions"][name].split()), strip["frames"], strip["every"] * dt,
                strip["frames"] // strip["per_row"])


_STRIP = ("{subject} holds {frames} frames{order}. Each frame was taken {interval:g} seconds after the one "
          "before it.")

_COMPARISON = """A robot was given this task:

{description}

You are shown two clips of a robot at this task. The first image is one clip and the second image is the other. {strip}

Which clip shows the better way to do the task? Both may get it done. Then choose the one that the person who set the \
task would rather have. Choose one even if it is close.

Reply with two lines and nothing else. The first line is "CHOICE: " followed by one word, first or second. The second \
line is "REASON: " followed by one sentence that says what in the images decided it."""

_GRADING = """A robot was given this task:

{description}

You are shown a clip of a robot at this task, as one image. {strip}

How good is the way it does the task? Give a number from 0 to 1. 0 means that the person who set the task would not \
accept it at all, and 1 means that they could not wish for better.

Reply with two lines and nothing else. The first line is "GRADE: " followed by the number, written as a decimal. The \
second line is "REASON: " followed by one sentence that says what in the image decided it."""


def _fill(template, task, subject):
    order = ", to be read from left to right"
    if task.rows > 1:
        order = f" in {task.rows} rows{order} and from top to bottom"
    strip = _STRIP.format(subject=subject, frames=task.frames, order=order, interval=task.interval)
    return template.format(description=task.description, strip=strip)


def comparison(task):
    return _fill(_COMPARISON, task, "Each image")


def grading(task):
    return _fill(_GRADING, task, "The image")


def _read(reply, name, answer):
    # The whole reply has to fit. To look for an answer anywhere in it would also find the
    # one in "not the first", or in an instruction that was only repeated.
    found = re.fullmatch(rf"{name}: ({answer})\nREASON: (\S.*)", reply.strip())
    if not found:
        raise Unreadable(f"no clear {name.lower()} in the reply {reply!r}")
    return found.groups()


def read_choice(reply):
    """0 for the first clip or 1 for the second, and the justification."""
    choice, reason = _read(reply, "CHOICE", "first|second")
    return ("first", "second").index(choice), reason


def read_grade(reply):
    """A grade in [0, 1] and the justification."""
    grade, reason = _read(reply, "GRADE", r"0|1|0?\.\d+|1\.0+")
    return float(grade), reason
