"""What a VLM judge is told, and how its replies are read (Section 5.5 of the proposal)."""

import re
import typing

from src.method.judge import Unreadable


class Task(typing.NamedTuple):
    """`wish` is what the person who set the task wants, in their words, or None where nothing says so."""
    description: str
    frames: int
    interval: float
    rows: int = 1
    wish: str | None = None


def wish(config, name):
    """What the config's `wishes` say is wanted on a task, or None."""
    said = (config.get("wishes") or {}).get(name)
    return " ".join(said.split()) if said else None


def task(config, name, dt):
    """The task's words, what is wanted, and how its strips are cut. `dt` is the length of a control step in
    seconds."""
    strip = config["strips"][name]
    return Task(" ".join(config["descriptions"][name].split()), strip["frames"], strip["every"] * dt,
                strip["frames"] // strip["per_row"], wish(config, name))


_WISH = "\n\nThe person who set the task wants {wish}."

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
    told = task.description + (_WISH.format(wish=task.wish) if task.wish else "")
    return template.format(description=told, strip=strip)


def comparison(task):
    return _fill(_COMPARISON, task, "Each image")


def grading(task):
    return _fill(_GRADING, task, "The image")


def _read(reply, name, answer):
    found = re.fullmatch(rf"{name}: ({answer})\n(?:[ \t]*\n)*REASON: (\S.*)", reply.strip())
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
