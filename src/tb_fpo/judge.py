"""The judge (Section 5.5): compares two episodes and grades one. It sees ties only.

Its answers choose between behaviors. They never become reward.
"""

import typing

import numpy as np


class Unreadable(ValueError):
    """A reply that does not hold one clear answer. It must never count as a vote."""


class Clip(typing.NamedTuple):
    """One label's representative episode."""
    utility: float  # hidden: how well the task was really done. Only the simulated judge may look
    strip: np.ndarray | None = None  # the frames, for a judge that looks at pictures
    measured: dict | None = None  # hidden too: what the utility was worked out from, for the reports


class Judge:
    """What every judge offers. A judge of its own answers in `_compare` and `_grade`."""

    def __init__(self):
        self.calls = 0  # comparisons and grades together, as both are paid from Q

    def compare(self, first, second):
        """0 if the first clip is better, 1 if the second is."""
        # Counted before it is asked. A call that fails may still have to be paid.
        self.calls += 1
        return self._compare(first, second)

    def grade(self, clip):
        """How well the clip shows the task done, from 0 to 1."""
        self.calls += 1
        grade = self._grade(clip)
        # One grade that is not a number would stay in the running mean for good.
        if not 0 <= grade <= 1:
            raise ValueError(f"a grade has to be between 0 and 1, not {grade}")
        return grade

    def state(self):
        """All that an interrupted run needs to go on, ready for a JSON file."""
        return {"calls": self.calls}

    def restore(self, state):
        self.calls = state["calls"]

    def _compare(self, first, second):
        raise NotImplementedError

    def _grade(self, clip):
        raise NotImplementedError


class SimulatedJudge(Judge):
    """Names the clip with the higher hidden utility with probability p (Section 7.1).

    p = 0.5 is the coin and p = 1 the oracle.
    """

    def __init__(self, p, seed):
        super().__init__()
        self.p, self.rng = p, np.random.default_rng(seed)

    def _compare(self, first, second):
        # Of two equal clips the first counts as better. Every pair is shown in both
        # orders, so for the oracle that is a draw, which keeps the favorite.
        better = int(second.utility > first.utility)
        return better if self.rng.random() < self.p else 1 - better

    def _grade(self, clip):
        return clip.utility

    def state(self):
        return {**super().state(), "rng": self.rng.bit_generator.state}

    def restore(self, state):
        super().restore(state)
        self.rng.bit_generator.state = state["rng"]


def utility(measurement, spec):
    """The hidden utility in [0, 1]: a weighted mean of terms, each scaled from `low` (0) to `high` (1).

    `low` may be the larger of the two, for quantities that should be small. A term names
    a measured quantity, or with `entry` one number of the behavior z.
    """
    def score(term):
        value = measurement["z"][term["entry"]] if "entry" in term else measurement[term["quantity"]]
        # The z of a policy without behavior is a row of zeros that nobody measured.
        shown = "entry" not in term or np.isfinite(measurement.get("spread", 0.0))
        if not (shown and np.isfinite(value)):
            return 0.0
        return float(np.clip((value - term["low"]) / (term["high"] - term["low"]), 0.0, 1.0))
    return sum(t["weight"] * score(t) for t in spec) / sum(t["weight"] for t in spec)


def vote(judge, rival, favorite, M):
    """v_j: how many of M answers go to the rival. Each order gets half, as the order can sway a judge.

    None if an answer cannot be read. Without it the two orders are no longer even, so the pairing
    has no verdict: the favorite keeps its place against this rival, and no direction is fitted to it.
    """
    if M < 2 or M % 2:
        raise ValueError(f"M has to be even, so that both orders get as many answers, not {M}")
    votes = 0
    try:
        for m in range(M):
            if m % 2 == 0:
                votes += judge.compare(rival, favorite) == 0
            else:
                votes += judge.compare(favorite, rival) == 1
    except Unreadable:
        return None  # the answers still missing could not change that, so they are not paid for
    return votes


def rate(judge, clip):
    """The grade y, or None if it cannot be read. The mean grade then stays what it was."""
    try:
        return judge.grade(clip)
    except Unreadable:
        return None


def winner(votes, J, M):
    """The rival to install, or None if the favorite holds. `votes` maps each rival to its v_j,
    or to None where there was no verdict."""
    won = [j for j, v in votes.items() if v is not None and v > M / 2]
    return max(won, key=lambda j: (votes[j], J[j]), default=None)


def round_fits(calls, K, M, Q, tries=1):
    """Whether a round may start. At worst every challenger is compared, the favorite is graded, and
    every question needs all its tries."""
    return calls + tries * (M * (K - 1) + 1) <= Q
