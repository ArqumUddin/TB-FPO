"""The judge (Section 5.5): compares two episodes and grades one."""

import typing

import numpy as np


class Unreadable(ValueError):
    """A reply that does not hold one clear answer. It must never count as a vote."""


class Clip(typing.NamedTuple):
    """One label's representative episode. `utility` and `measured` are hidden, only the simulated judge may look."""
    utility: float
    strip: np.ndarray | None = None
    measured: dict | None = None


class Judge:
    """What every judge offers. A judge of its own answers in `_compare` and `_grade`."""

    tries = 1

    def __init__(self):
        self.calls = 0

    def compare(self, first, second):
        """0 if the first clip is better, 1 if the second is."""
        self.calls += 1
        return self._compare(first, second)

    def grade(self, clip):
        """How well the clip shows the task done, from 0 to 1."""
        self.calls += 1
        grade = self._grade(clip)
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
    """Names the clip with the higher hidden utility with probability p. 0.5 is the coin and 1 the oracle."""

    def __init__(self, p, seed):
        super().__init__()
        self.p, self.rng = p, np.random.default_rng(seed)

    def _compare(self, first, second):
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
    """The hidden utility in [0, 1]: a weighted mean of terms, each scaled from `low` (0) to `high` (1), so a `low`
    above `high` makes less better. A term with `gate` has no weight and multiplies the mean of the others instead:
    while it is 0, nothing else counts."""
    def score(term):
        value = measurement["z"][term["entry"]] if "entry" in term else measurement[term["quantity"]]
        shown = "entry" not in term or np.isfinite(measurement.get("spread", 0.0))
        if not (shown and np.isfinite(value)):
            return 0.0
        return float(np.clip((value - term["low"]) / (term["high"] - term["low"]), 0.0, 1.0))
    gates, rest = [t for t in spec if t.get("gate")], [t for t in spec if not t.get("gate")]
    mean = sum(t["weight"] * score(t) for t in rest) / sum(t["weight"] for t in rest) if rest else 1.0
    return float(np.prod([score(t) for t in gates])) * mean if gates else mean


def vote(judge, rival, favorite, M):
    """v_j: how many of M answers go to the rival."""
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
        return None
    return votes


def rate(judge, clip):
    """The grade y, or None if it cannot be read. The mean grade then stays what it was."""
    try:
        return judge.grade(clip)
    except Unreadable:
        return None


def winner(votes, J, M):
    """The rival to install, or None if the favorite holds."""
    won = [j for j, v in votes.items() if v is not None and v > M / 2]
    return max(won, key=lambda j: (votes[j], J[j]), default=None)


def round_fits(calls, K, M, Q, tries=1):
    """Whether the budget Q still covers the worst case of one more round."""
    return calls + tries * (M * (K - 1) + 1) <= Q
