"""Names, numbers and tables as the reports show them, and the 95% intervals of shares and medians."""

import math
import statistics
import typing

import numpy as np
from scipy.stats import binom


def title(task, level):
    return task + (f", reward level {level}" if level else "")


def table(header, rows):
    return ["| " + " | ".join(header) + " |", "|---" * len(header) + "|",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def show(value, form=".2f"):
    if value is None:
        return "-"
    return f"{value:{form}}" if math.isfinite(value) else "not a number"


def show_spread(values, form):
    """The mean and the standard deviation over seeds."""
    if any(x is None for x in values):
        return "not measured"
    if not all(map(math.isfinite, values)):
        return "not a number in at least one run"
    if len(values) == 1:
        return f"{values[0]:{form}} (1 seed)"
    return f"{statistics.mean(values):{form}} ± {statistics.stdev(values):{form}}"


def mean(values):
    """The mean of the numbers that are known, or None if none is."""
    known = [x for x in values if x is not None]
    return float(np.mean(known)) if known else None


class Interval(typing.NamedTuple):
    """A number with its 95% interval, from `n` runs of `of`. A share also has its hits."""
    low: float
    middle: float | None
    high: float
    n: int
    of: int
    hits: int | None = None


def rate(hits, n, of=None):
    """A share with Wilson's interval. Unlike the usual one it has a width at 0 and at 1 too."""
    of = n if of is None else of
    if not n:
        return Interval(0.0, None, 1.0, 0, of, 0)
    z, share = 1.959964, hits / n
    center, half = share + z**2 / (2 * n), z * math.sqrt(share * (1 - share) / n + z**2 / (4 * n**2))
    low, high = ((center + side * half) / (1 + z**2 / n) for side in (-1, 1))
    return Interval(0.0 if hits == 0 else low, share, 1.0 if hits == n else high, n, of, hits)


def typical(values):
    """The median with its interval from ranks, which asks nothing of the numbers but their order."""
    x = sorted(v for v in values if v is not None and not math.isnan(v))
    if not x:
        return Interval(-math.inf, None, math.inf, 0, len(values))
    rank = int(binom.ppf(0.025, len(x), 0.5))
    low, high = (x[rank - 1], x[-rank]) if rank else (-math.inf, math.inf)
    return Interval(low, float(np.median(x)), high, len(x), len(values))


def above(a, b):
    """Whether a is above b: True, False if it is below, and None if the intervals overlap."""
    if a.low > b.high:
        return True
    return False if a.high < b.low else None


def show_rate(x):
    return f"{100 * x.middle:.0f}% ({x.hits} of {x.n}), {100 * x.low:.0f}% to {100 * x.high:.0f}%" if x.n else "-"


def show_typical(x, form=".2f"):
    """Infinity is shown as `never`, as only the time until something happened can have it."""
    if x.middle is None:
        return "not recorded" if x.of else "-"
    low, middle, high = ("never" if v == math.inf else f"{v:{form}}" for v in (x.low, x.middle, x.high))
    return (middle + (f" ({low} to {high})" if x.low > -math.inf else " (too few runs)")
            + (f", {x.n} of {x.of} recorded" if x.n < x.of else ""))
