"""Confidence in the favorite and what it controls (Sections 5.6, 5.7 and 5.9).

The state is the hold counter n and the mean grade ybar. Both start at 0.
"""

import typing

import numpy as np


def confidence(n, n0):
    """c, which is 1/2 after n0 holds and never reaches 1."""
    return n / (n + n0)


def hold(n):
    """The counter after a round that the favorite survived. A round without rivals is one too."""
    return n + 1


def retention(D, rho_max):
    """The share of the counter that a successor at distance D from the old favorite inherits."""
    return float(np.exp(-D**2 / (2 * rho_max**2)))


def switch(n, D, rho_max):
    """The counter after a new favorite was installed, by return or by the judge."""
    return n * retention(D, rho_max)


def smooth(ybar, y, alpha):
    """The mean grade after one more grade y."""
    return (1 - alpha) * ybar + alpha * y


def openness(c, ybar):
    """x: the search closes in only if the favorite is both proven and well graded."""
    return max(1 - c, 1 - ybar)


def radius(x, rho_min, rho_max):
    return rho_min + (rho_max - rho_min) * x


def floor_weight(epsilon, K):
    """beta_epsilon, at which the push moves labels only between behaviors of equal return."""
    return epsilon / (K - 1)


def weight(x, epsilon, e_max, K):
    """beta, the weight of the push while exploring."""
    if e_max < epsilon:  # the weight would grow while the search closes
        raise ValueError(f"the ceiling e_max = {e_max} is below the tolerance {epsilon}")
    floor = floor_weight(epsilon, K)
    return floor + (e_max / (K - 1) - floor) * x


def shares(c, K, w_max, favorite):
    """w: for every label the probability that a robot draws it."""
    w_favorite = 1 / K + (w_max - 1 / K) * c
    w = np.full(K, (1 - w_favorite) / (K - 1))
    w[favorite] = w_favorite
    return w


class Stop(typing.NamedTuple):
    reason: str  # "confident", "budget" or "simulation budget"
    acceptable: bool  # if not, the run reports that it found no acceptable behavior, and has no closing stage


def stop(c, ybar, c_stop, y_stop, judge_fits, simulation_fits):
    """Why training ends here, or None if another round follows.

    The last two say whether one more round still fits into Q (`judge.round_fits`) and
    into the simulation budget.
    """
    if c >= c_stop and ybar >= y_stop:
        return Stop("confident", True)
    if judge_fits and simulation_fits:
        return None
    return Stop("simulation budget" if judge_fits else "budget", ybar >= y_stop)
