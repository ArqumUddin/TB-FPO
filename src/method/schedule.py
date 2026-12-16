"""Confidence in the favorite and what it controls (Sections 5.6, 5.7 and 5.9)."""

import typing

import numpy as np


def confidence(n, n0):
    """c, which is 1/2 after n0 holds and never reaches 1."""
    return n / (n + n0)


def hold(n):
    """The counter after a round that the favorite survived. `Settings.holds` says whether a round without rivals is one
    too."""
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


def reach(K, crowd="sum"):
    """The most that the spacing term P_i can be: K - 1 when the crowd is summed over the fellows, and 1 when the ring
    and the mean of the crowd weigh half each (`Settings.crowd`)."""
    return K - 1 if crowd == "sum" else 1


def floor_weight(epsilon, K, crowd="sum"):
    """beta_epsilon, at which the push moves labels only between behaviors of equal return."""
    return epsilon / reach(K, crowd)


def weight(x, epsilon, e_max, K, crowd="sum"):
    """beta, the weight of the push while exploring. beta times `reach` is the allowance, e_max at x = 1."""
    if e_max < epsilon:
        raise ValueError(f"the ceiling e_max = {e_max} is below the tolerance {epsilon}")
    floor = floor_weight(epsilon, K, crowd)
    return floor + (e_max / reach(K, crowd) - floor) * x


def band(x, epsilon, tau_max):
    """tau: how far below the best living return a label may earn and still be shown to the judge (`Settings.shown`).
    epsilon when the search has closed, tau_max, and never less than epsilon, when it is wide open."""
    return epsilon + (max(tau_max, epsilon) - epsilon) * x


def alive_count(x, K_min, K):
    """K_alive: how many labels live while the search is this open. It shrinks with x as rho does, from K to K_min."""
    return int(np.floor(K_min + (K - K_min) * x + 0.5))


def shares(c, K, w_max, favorite, alive=None):
    """w: for every label the probability that a robot draws it. The labels that are `alive` share as all K would,
    and the others draw none."""
    alive = np.ones(K, bool) if alive is None else np.asarray(alive, bool)
    A = int(alive.sum())
    w_favorite = 1 / A + (w_max - 1 / A) * c
    w = np.where(alive, (1 - w_favorite) / (A - 1), 0.0)
    w[favorite] = w_favorite
    return w


class Stop(typing.NamedTuple):
    """Why a run ends. If its favorite is not acceptable, the run says so and has no closing stage."""
    reason: str
    acceptable: bool


def stop(c, ybar, c_stop, y_stop, judge_fits, simulation_fits):
    """Why training ends here, or None if another round follows."""
    if c >= c_stop and ybar >= y_stop:
        return Stop("confident", True)
    if judge_fits and simulation_fits:
        return None
    return Stop("simulation budget" if judge_fits else "budget", ybar >= y_stop)
