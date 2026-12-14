"""Where past verdicts point, and the targets that challengers are sent to (Section 5.8)."""

import typing

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit


class Direction(typing.NamedTuple):
    g: np.ndarray  # unit vector, or zeros if the verdicts point nowhere
    accuracy: float  # leave-one-out, on past comparisons
    eta: float  # directedness: 0 is the undirected ring


def separation(z, spread, rival, favorite):
    """Delta of one comparison, from the favorite to the rival."""
    # The z of a label without behavior is a row of zeros. Not a number instead keeps
    # the comparison out of the fit.
    shown = np.isfinite(spread[rival]) and np.isfinite(spread[favorite])
    return z[rival] - z[favorite] if shown else np.full(z.shape[1], np.nan)


def fit(gaps, y, strength):
    """g of the model Pr[rival preferred] = 1 / (1 + exp(-g * Delta)).

    One row of `gaps` and one share of votes y = v/M per comparison. `strength` times
    |g|^2 / 2 is added to the loss, so its effect depends on the units of the gaps.
    """
    def loss(g):
        s = gaps @ g
        value = (np.logaddexp(0, s) - y * s).sum() + strength * g @ g / 2
        return value, gaps.T @ (expit(s) - y) + strength * g
    # From zero, so that verdicts without any information give exactly zero.
    return minimize(loss, np.zeros(gaps.shape[1]), jac=True, method="L-BFGS-B",
                    options={"ftol": 1e-14, "gtol": 1e-9, "maxiter": 1000}).x


def accuracy(gaps, y, strength):
    """How often a model fitted to all other comparisons names the winner of the one left out."""
    decided = np.flatnonzero(y != 0.5)  # a draw has no winner, but stays in the fits
    if not len(decided):
        return 0.5
    right = []
    for i in decided:
        others = np.arange(len(y)) != i
        s = gaps[i] @ fit(gaps[others], y[others], strength)
        # A model that leans neither way has guessed, and a guess is right half the time.
        right.append(0.5 + 0.5 * np.sign(s) * np.sign(y[i] - 0.5))
    return float(np.mean(right))


def directedness(acc, L, eta_max, L_min):
    """eta, after L comparisons."""
    return eta_max * max(0.0, 2 * acc - 1) if L >= L_min else 0.0


def _unit(g):
    length = np.linalg.norm(g)
    return g / length if length > 0 else g


def estimate(gaps, y, strength, eta_max, L_min, fixed=None):
    """The direction of improvement and how far to trust it, from all comparisons so far.

    `fixed` is the random-direction control. It replaces the fitted direction only. How
    far it is followed still comes from the fit, or the control would turn itself off.
    """
    gaps, y = np.asarray(gaps, float), np.asarray(y, float)
    if gaps.size:
        measured = np.isfinite(gaps).all(axis=1)
        gaps, y = gaps[measured], y[measured]
    if not len(y):
        return Direction(np.zeros(gaps.shape[-1]), 0.5, 0.0)
    acc = accuracy(gaps, y, strength)
    g = fit(gaps, y, strength) if fixed is None else np.asarray(fixed, float)
    return Direction(_unit(g), acc, directedness(acc, len(y), eta_max, L_min))


def cosine(g, z_favorite, wanted):
    """How well g points from the favorite to the wanted behavior, or None if there is nothing to compare.

    The method never sees this. It is logged to tell a model that is right from one that only fits (Section 7.4).
    """
    if wanted is None:
        return None
    way = wanted - z_favorite
    lengths = np.linalg.norm(g) * np.linalg.norm(way)
    return float(g @ way / lengths) if lengths > 0 else None


def random_units(n, d, rng):
    """n random unit vectors, one per row."""
    draws = rng.normal(size=(n, d))
    return draws / np.linalg.norm(draws, axis=1, keepdims=True)


def scout_label(K, favorite):
    """The challenger that always searches the undirected ring: the last label, unless that is the favorite."""
    return K - 1 if favorite != K - 1 else K - 2


def targets(z_favorite, found, rho, favorite, K, rng, scout=True):
    """Target t_i per directed challenger. A label that is not in the result keeps the undirected ring."""
    if found.eta == 0:
        return {}
    left_out = {favorite, scout_label(K, favorite)} if scout else {favorite}
    directed = [k for k in range(K) if k not in left_out]
    d = len(z_favorite)
    mixed = found.eta * found.g + (1 - found.eta) * random_units(len(directed), d, rng)
    return {k: z_favorite + rho * np.sqrt(d) * _unit(u) for k, u in zip(directed, mixed)}
