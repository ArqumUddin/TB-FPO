"""The gate (Section 5.4): return decides first, and only ties go to the judge.

Labels are numbered from 0. J, z and spread hold one row per label, with z already divided
by the feature scales.
"""

import numpy as np

from src.behavior import census


def stand_in(J_ref, J_favorite):
    """J_ref, the highest measured return of any favorite so far. It starts at minus infinity."""
    # Kept for the whole run, so a value from broken physics would shut the gate for good.
    return max(J_ref, float(J_favorite)) if np.isfinite(J_favorite) else J_ref


def gaps(z, spread, favorite):
    """D of every label from the favorite. Infinite if either of the two has no behavior."""
    # Without a behavior z is a row of zeros, which says nothing about where the label is.
    shown = np.isfinite(spread) & np.isfinite(spread[favorite])
    D = np.where(shown, census.distance(z, z[favorite]), np.inf)
    D[favorite] = 0.0
    return D


def bins(J, z, spread, favorite, J_ref, epsilon, delta):
    """One name per label: favorite, ahead, behind, duplicate, mixed or rival."""
    D = gaps(z, spread, favorite)

    def name(k):
        if k == favorite:
            return "favorite"
        if not np.isfinite(J[k]) or J[k] < J_ref - epsilon:
            return "behind"
        if J[k] > J_ref + epsilon:
            return "ahead"
        # Asked this way round, a number that is missing never makes a rival.
        if not D[k] >= delta:
            return "duplicate"
        return "rival" if spread[k] <= delta / 2 else "mixed"
    return [name(k) for k in range(len(J))]


def _labels(names, name):
    return [k for k, other in enumerate(names) if other == name]


def clusters(names, J, z, delta):
    """The rivals as lists of labels, one list per behavior. The first label of each stands for it."""
    rivals = sorted(_labels(names, "rival"), key=lambda k: -J[k])
    # `group` also joins what is exactly delta apart. For the gate that is a tie already.
    numbers = census.group(z[rivals], np.nextafter(delta, 0))
    return [[k for k, n in zip(rivals, numbers) if n == number] for number in dict.fromkeys(numbers)]


def installed_by_return(names, J, favorite, J_ref, epsilon):
    """The label that takes over without the judge, or None. Algorithm 2, lines 8 to 11."""
    candidates = _labels(names, "ahead")
    if not candidates and not J[favorite] >= J_ref - epsilon:  # the favorite has slipped
        candidates = _labels(names, "rival")
    return max(candidates, key=lambda k: J[k], default=None)


def check_switch(J_new, J_ref, epsilon):
    """Raises if a new favorite breaks Proposition 2. To be called on every switch, whoever made it."""
    if not J_new >= J_ref - epsilon:
        raise RuntimeError(f"Proposition 2 is broken: a label with return {J_new} was made the favorite, "
                           f"but the stand-in is {J_ref} and the tolerance {epsilon}")
