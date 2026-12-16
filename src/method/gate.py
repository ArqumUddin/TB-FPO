"""The gate (Section 5.4): return decides first, and only ties go to the judge."""

import numpy as np

from src.behavior import census


def stand_in(J_ref, J_favorite):
    """J_ref, the highest measured return of any favorite so far. It starts at minus infinity."""
    return max(J_ref, float(J_favorite)) if np.isfinite(J_favorite) else J_ref


def gaps(z, spread, favorite):
    """D of every label from the favorite. Infinite if either of the two has no behavior."""
    shown = np.isfinite(spread) & np.isfinite(spread[favorite])
    D = np.where(shown, census.distance(z, z[favorite]), np.inf)
    D[favorite] = 0.0
    return D


def consistent(D, spread, favorite, delta, mixed="spread"):
    """Which labels show one behavior each (`Settings.mixed`). `spread`: their spread is at most delta / 2. `excess`:
    their spread beyond the favorite's, the square root of spread^2 - spread_fav^2, is no larger than their distance
    D from the favorite. Beside a favorite without a behavior that is spread <= D."""
    spread = np.asarray(spread, float)
    if mixed == "spread":
        return spread <= delta / 2
    own = spread[favorite] ** 2 if np.isfinite(spread[favorite]) else 0.0
    return np.isfinite(spread) & (spread**2 - own <= np.asarray(D, float) ** 2)


def bins(J, D, spread, favorite, J_ref, epsilon, delta, mixed="spread", floor=None):
    """One name per label: favorite, ahead, behind, duplicate, mixed or rival. `D` is what `gaps` gives. With a
    `floor` (`Settings.shown`) a label is behind below it and nothing is ahead, so return installs nobody."""
    steady = consistent(D, spread, favorite, delta, mixed)

    def name(k):
        if k == favorite:
            return "favorite"
        if floor is not None:
            if not np.isfinite(J[k]) or J[k] < floor:
                return "behind"
        elif not np.isfinite(J[k]) or J[k] < J_ref - epsilon:
            return "behind"
        elif J[k] > J_ref + epsilon:
            return "ahead"
        if not D[k] >= delta:
            return "duplicate"
        return "rival" if steady[k] else "mixed"
    return [name(k) for k in range(len(J))]


def _labels(names, name):
    return [k for k, other in enumerate(names) if other == name]


def clusters(names, J, z, delta):
    """The rivals as lists of labels, one list per behavior. The first label of each stands for it."""
    rivals = sorted(_labels(names, "rival"), key=lambda k: -J[k])
    numbers = census.group(z[rivals], np.nextafter(delta, 0))
    return [[k for k, n in zip(rivals, numbers) if n == number] for number in dict.fromkeys(numbers)]


def fresh(clusters, D, z, rejected, delta):
    """The clusters that the judge may meet, in order, and those it may not (`Settings.pick`). A cluster whose first
    label is within delta of a place where the judge rejected one is that rejected behavior, unchanged, and is not
    shown. The others come most different from the favorite first: first those with no label that was ever rejected,
    then those that moved more than delta since. `rejected` holds (label, z, round) for every rejection."""
    places = [np.asarray(place, float) for _, place, _ in rejected]
    labels = {label for label, _, _ in rejected}
    unchanged = [c for c in clusters if any(census.distance(z[c[0]], place) <= delta for place in places)]
    shown = [c for c in clusters if c not in unchanged]
    return sorted(shown, key=lambda c: (bool(labels & set(c)), -D[c[0]])), unchanged


def installed_by_return(names, J, favorite, J_ref, epsilon):
    """The label that takes over without the judge, or None. Algorithm 2, lines 8 to 11."""
    candidates = _labels(names, "ahead")
    if not candidates and not J[favorite] >= J_ref - epsilon:
        candidates = _labels(names, "rival")
    return max(candidates, key=lambda k: J[k], default=None)


def check_switch(J_new, J_ref, epsilon):
    """Raises if a new favorite breaks Proposition 2. To be called on every switch, whoever made it."""
    if not J_new >= J_ref - epsilon:
        raise RuntimeError(f"Proposition 2 is broken: a label with return {J_new} was made the favorite, "
                           f"but the stand-in is {J_ref} and the tolerance {epsilon}")
