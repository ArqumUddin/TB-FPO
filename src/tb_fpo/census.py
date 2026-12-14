"""The census of ties (Section 7.1): which behaviors chance alone ends in."""

import collections
import string
import typing

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage


def seeds(config, task, learner):
    """How many runs a learner has on every rung of a task. They are numbered from 0, and Phase 1 trained the first."""
    return min(config["seeds"], config.get("fewer_seeds", {}).get(task, {}).get(learner, config["seeds"]))


def distance(z, other):
    """`features.distance` without JAX, for the rules that decide between rounds."""
    return np.sqrt(np.mean((z - other) ** 2, axis=-1))


def group(z, delta):
    """One number per row of z, the same for rows that are one behavior: no more than delta apart."""
    if len(z) < 2:  # too few for a linkage
        return np.ones(len(z), int)
    points = z / np.sqrt(z.shape[1])  # plain distance is now D
    # Average linkage. Single linkage would follow a chain of small steps and join
    # behaviors that are far apart.
    return fcluster(linkage(points, "average"), delta, "distance")


class Cluster(typing.NamedTuple):
    members: list  # indices of policies
    share: float  # of all seeds
    mean_return: float
    z: np.ndarray


class Census(typing.NamedTuple):
    clusters: list  # largest first
    mixed_share: float  # seeds whose policy has no single behavior
    tie: bool


def count(z, returns, spread, delta, tolerance):
    """Groups policies by behavior. `tolerance` is epsilon as a share of the top return."""
    consistent = np.flatnonzero(spread <= delta / 2)
    clusters = []
    labels = group(z[consistent], delta)
    for label in np.unique(labels):
        members = consistent[labels == label]
        clusters.append(Cluster(members.tolist(), len(members) / len(z),
                                float(returns[members].mean()), z[members].mean(axis=0)))
    clusters.sort(key=lambda c: -c.share)
    tied = False
    if clusters:
        top = max(c.mean_return for c in clusters)
        level = [c for c in clusters if c.mean_return >= top - tolerance * abs(top)]
        tied = any(distance(a.z, b.z) >= delta for a in level for b in level)
    return Census(clusters, 1 - len(consistent) / len(z), tied)


_QUALITY = [("energy_per_distance", "Energy per distance (J/m)", ".0f"), ("recovery", "Recovers from a push", ".2f"),
            ("friction_return", "Return, changed friction", ".1f"), ("payload_return", "Return, payload", ".1f"),
            ("limp", "Limp (0 to 1)", ".2f"), ("torso_height", "Torso height (m)", ".2f")]


def _check_same_quantities(title, rows):
    """Results of an older measurement lack some columns, which would then just be missing."""
    known = set().union(*rows)
    lacking = [known - set(r) for r in rows if known - set(r)]
    if lacking:
        raise ValueError(f"{title}: {len(lacking)} of {len(rows)} policies were measured without "
                         f"{', '.join(sorted(set().union(*lacking)))}. Measure them again.")


def _routes(rows):
    total = sum((collections.Counter(r["routes"]) for r in rows), collections.Counter())
    return ", ".join(f"{route} {100 * n / total.total():.0f}%" for route, n in total.most_common())


def report(title, rows, delta, tolerance, whole_delta=None, without_side_delta=None):
    """The census of one task and rung as a table, with one row per behavior.

    The policies of all learners are grouped together, so that a behavior has the same
    letter for each of them. The other two deltas give, in a line each, what the earlier ways
    to measure a behavior would have found.
    """
    _check_same_quantities(title, rows)
    z, returns, spread = (np.array([r[k] for r in rows]) for k in ("z", "return", "spread"))
    result = count(z, returns, spread, delta, tolerance)
    learners = list(dict.fromkeys(r["learner"] for r in rows))
    quality = [(k, label, form) for k, label, form in _QUALITY if k in rows[0]]
    routes = "routes" in rows[0]
    header = ["Behavior", *learners, "Mean return", *(label for _, label, _ in quality)]
    header += ["Solved"] if "solved" in rows[0] else []
    header += ["Routes", "Closest to the fragile item (m)"] if routes else []

    def line(name, members):
        chosen, cells = [rows[i] for i in members], [name]
        for learner in learners:
            n, of = (sum(r["learner"] == learner for r in group) for group in (chosen, rows))
            cells.append(f"{100 * n / of:.0f}% ({n} of {of})")
        cells.append(f"{np.mean([r['return'] for r in chosen]):.1f}")
        cells += [f"{np.nanmean([r[k] for r in chosen]):{form}}" for k, _, form in quality]
        cells += [f"{100 * np.mean([r['solved'] for r in chosen]):.0f}%"] if "solved" in rows[0] else []
        cells += [_routes(chosen), f"{min(r['clearance'] for r in chosen):.2f}"] if routes else []
        return "| " + " | ".join(cells) + " |"

    beside = []
    for how, key, old_delta in (("Without the entry for which foot leads", "without_side", without_side_delta),
                                ("With the first steps included", "whole_episode", whole_delta)):
        if old_delta is not None:
            z, spread = (np.array([r[key][k] for r in rows]) for k in ("z", "spread"))
            before = count(z, returns, spread, old_delta, tolerance)
            beside += ["", f"{how}: {'a tie' if before.tie else 'no tie'}, {len(before.clusters)} "
                           f"behaviors, {100 * before.mixed_share:.0f}% of policies with no single behavior."]
    grouped = [i for c in result.clusters for i in c.members]
    mixed = [i for i in range(len(rows)) if i not in grouped]
    names = [string.ascii_uppercase[i] if i < 26 else f"#{i + 1}" for i in range(len(result.clusters))]
    verdict = f"Tie: **{'yes' if result.tie else 'no'}**"
    # Policies that all get stuck in the same trap also earn the same. The choice
    # between them is of no interest.
    if all(r.get("solved", 1) < 0.5 for r in rows):
        verdict = "Tie: **no**, no behavior solves the task"
    lines = [f"### {title}", "", verdict, "",
             "| " + " | ".join(header) + " |", "|---" * len(header) + "|",
             *(line(name, c.members) for name, c in zip(names, result.clusters))]
    return "\n".join(lines + ([line("no single behavior", mixed)] if mixed else []) + beside + [""])
