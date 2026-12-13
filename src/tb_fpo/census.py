"""The census of ties (Section 7.1): which behaviors chance alone ends in."""

import typing

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage

from tb_fpo import features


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
    if len(consistent):
        points = z[consistent] / np.sqrt(z.shape[1])  # plain distance is now D
        # Average linkage. Single linkage would follow a chain of small steps and
        # join behaviors that are far apart.
        labels = (fcluster(linkage(points, "average"), delta, "distance") if len(points) > 1 else np.ones(1))
        for label in np.unique(labels):
            members = consistent[labels == label]
            clusters.append(Cluster(members.tolist(), len(members) / len(z),
                                    float(returns[members].mean()), z[members].mean(axis=0)))
        clusters.sort(key=lambda c: -c.share)
    tied = False
    if clusters:
        top = max(c.mean_return for c in clusters)
        level = [c for c in clusters if c.mean_return >= top - tolerance * abs(top)]
        tied = any(float(features.distance(a.z, b.z)) >= delta for a in level for b in level)
    return Census(clusters, 1 - len(consistent) / len(z), tied)
