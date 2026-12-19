"""Group unknown observations that look or sound alike.

Uses only numpy and scipy (average-linkage hierarchical clustering on cosine
distance). Each source type (audio, image) is clustered in its own embedding
space. Groups smaller than min_size stay unclustered: one stray clip is not a
new species.
"""
from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform


def cosine_distance_matrix(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    unit = vectors / norms
    dist = 1.0 - unit @ unit.T
    np.fill_diagonal(dist, 0.0)
    return np.clip(dist, 0.0, 2.0)


def coherence_of(group: np.ndarray) -> float:
    """Mean pairwise cosine similarity inside a group (1 = identical)."""
    if len(group) < 2:
        return 1.0
    dist = cosine_distance_matrix(group)
    upper = dist[np.triu_indices(len(group), k=1)]
    return round(float(1.0 - upper.mean()), 4)


def cluster_embeddings(
    ids: list[str],
    vectors: np.ndarray,
    distance_threshold: float,
    min_size: int,
) -> list[list[str]]:
    """Return clusters as lists of observation ids, ordered by size then id."""
    if len(ids) < min_size or len(ids) < 2:
        return []
    dist = cosine_distance_matrix(np.asarray(vectors, dtype=np.float32))
    if not np.any(dist > 0):
        return []
    tree = linkage(squareform(dist, checks=False), method="average")
    labels = fcluster(tree, t=distance_threshold, criterion="distance")
    groups: dict[int, list[str]] = {}
    for obs_id, label in zip(ids, labels.tolist()):
        groups.setdefault(int(label), []).append(obs_id)
    clusters = [(sorted(members)) for members in groups.values() if len(members) >= min_size]
    clusters.sort(key=lambda c: (-len(c), c[0]))
    return clusters
