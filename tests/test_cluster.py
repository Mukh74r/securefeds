"""Tests for the clustering helpers."""

from __future__ import annotations

import numpy as np

from backend.app.analysis.cluster import cluster_embeddings, coherence_of, cosine_distance_matrix


def test_cosine_distance_matrix_diagonal_zero() -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float32)
    dist = cosine_distance_matrix(vectors)
    assert dist.shape == (3, 3)
    assert np.allclose(np.diag(dist), 0.0)


def test_cosine_distance_matrix_symmetric() -> None:
    vectors = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]], dtype=np.float32)
    dist = cosine_distance_matrix(vectors)
    assert np.allclose(dist, dist.T)


def test_cluster_embeddings_groups_close_vectors() -> None:
    # Two tight groups plus one outlier.
    a = np.array([1.0, 0.0])
    b = np.array([0.99, 0.01])
    c = np.array([0.0, 1.0])
    d = np.array([0.01, 0.99])
    e = np.array([0.5, 0.5])
    vectors = np.array([a, b, c, d, e], dtype=np.float32)
    ids = [f"o{i}" for i in range(5)]
    groups = cluster_embeddings(ids, vectors, distance_threshold=0.05, min_size=2)
    # The two tight pairs should be clusters; the middle point is not close enough.
    sizes = sorted(len(g) for g in groups)
    assert sizes == [2, 2]


def test_cluster_embeddings_min_size_filters_small_groups() -> None:
    vectors = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    ids = ["a", "b"]
    groups = cluster_embeddings(ids, vectors, distance_threshold=0.01, min_size=3)
    assert groups == []


def test_cluster_embeddings_empty_when_too_few() -> None:
    vectors = np.array([[1.0, 0.0]], dtype=np.float32)
    assert cluster_embeddings(["a"], vectors, 0.1, 2) == []


def test_coherence_of_identical_is_one() -> None:
    group = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
    assert coherence_of(group) == 1.0


def test_coherence_of_single_is_one() -> None:
    group = np.array([[1.0, 0.0]], dtype=np.float32)
    assert coherence_of(group) == 1.0
