"""Tests for Louvain community clustering with average-linkage post-merging."""

from __future__ import annotations

from recording_classifier.cluster import cluster_from_edges


def test_cluster_merges_over_split_single_clique() -> None:
    """A single dense song with slight sub-group weight variation stays in 1 cluster."""
    edges: list[tuple[int, int, float]] = []
    n = 20
    for i in range(n):
        for j in range(i + 1, n):
            if i < 15 and j < 15:
                w = 0.55
            elif i >= 15 and j >= 15:
                w = 0.65
            else:
                w = 0.42
            edges.append((i, j, w))

    clusters, unclustered = cluster_from_edges(
        n, edges, min_cluster_size=2, merge_threshold=0.28
    )
    assert len(clusters) == 1
    assert len(clusters[0]) == 20
    assert unclustered == []


def test_cluster_resists_single_noisy_bridge_between_distinct_songs() -> None:
    """Two distinct cliques linked by a single bridge edge remain 2 separate clusters."""
    edges: list[tuple[int, int, float]] = []
    for i in range(12):
        for j in range(i + 1, 12):
            edges.append((i, j, 0.55))
    for i in range(12, 24):
        for j in range(i + 1, 24):
            edges.append((i, j, 0.55))
    # Single noisy cross-song bridge edge
    edges.append((0, 12, 0.40))

    clusters, unclustered = cluster_from_edges(
        24, edges, min_cluster_size=2, merge_threshold=0.28
    )
    assert len(clusters) == 2
    assert {frozenset(c) for c in clusters} == {
        frozenset(range(12)),
        frozenset(range(12, 24)),
    }
    assert unclustered == []


def test_cluster_merges_sparse_single_song_using_pair_scorer() -> None:
    """A large single-song cluster with sparse top-K edges merges via pair_scorer."""
    n = 30
    edges: list[tuple[int, int, float]] = []
    # Two densely connected halves with only a couple of cross edges
    for i in range(15):
        for j in range(i + 1, 15):
            edges.append((i, j, 0.50))
    for i in range(15, 30):
        for j in range(i + 1, 30):
            edges.append((i, j, 0.50))
    edges.append((0, 15, 0.48))
    edges.append((1, 16, 0.47))

    # Without pair_scorer, sparse cross-edges fail average-linkage density check
    c_no_scorer, _ = cluster_from_edges(
        n, edges, min_cluster_size=2, merge_threshold=0.255, edge_threshold=0.30
    )
    assert len(c_no_scorer) == 2

    # With pair_scorer confirming true cross similarity, all 30 merge into 1 cluster
    c_with_scorer, unclustered = cluster_from_edges(
        n,
        edges,
        min_cluster_size=2,
        merge_threshold=0.255,
        edge_threshold=0.30,
        pair_scorer=lambda u, v: 0.49,
    )
    assert len(c_with_scorer) == 1
    assert len(c_with_scorer[0]) == 30
    assert unclustered == []


def test_cluster_keeps_sparse_distinct_songs_separate_with_pair_scorer() -> None:
    """Two distinct songs with a noisy bridge stay separate when pair_scorer is low."""
    edges: list[tuple[int, int, float]] = []
    for i in range(15):
        for j in range(i + 1, 15):
            edges.append((i, j, 0.52))
    for i in range(15, 30):
        for j in range(i + 1, 30):
            edges.append((i, j, 0.52))
    edges.append((0, 15, 0.40))

    clusters, unclustered = cluster_from_edges(
        30,
        edges,
        min_cluster_size=2,
        merge_threshold=0.255,
        edge_threshold=0.30,
        pair_scorer=lambda u, v: 0.02 if (u < 15) != (v < 15) else 0.52,
    )
    assert len(clusters) == 2
    assert {frozenset(c) for c in clusters} == {
        frozenset(range(15)),
        frozenset(range(15, 30)),
    }
    assert unclustered == []
