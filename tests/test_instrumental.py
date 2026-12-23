"""Tests for instrumental chroma feature extraction, two-stage alignment, and clustering."""

from __future__ import annotations

import numpy as np

from recording_classifier.cluster import cluster_from_edges
from recording_classifier.config import InstrumentalConfig
from recording_classifier.instrumental import (
    build_instrumental_similarity_edges,
    extract_instrumental_features,
)

SR = 22050


def _midi_to_hz(midi: int) -> float:
    return 440.0 * (2.0 ** ((midi - 69) / 12.0))


def _synth_melody(
    notes: list[tuple[int, float]],
    sr: int = SR,
    semitone_shift: int = 0,
) -> np.ndarray:
    """Synthesize a harmonic melody from (midi_note, duration_sec) pairs.

    A negative midi_note denotes silence/rest.
    """
    chunks: list[np.ndarray] = []
    for midi, dur in notes:
        n = int(round(dur * sr))
        if n <= 0:
            continue
        if midi < 0:
            chunks.append(np.zeros(n, dtype=np.float32))
            continue
        freq = _midi_to_hz(midi + semitone_shift)
        t = np.arange(n, dtype=np.float32) / float(sr)
        sig = (
            1.0 * np.sin(2.0 * np.pi * freq * t)
            + 0.45 * np.sin(2.0 * np.pi * 2.0 * freq * t)
            + 0.25 * np.sin(2.0 * np.pi * 3.0 * freq * t)
        ).astype(np.float32)
        fade = min(int(0.015 * sr), n // 4)
        if fade > 0:
            env = np.ones(n, dtype=np.float32)
            env[:fade] = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            env[-fade:] = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            sig *= env
        chunks.append(sig)
    y = np.concatenate(chunks, axis=0)
    peak = float(np.max(np.abs(y)))
    if peak > 1e-8:
        y = y * (0.8 / peak)
    return y.astype(np.float32)


def test_instrumental_clusters_tempo_warped_restarted_and_transposed_variants() -> None:
    # Three distinct melodic sequences (MIDI note numbers, duration in sec)
    song_a = [
        (60, 0.45), (62, 0.45), (64, 0.45), (67, 0.45),
        (69, 0.50), (67, 0.45), (64, 0.45), (62, 0.45),
        (60, 0.45), (64, 0.45), (67, 0.45), (72, 0.60),
        (71, 0.45), (69, 0.45), (67, 0.55), (64, 0.45),
        (62, 0.45), (60, 0.70),
    ]
    song_b = [
        (55, 0.45), (58, 0.45), (61, 0.45), (63, 0.45),
        (66, 0.50), (63, 0.45), (61, 0.45), (58, 0.45),
        (56, 0.45), (59, 0.45), (63, 0.45), (68, 0.55),
        (66, 0.45), (61, 0.45), (59, 0.50), (56, 0.45),
        (54, 0.45), (55, 0.70),
    ]
    song_c = [
        (57, 0.45), (60, 0.45), (65, 0.45), (62, 0.45),
        (68, 0.50), (65, 0.45), (60, 0.45), (57, 0.45),
        (59, 0.45), (63, 0.45), (66, 0.45), (70, 0.55),
        (66, 0.45), (63, 0.45), (59, 0.45), (57, 0.70),
    ]

    # Variant 1: normal speed Song A
    a_normal = _synth_melody(song_a)
    # Variant 2: beginner variable tempo (2.2x slower first half, 1.3x slower second half + pauses)
    mid = len(song_a) // 2
    song_a_slow = []
    for i, (m, d) in enumerate(song_a):
        scale = 2.2 if i < mid else 1.3
        song_a_slow.append((m, d * scale))
        if i in (4, 9, 13):
            song_a_slow.append((-1, 0.5))
    a_variable_tempo = _synth_melody(song_a_slow)
    # Variant 3: restarted take (first 4 notes, pause, then full melody)
    song_a_restarted = song_a[:4] + [(-1, 1.0)] + song_a
    a_restarted = _synth_melody(song_a_restarted)
    # Variant 4: transposed +3 semitones
    a_transposed = _synth_melody(song_a, semitone_shift=3)

    tracks = [
        a_normal,
        a_variable_tempo,
        a_restarted,
        a_transposed,
        _synth_melody(song_b),
        _synth_melody(song_c),
    ]

    cfg = InstrumentalConfig(top_k_candidates=5, transposition_invariant=True, cluster_threshold=0.30)
    events_list = []
    coarse_list = []
    for y in tracks:
        ev, coarse = extract_instrumental_features(y, SR, cfg)
        assert ev.shape[0] > 0
        assert coarse.shape == (300,)
        events_list.append(ev)
        coarse_list.append(coarse)

    coarse_vecs = np.vstack(coarse_list).astype(np.float32)
    edges = build_instrumental_similarity_edges(events_list, coarse_vecs, cfg=cfg)
    clusters, unclustered = cluster_from_edges(len(tracks), edges, min_cluster_size=2)

    assert len(clusters) == 1
    assert set(clusters[0]) == {0, 1, 2, 3}
    assert set(unclustered) == {4, 5}
