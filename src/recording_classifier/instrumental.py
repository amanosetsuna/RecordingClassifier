"""Instrumental melody feature extraction and two-stage tempo-invariant alignment."""

from __future__ import annotations

import librosa
import numpy as np

from recording_classifier.config import InstrumentalConfig

try:
    from numba import njit

    _HAS_NUMBA = True
except Exception:  # pragma: no cover - fallback when numba is unavailable
    _HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        def decorator(func):
            return func

        return decorator


def _l2_normalize_rows(matrix: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.where(norms > eps, norms, 1.0)
    out = matrix / safe_norms
    out[norms.squeeze(-1) <= eps] = 0.0
    return out


def _l2_normalize_vec(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm <= eps:
        return np.zeros_like(vec, dtype=np.float32)
    return (vec / norm).astype(np.float32, copy=False)


def compress_chroma_events(
    frames: np.ndarray,
    merge_cos_thresh: float = 0.92,
    max_merge_frames: int = 15,
) -> np.ndarray:
    """Merge consecutive similar chroma frames into compressed note-like events."""
    if frames.size == 0:
        return np.zeros((0, 12), dtype=np.float32)

    frames = _l2_normalize_rows(np.asarray(frames, dtype=np.float32))
    events: list[np.ndarray] = []

    seg_sum = frames[0].copy()
    seg_count = 1
    seg_mean = _l2_normalize_vec(seg_sum)

    for i in range(1, frames.shape[0]):
        vec = frames[i]
        sim = float(np.dot(seg_mean, vec))
        if sim >= merge_cos_thresh and seg_count < max_merge_frames:
            seg_sum += vec
            seg_count += 1
            seg_mean = _l2_normalize_vec(seg_sum)
        else:
            if float(np.linalg.norm(seg_mean)) > 1e-8:
                events.append(seg_mean)
            seg_sum = vec.copy()
            seg_count = 1
            seg_mean = _l2_normalize_vec(seg_sum)

    if float(np.linalg.norm(seg_mean)) > 1e-8:
        events.append(seg_mean)

    if not events:
        return np.zeros((0, 12), dtype=np.float32)
    return np.vstack(events).astype(np.float32, copy=False)


def build_coarse_descriptor(events: np.ndarray) -> np.ndarray:
    """Build a 300-dim coarse pitch/transition descriptor from chroma events.

    Layout: [0.25 * pcp (12), 0.50 * t1 (144), 0.25 * t2 (144)], L2-normalized.
    """
    if events.shape[0] == 0:
        return np.zeros(300, dtype=np.float32)

    events = np.asarray(events, dtype=np.float32)
    pcp = _l2_normalize_vec(np.mean(events, axis=0))

    if events.shape[0] >= 2:
        t1_mat = events[:-1].T @ events[1:]
        np.fill_diagonal(t1_mat, 0.0)
        t1 = _l2_normalize_vec(t1_mat.reshape(-1))
    else:
        t1 = np.zeros(144, dtype=np.float32)

    if events.shape[0] >= 3:
        t2_mat = events[:-2].T @ events[2:]
        np.fill_diagonal(t2_mat, 0.0)
        t2 = _l2_normalize_vec(t2_mat.reshape(-1))
    else:
        t2 = np.zeros(144, dtype=np.float32)

    desc = np.concatenate([0.25 * pcp, 0.50 * t1, 0.25 * t2], axis=0)
    return _l2_normalize_vec(desc)


def extract_instrumental_features(
    y: np.ndarray,
    sr: int,
    cfg: InstrumentalConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract compressed CENS chroma events and coarse descriptor vector."""
    if cfg is None:
        cfg = InstrumentalConfig()

    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size == 0:
        return np.zeros((0, 12), dtype=np.float32), np.zeros(300, dtype=np.float32)

    chroma = librosa.feature.chroma_cens(
        y=y,
        sr=sr,
        hop_length=cfg.hop_length,
        win_len_smooth=cfg.cens_win_len_smooth,
    )  # shape (12, T)
    frames = chroma.T.astype(np.float32, copy=False)  # shape (T, 12)

    factor = max(1, int(cfg.downsample_factor))
    n_frames = frames.shape[0]
    if factor > 1 and n_frames >= factor:
        usable = (n_frames // factor) * factor
        pooled = frames[:usable].reshape(-1, factor, 12).mean(axis=1)
        if usable < n_frames:
            tail = frames[usable:].mean(axis=0, keepdims=True)
            frames = np.vstack([pooled, tail])
        else:
            frames = pooled

    frames = _l2_normalize_rows(frames)
    events = compress_chroma_events(
        frames,
        merge_cos_thresh=cfg.event_merge_cos_thresh,
        max_merge_frames=cfg.event_max_merge_frames,
    )
    coarse_vec = build_coarse_descriptor(events)
    return events.astype(np.float32, copy=False), coarse_vec.astype(np.float32, copy=False)


def shift_coarse_descriptor(vec: np.ndarray, shift: int) -> np.ndarray:
    """Cyclically shift a 300-dim coarse descriptor by `shift` semitones."""
    shift = shift % 12
    if shift == 0:
        return np.asarray(vec, dtype=np.float32)

    pcp = np.roll(vec[:12], shift)
    t1 = np.roll(vec[12:156].reshape(12, 12), shift=(shift, shift), axis=(0, 1)).reshape(-1)
    t2 = np.roll(vec[156:300].reshape(12, 12), shift=(shift, shift), axis=(0, 1)).reshape(-1)
    return np.concatenate([pcp, t1, t2], axis=0).astype(np.float32, copy=False)


def retrieve_coarse_candidates(
    coarse_vecs: np.ndarray,
    top_k: int = 60,
    transposition_invariant: bool = True,
) -> list[list[tuple[int, int, float]]]:
    """Retrieve top-K candidate neighbors per track using vectorized coarse matching.

    Returns:
        List of length N, where entry i is a list of (j, best_shift, coarse_sim).
    """
    n = coarse_vecs.shape[0]
    if n <= 1:
        return [[] for _ in range(n)]

    shifts = range(12) if transposition_invariant else (0,)
    best_sim = np.full((n, n), -np.inf, dtype=np.float32)
    best_shift = np.zeros((n, n), dtype=np.int8)

    base = coarse_vecs.astype(np.float32, copy=False)
    for s in shifts:
        if s == 0:
            shifted = base
        else:
            shifted = np.vstack([shift_coarse_descriptor(v, s) for v in base])
        sim_mat = base @ shifted.T
        mask = sim_mat > best_sim
        best_sim[mask] = sim_mat[mask]
        best_shift[mask] = s

    np.fill_diagonal(best_sim, -np.inf)
    k = min(max(1, top_k), n - 1)

    candidates: list[list[tuple[int, int, float]]] = []
    for i in range(n):
        row = best_sim[i]
        idx = np.argpartition(row, -k)[-k:]
        idx = idx[np.argsort(row[idx])[::-1]]
        candidates.append(
            [(int(j), int(best_shift[i, j]), float(row[j])) for j in idx]
        )
    return candidates


@njit(cache=True)
def _smith_waterman_dp(
    sim_matrix: np.ndarray, match_thresh: float, gap_penalty: float
) -> float:
    rows, cols = sim_matrix.shape
    prev = np.zeros(cols + 1, dtype=np.float32)
    curr = np.zeros(cols + 1, dtype=np.float32)
    best = 0.0

    for i in range(1, rows + 1):
        curr[0] = 0.0
        for j in range(1, cols + 1):
            diag = prev[j - 1] + (sim_matrix[i - 1, j - 1] - match_thresh)
            up = prev[j] - gap_penalty
            left = curr[j - 1] - gap_penalty
            val = diag
            if up > val:
                val = up
            if left > val:
                val = left
            if val < 0.0:
                val = 0.0
            curr[j] = val
            if val > best:
                best = val
        prev, curr = curr, prev

    return float(best)


def smith_waterman_score(
    sim_matrix: np.ndarray, match_thresh: float, gap_penalty: float
) -> float:
    """Compute local alignment (Smith-Waterman) peak score on a frame similarity matrix."""
    if sim_matrix.size == 0:
        return 0.0
    mat = np.ascontiguousarray(sim_matrix, dtype=np.float32)
    return float(_smith_waterman_dp(mat, float(match_thresh), float(gap_penalty)))


def compute_pair_alignment_similarity(
    events_a: np.ndarray,
    events_b: np.ndarray,
    shift: int,
    cfg: InstrumentalConfig | None = None,
) -> float:
    """Compute normalized Smith-Waterman similarity between two chroma event sequences."""
    if cfg is None:
        cfg = InstrumentalConfig()

    len_a = events_a.shape[0]
    len_b = events_b.shape[0]
    if len_a == 0 or len_b == 0:
        return 0.0

    shifted_b = np.roll(events_b, shift=shift % 12, axis=1)
    sim_matrix = events_a @ shifted_b.T
    max_score = smith_waterman_score(
        sim_matrix,
        match_thresh=cfg.sw_match_thresh,
        gap_penalty=cfg.sw_gap_penalty,
    )
    max_per_step = max(1e-6, 1.0 - cfg.sw_match_thresh)
    denom = max_per_step * (min(len_a, len_b) + cfg.sw_length_prior)
    return float(min(1.0, max(0.0, max_score / denom)))


def compute_best_pair_similarity(
    events_a: np.ndarray,
    coarse_a: np.ndarray,
    events_b: np.ndarray,
    coarse_b: np.ndarray,
    cfg: InstrumentalConfig | None = None,
) -> float:
    """Estimate best transposition-aware alignment similarity between two tracks."""
    if cfg is None:
        cfg = InstrumentalConfig()
    if events_a.shape[0] == 0 or events_b.shape[0] == 0:
        return 0.0
    if not cfg.transposition_invariant:
        return compute_pair_alignment_similarity(events_a, events_b, 0, cfg)

    shift_scores = [
        (float(np.dot(coarse_a, shift_coarse_descriptor(coarse_b, s))), s)
        for s in range(12)
    ]
    shift_scores.sort(key=lambda item: item[0], reverse=True)
    top_shifts = [shift_scores[0][1]]
    if len(shift_scores) > 1 and shift_scores[1][1] not in top_shifts:
        top_shifts.append(shift_scores[1][1])

    return max(
        compute_pair_alignment_similarity(events_a, events_b, s, cfg)
        for s in top_shifts
    )


def build_instrumental_similarity_edges(
    events_list: list[np.ndarray],
    coarse_vecs: np.ndarray,
    cfg: InstrumentalConfig | None = None,
    threshold: float | None = None,
) -> list[tuple[int, int, float]]:
    """Run two-stage (coarse retrieval + Smith-Waterman) similarity edge construction."""
    if cfg is None:
        cfg = InstrumentalConfig()
    thresh = cfg.cluster_threshold if threshold is None else float(threshold)

    n = len(events_list)
    if n <= 1 or coarse_vecs.shape[0] != n:
        return []

    raw_candidates = retrieve_coarse_candidates(
        coarse_vecs,
        top_k=cfg.top_k_candidates,
        transposition_invariant=cfg.transposition_invariant,
    )

    # Deduplicate undirected pairs (i < j) and track up to 2 best shift hypotheses.
    # For pair (i, j), shift is defined as the shift applied to events_j to match events_i.
    pair_shifts: dict[tuple[int, int], list[int]] = {}
    for i, nbrs in enumerate(raw_candidates):
        for j, shift, _sim in nbrs:
            if i == j:
                continue
            if i < j:
                key = (i, j)
                eff_shift = shift % 12
            else:
                key = (j, i)
                eff_shift = (-shift) % 12
            shifts_list = pair_shifts.setdefault(key, [])
            if eff_shift not in shifts_list and len(shifts_list) < 2:
                shifts_list.append(eff_shift)

    edges: list[tuple[int, int, float]] = []
    for (i, j), shifts_list in pair_shifts.items():
        events_i = events_list[i]
        events_j = events_list[j]
        best = 0.0
        for s in shifts_list:
            score = compute_pair_alignment_similarity(events_i, events_j, s, cfg)
            if score > best:
                best = score
        if best >= thresh:
            edges.append((i, j, best))

    edges.sort(key=lambda e: e[2], reverse=True)
    return edges
