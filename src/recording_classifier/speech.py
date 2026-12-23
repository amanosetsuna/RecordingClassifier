"""Local acoustic classification of vocal recordings: singing vs speech vs conversation."""

from __future__ import annotations

from typing import Any

import librosa
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


def classify_vocal_content(
    y: np.ndarray,
    sr: int = 22050,
    units_per_min: float | None = None,
    normalized_lyrics: str = "",
) -> dict[str, Any]:
    """Classify a vocal audio array into singing, speech, conversation, or uncertain.

    Stage 1 detects sustained musical held notes (>= 0.42s, tight pitch stability),
    flatness/ZCR-gated active voice frames, smooth chroma_cens top1-top2 margin,
    and optional lyric 3-gram repetition / speaking rate cues.
    Stage 2 clusters active 1.2s segments using MFCC timbre + pitch register to
    distinguish single-speaker narration from multi-speaker conversation.
    Ambiguous clips return ``"uncertain"`` so the user can decide manually.
    """
    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return {
            "speech_type": "uncertain",
            "melodic_score": 0.0,
            "speaker_score": 0.0,
            "confidence": "low",
        }

    total_sec = float(arr.size) / float(sr)
    if total_sec < 3.0:
        return {
            "speech_type": "uncertain",
            "melodic_score": 0.0,
            "speaker_score": 0.0,
            "confidence": "low",
        }

    peak = float(np.max(np.abs(arr)))
    if peak < 1e-5:
        return {
            "speech_type": "uncertain",
            "melodic_score": 0.0,
            "speaker_score": 0.0,
            "confidence": "low",
        }

    arr = arr * (0.95 / peak)

    # Analyze up to a 45s centered slice for speed on long recordings.
    max_samples = int(round(45.0 * sr))
    if arr.size > max_samples:
        start = (arr.size - max_samples) // 2
        seg = arr[start : start + max_samples]
    else:
        seg = arr

    hop_length = 512
    frame_length = 2048

    # Stage 1: melodic vs non-melodic
    rms = librosa.feature.rms(y=seg, frame_length=frame_length, hop_length=hop_length)[0]
    rms_peak = float(np.max(rms)) if rms.size else 0.0
    f0 = librosa.yin(
        seg,
        fmin=75.0,
        fmax=900.0,
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    flatness = librosa.feature.spectral_flatness(
        y=seg, n_fft=frame_length, hop_length=hop_length
    )[0]
    zcr = librosa.feature.zero_crossing_rate(
        y=seg, frame_length=frame_length, hop_length=hop_length
    )[0]
    n_frames = min(len(rms), len(f0), len(flatness), len(zcr))
    rms = rms[:n_frames]
    f0 = f0[:n_frames]
    flatness = flatness[:n_frames]
    zcr = zcr[:n_frames]

    active_mask = (
        (rms > max(0.10 * rms_peak, 1e-4))
        & (flatness < 0.14)
        & (zcr < 0.14)
        & np.isfinite(f0)
        & (f0 >= 80.0)
        & (f0 <= 850.0)
    )
    active_count = int(np.sum(active_mask))
    if active_count < 8:
        return {
            "speech_type": "uncertain",
            "melodic_score": 0.0,
            "speaker_score": 0.0,
            "confidence": "low",
        }

    midi = np.zeros(n_frames, dtype=np.float64)
    midi[active_mask] = 69.0 + 12.0 * np.log2(f0[active_mask] / 440.0)
    active_midis = midi[active_mask]

    # Strict musical held-note ratio: contiguous runs >= 18 frames (~0.42s)
    # with tight frame-to-frame stability (<= 0.25 st) and low run std (<= 0.35 st).
    sustained_flags = np.zeros(n_frames, dtype=bool)
    i = 0
    while i < n_frames:
        if not active_mask[i]:
            i += 1
            continue
        j = i + 1
        while j < n_frames and active_mask[j] and abs(midi[j] - midi[j - 1]) <= 0.25:
            j += 1
        if (j - i) >= 18 and float(np.std(midi[i:j])) <= 0.35:
            sustained_flags[i:j] = True
        i = j

    long_held_ratio = float(np.sum(sustained_flags)) / float(max(active_count, 1))
    pitch_span = float(np.percentile(active_midis, 90) - np.percentile(active_midis, 10))
    span_score = float(np.clip((pitch_span - 5.0) / 8.0, 0.0, 1.0))

    try:
        chroma = librosa.feature.chroma_cens(y=seg, sr=sr, hop_length=hop_length)
    except Exception:
        chroma = librosa.feature.chroma_stft(
            y=seg, sr=sr, n_fft=frame_length, hop_length=hop_length
        )
    nc = min(chroma.shape[1], n_frames)
    c_active = chroma[:, :nc][:, active_mask[:nc]]
    if c_active.shape[1] > 0:
        p = np.clip(c_active, 0.0, None)
        p = p / (np.sum(p, axis=0, keepdims=True) + 1e-8)
        s = np.sort(p, axis=0)
        chroma_margin = float(np.mean(s[-1] - s[-2]))
        chroma_score = float(np.clip((chroma_margin - 0.048) / 0.045, 0.0, 1.0))
    else:
        chroma_margin = 0.0
        chroma_score = 0.0

    rep3: float | None = None
    toks = (normalized_lyrics or "").split()
    if len(toks) >= 20:
        tgs = [tuple(toks[k : k + 3]) for k in range(len(toks) - 2)]
        rep3 = 1.0 - float(len(set(tgs))) / float(len(tgs))

    melodic_score = 0.60 * long_held_ratio + 0.15 * span_score + 0.25 * chroma_score
    if units_per_min is not None and units_per_min >= 145.0:
        if rep3 is None or rep3 < 0.12:
            melodic_score -= 0.18 * float(np.clip((units_per_min - 135.0) / 55.0, 0.4, 1.0))
        elif long_held_ratio < 0.22:
            melodic_score -= 0.06
    if rep3 is not None and rep3 >= 0.18:
        melodic_score += 0.12
    melodic_score = float(np.clip(melodic_score, 0.0, 1.0))

    # Without genuinely held musical notes or sharp chroma dominance, it is speech.
    if long_held_ratio < 0.08 and chroma_score < 0.25:
        melodic_score = min(melodic_score, 0.15)

    if melodic_score >= 0.28:
        return {
            "speech_type": "singing",
            "melodic_score": round(melodic_score, 3),
            "speaker_score": 0.0,
            "long_held_ratio": round(long_held_ratio, 3),
            "pitch_span": round(pitch_span, 2),
            "chroma_margin": round(chroma_margin, 3),
            "rep3": round(rep3, 3) if rep3 is not None else None,
            "confidence": "high",
        }
    if melodic_score > 0.16:
        return {
            "speech_type": "uncertain",
            "melodic_score": round(melodic_score, 3),
            "speaker_score": 0.0,
            "long_held_ratio": round(long_held_ratio, 3),
            "pitch_span": round(pitch_span, 2),
            "chroma_margin": round(chroma_margin, 3),
            "rep3": round(rep3, 3) if rep3 is not None else None,
            "confidence": "low",
        }

    # Stage 2: single-speaker vs multi-speaker clustering on 1.2s active chunks.
    win_samples = max(1, int(round(1.2 * sr)))
    chunks: list[np.ndarray] = []
    chunk_rms: list[float] = []
    chunk_midis: list[float] = []

    for start in range(0, seg.size - win_samples + 1, win_samples):
        w = seg[start : start + win_samples]
        r_val = float(np.sqrt(np.mean(w * w) + 1e-12))
        chunks.append(w)
        chunk_rms.append(r_val)
        f_lo = int(start // hop_length)
        f_hi = min(n_frames, int((start + win_samples) // hop_length))
        if f_hi > f_lo:
            sub_mask = active_mask[f_lo:f_hi]
            if np.any(sub_mask):
                chunk_midis.append(float(np.median(midi[f_lo:f_hi][sub_mask])))
            else:
                chunk_midis.append(float("nan"))
        else:
            chunk_midis.append(float("nan"))

    if not chunks:
        return {
            "speech_type": "uncertain",
            "melodic_score": round(melodic_score, 3),
            "speaker_score": 0.0,
            "confidence": "low",
        }

    rms_arr = np.asarray(chunk_rms, dtype=np.float64)
    nonzero_rms = rms_arr[rms_arr > 1e-4]
    med_rms = float(np.median(nonzero_rms)) if nonzero_rms.size else 0.0
    keep_idx = [idx for idx, rv in enumerate(chunk_rms) if rv >= 0.15 * med_rms and rv > 1e-4]

    if len(keep_idx) < 6:
        return {
            "speech_type": "uncertain" if total_sec < 8.0 else "speech",
            "melodic_score": round(melodic_score, 3),
            "speaker_score": 0.0,
            "confidence": "low",
        }

    valid_midis = [chunk_midis[idx] for idx in keep_idx if np.isfinite(chunk_midis[idx])]
    global_midi = float(np.median(valid_midis)) if valid_midis else 52.0

    feats: list[np.ndarray] = []
    mfcc_means: list[np.ndarray] = []
    kept_midis: list[float] = []
    for idx in keep_idx:
        w = chunks[idx]
        mfcc = librosa.feature.mfcc(y=w, sr=sr, n_mfcc=13, n_fft=1024, hop_length=256)[1:]
        m_mean = np.mean(mfcc, axis=1)
        m_std = 0.5 * np.std(mfcc, axis=1)
        w_midi = chunk_midis[idx] if np.isfinite(chunk_midis[idx]) else global_midi
        feats.append(np.concatenate([m_mean, m_std, np.array([w_midi / 12.0], dtype=np.float64)]))
        mfcc_means.append(m_mean)
        kept_midis.append(w_midi)

    X = np.vstack(feats).astype(np.float64)
    col_mean = np.mean(X, axis=0)
    col_std = np.std(X, axis=0)
    col_std = np.where(col_std < 1e-6, 1.0, col_std)
    X_std = (X - col_mean) / col_std

    km = KMeans(n_clusters=2, n_init=5, random_state=42)
    labels = km.fit_predict(X_std)
    c0 = int(np.sum(labels == 0))
    c1 = int(np.sum(labels == 1))
    min_ratio = float(min(c0, c1)) / float(len(labels))

    if c0 >= 2 and c1 >= 2:
        sil = float(silhouette_score(X_std, labels))
    else:
        sil = 0.0

    kept_midis_arr = np.asarray(kept_midis, dtype=np.float64)
    if c0 > 0 and c1 > 0:
        med_m0 = float(np.median(kept_midis_arr[labels == 0]))
        med_m1 = float(np.median(kept_midis_arr[labels == 1]))
        pitch_gap = abs(med_m0 - med_m1)
        mm_arr = np.vstack(mfcc_means)
        v0 = np.mean(mm_arr[labels == 0], axis=0)
        v1 = np.mean(mm_arr[labels == 1], axis=0)
        denom = float(np.linalg.norm(v0) * np.linalg.norm(v1)) + 1e-8
        mfcc_dist = float(1.0 - np.dot(v0, v1) / denom)
    else:
        pitch_gap = 0.0
        mfcc_dist = 0.0

    if min_ratio >= 0.20 and sil >= 0.26 and (mfcc_dist >= 0.14 or pitch_gap >= 3.0):
        return {
            "speech_type": "conversation",
            "melodic_score": round(melodic_score, 3),
            "speaker_score": round(sil, 3),
            "confidence": "high",
        }
    if sil < 0.20 and pitch_gap < 2.5:
        return {
            "speech_type": "speech",
            "melodic_score": round(melodic_score, 3),
            "speaker_score": round(sil, 3),
            "confidence": "high",
        }
    if mfcc_dist < 0.10:
        return {
            "speech_type": "speech",
            "melodic_score": round(melodic_score, 3),
            "speaker_score": round(sil, 3),
            "confidence": "medium",
        }
    return {
        "speech_type": "uncertain",
        "melodic_score": round(melodic_score, 3),
        "speaker_score": round(sil, 3),
        "confidence": "low",
    }
