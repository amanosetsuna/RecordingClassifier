"""Local desensitized melody synthesis from fundamental frequency (f0) and RMS envelope."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d

from recording_classifier.audio import load_audio
from recording_classifier.cache import FeatureCache


def _select_active_segment(
    y: np.ndarray,
    sr: int,
    duration_sec: float | None = None,
    start_sec: float | None = None,
) -> tuple[np.ndarray, float]:
    """Select either the full recording or a rhythm-preserving segment."""
    total_samples = len(y)
    if duration_sec is None or duration_sec <= 0:
        if start_sec is not None and start_sec > 0:
            s = min(total_samples, int(round(start_sec * sr)))
            return y[s:], float(s) / float(sr)
        return y, 0.0

    win_samples = int(round(duration_sec * sr))
    if total_samples <= win_samples or win_samples <= 0:
        return y, 0.0

    if start_sec is not None:
        s = max(0, min(total_samples - win_samples, int(round(start_sec * sr))))
        return y[s : s + win_samples], float(s) / float(sr)

    # Compute RMS energy in 0.5s hops and pick the strongest window within [10%, 85%].
    hop = max(1, sr // 2)
    win_hops = max(1, int(round(duration_sec / 0.5)))
    n_hops = max(1, (total_samples - hop) // hop)
    energies = np.empty(n_hops, dtype=np.float32)
    for i in range(n_hops):
        chunk = y[i * hop : i * hop + hop]
        energies[i] = float(np.sqrt(np.mean(chunk * chunk) + 1e-12))

    if n_hops <= win_hops:
        return y[:win_samples], 0.0

    csum = np.concatenate([np.zeros(1, dtype=np.float64), np.cumsum(energies, dtype=np.float64)])
    win_energy = csum[win_hops:] - csum[:-win_hops]
    max_start_idx = len(win_energy) - 1
    lo = int(round(0.10 * max_start_idx))
    hi = max(lo + 1, int(round(0.85 * max_start_idx)))
    best_idx = lo + int(np.argmax(win_energy[lo : hi + 1]))
    s = min(total_samples - win_samples, best_idx * hop)
    return y[s : s + win_samples], float(s) / float(sr)


def _fill_short_unvoiced_gaps(
    f0: np.ndarray, voiced: np.ndarray, max_gap: int = 2
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate brief unvoiced gaps (<= max_gap frames) between voiced runs."""
    out_f0 = f0.copy()
    out_voiced = voiced.copy()
    n = len(out_f0)
    i = 0
    while i < n:
        if not out_voiced[i]:
            j = i
            while j < n and not out_voiced[j]:
                j += 1
            gap_len = j - i
            if 0 < i and j < n and gap_len <= max_gap:
                left = out_f0[i - 1]
                right = out_f0[j]
                if np.isfinite(left) and np.isfinite(right) and left > 0 and right > 0:
                    out_f0[i:j] = np.linspace(left, right, gap_len + 2, dtype=np.float64)[1:-1]
                    out_voiced[i:j] = True
            i = j
        else:
            i += 1
    return out_f0, out_voiced


def _flatten_vibrato_midi(
    f0_clean: np.ndarray,
    voiced: np.ndarray,
    vibrato_win: int = 9,
    min_note_frames: int = 4,
) -> np.ndarray:
    """Collapse pitch vibrato to its center pitch, quantize to semitones, and de-jitter."""
    out_f0 = f0_clean.copy()
    n = len(out_f0)
    if n == 0:
        return out_f0

    i = 0
    while i < n:
        if not voiced[i] or out_f0[i] <= 0.0:
            i += 1
            continue
        j = i
        while j < n and voiced[j] and out_f0[j] > 0.0:
            j += 1
        run_f0 = out_f0[i:j]
        midi = 69.0 + 12.0 * np.log2(run_f0 / 440.0)
        win = min(len(midi), vibrato_win)
        if win % 2 == 0:
            win = max(1, win - 1)
        if win >= 3:
            midi = median_filter(midi, size=win)
        snapped = np.round(midi)

        # Absorb short (< min_note_frames) semitone boundary glitches into longer neighbors.
        for _ in range(3):
            plateaus: list[list[int]] = []
            p = 0
            while p < len(snapped):
                q = p + 1
                while q < len(snapped) and snapped[q] == snapped[p]:
                    q += 1
                plateaus.append([p, q])
                p = q
            if len(plateaus) <= 1:
                break
            changed = False
            for idx, (p, q) in enumerate(plateaus):
                if (q - p) < min_note_frames:
                    left_len = plateaus[idx - 1][1] - plateaus[idx - 1][0] if idx > 0 else -1
                    right_len = (
                        plateaus[idx + 1][1] - plateaus[idx + 1][0]
                        if idx + 1 < len(plateaus)
                        else -1
                    )
                    if left_len >= right_len and idx > 0:
                        snapped[p:q] = snapped[plateaus[idx - 1][0]]
                        changed = True
                    elif idx + 1 < len(plateaus):
                        snapped[p:q] = snapped[plateaus[idx + 1][0]]
                        changed = True
            if not changed:
                break

        out_f0[i:j] = 440.0 * (2.0 ** ((snapped - 69.0) / 12.0))
        i = j
    return out_f0


def _build_flat_note_envelope(
    f0_clean: np.ndarray,
    voiced: np.ndarray,
    rms: np.ndarray,
    ref_rms: float,
    normalize_dynamics: bool,
) -> np.ndarray:
    """Replace frame-level RMS vibrato/tremor with flat synthetic note plateaus."""
    n = len(voiced)
    amp = np.zeros(n, dtype=np.float64)
    if n == 0:
        return amp

    v_mask = voiced & (f0_clean > 0.0)
    midi = np.zeros(n, dtype=np.float64)
    midi[v_mask] = 69.0 + 12.0 * np.log2(f0_clean[v_mask] / 440.0)

    i = 0
    while i < n:
        if not v_mask[i]:
            i += 1
            continue
        j = i + 1
        while j < n and v_mask[j] and abs(midi[j] - midi[j - 1]) < 0.5:
            j += 1
        if normalize_dynamics:
            level = 0.85
        else:
            med_r = float(np.median(rms[i:j])) if j > i else 0.0
            level = float(np.clip(med_r / max(ref_rms, 1e-6), 0.15, 1.0))

        amp[i:j] = level
        # Clean synthetic onset articulation (zero intra-note tremor)
        if i > 0 and v_mask[i - 1]:
            amp[i - 1] *= 0.15
        if (j - i) >= 3:
            amp[i] = level * 0.55
            amp[i + 1] = level * 0.92
        elif (j - i) == 2:
            amp[i] = level * 0.65
        i = j
    return amp


def _apply_note_articulation(
    amp: np.ndarray, f0_clean: np.ndarray, voiced: np.ndarray
) -> np.ndarray:
    """Add crisp attack accents and brief pre-dips at note changes so output sounds tight."""
    out = amp.copy()
    n = len(out)
    if n < 3:
        return out

    midi = np.zeros(n, dtype=np.float64)
    v_mask = voiced & (f0_clean > 0.0)
    midi[v_mask] = 69.0 + 12.0 * np.log2(f0_clean[v_mask] / 440.0)

    onsets: list[int] = []
    for i in range(1, n):
        if v_mask[i] and not v_mask[i - 1]:
            onsets.append(i)
        elif v_mask[i] and v_mask[i - 1] and abs(midi[i] - midi[i - 1]) >= 0.7:
            onsets.append(i)

    decay = np.array([1.12, 1.08, 1.04, 1.01], dtype=np.float64)
    for idx in onsets:
        if idx > 0 and v_mask[idx - 1]:
            out[idx - 1] *= 0.15
        end = min(n, idx + len(decay))
        out[idx:end] *= decay[: end - idx]
    return np.clip(out, 0.0, 1.15)


def _fill_energy_sustained_gaps(
    f0: np.ndarray,
    voiced: np.ndarray,
    above_floor: np.ndarray,
    max_silent_gap: int = 4,
    max_sustained_gap: int = 14,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate brief unvoiced gaps and longer energy-sustained low-note dropouts."""
    out_f0 = f0.copy()
    out_voiced = voiced.copy()
    n = len(out_f0)
    i = 0
    while i < n:
        if not out_voiced[i]:
            j = i
            while j < n and not out_voiced[j]:
                j += 1
            gap_len = j - i
            if 0 < i and j < n:
                left = out_f0[i - 1]
                right = out_f0[j]
                if np.isfinite(left) and np.isfinite(right) and left > 0 and right > 0:
                    fill = False
                    if gap_len <= max_silent_gap:
                        fill = True
                    elif (
                        gap_len <= max_sustained_gap
                        and bool(np.all(above_floor[i:j]))
                    ):
                        semitone_diff = abs(12.0 * np.log2(right / left))
                        if semitone_diff <= 7.0:
                            fill = True
                    if fill:
                        out_f0[i:j] = np.linspace(left, right, gap_len + 2, dtype=np.float64)[1:-1]
                        out_voiced[i:j] = True
            i = j
        else:
            i += 1
    return out_f0, out_voiced


def _apply_pre_agc(
    seg: np.ndarray,
    sr: int,
    frame_length: int = 4096,
    hop_length: int = 512,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Lift quiet passages into pyin's detection range without boosting true silence."""
    rms = librosa.feature.rms(y=seg, frame_length=frame_length, hop_length=hop_length)[0]
    rms_peak = float(np.max(rms)) if rms.size else 0.0
    if rms_peak <= 1e-8 or seg.size == 0:
        return seg, rms, rms_peak, 1e-5

    active_rms = rms[rms > 1e-6]
    ref_rms = float(np.percentile(active_rms, 90)) if active_rms.size else rms_peak
    noise_floor = max(0.0008 * ref_rms, 5e-6)

    win_frames = max(3, int(round(0.45 * sr / hop_length)))
    local_env = uniform_filter1d(rms, size=win_frames)
    gain_frames = np.minimum(0.32 / np.maximum(local_env, noise_floor), 150.0)

    n_samples = len(seg)
    frame_times = np.linspace(0.0, 1.0, len(gain_frames))
    sample_times = np.linspace(0.0, 1.0, n_samples)
    gain_samples = np.interp(sample_times, frame_times, gain_frames)

    boosted = seg.astype(np.float64) * gain_samples
    limited = (np.tanh(boosted * 1.2) / np.tanh(1.2)) * 0.92
    return limited.astype(np.float32), rms, ref_rms, noise_floor


def synthesize_desensitized_melody(
    y: np.ndarray,
    sr: int = 22050,
    duration_sec: float | None = None,
    start_sec: float | None = None,
    snap_semitones: bool = True,
    normalize_dynamics: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Synthesize a crisp harmonic melody strictly from extracted f0(t) and RMS(t).

    No original waveform samples are preserved in the output, removing voiceprint,
    timbre, room acoustics, and background speech.
    """
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if y.size == 0:
        return np.zeros(0, dtype=np.float32), {
            "start_sec": 0.0,
            "duration_sec": 0.0,
            "voiced_ratio": 0.0,
        }

    peak = float(np.max(np.abs(y)))
    if peak > 1e-8:
        y = y * (0.95 / peak)
    y_trimmed, _ = librosa.effects.trim(y, top_db=60)
    if y_trimmed.size > 0:
        y = y_trimmed

    seg, chosen_start = _select_active_segment(
        y, sr, duration_sec=duration_sec, start_sec=start_sec
    )
    hop_length = 512
    frame_length = 4096

    if normalize_dynamics:
        seg_for_pitch, rms, ref_rms, noise_floor = _apply_pre_agc(
            seg, sr, frame_length=frame_length, hop_length=hop_length
        )
    else:
        seg_for_pitch = seg
        rms = librosa.feature.rms(y=seg, frame_length=frame_length, hop_length=hop_length)[0]
        ref_rms = float(np.max(rms)) if rms.size else 0.0
        noise_floor = max(0.01 * ref_rms, 1e-5)

    rms_peak = float(np.max(rms)) if rms.size else 0.0
    f0_raw, _voiced_flag, voiced_prob = librosa.pyin(
        seg_for_pitch,
        fmin=float(librosa.note_to_hz("C2")),
        fmax=float(librosa.note_to_hz("C7")),
        sr=sr,
        frame_length=frame_length,
        hop_length=hop_length,
    )
    f0 = np.asarray(f0_raw, dtype=np.float64)
    vprob = np.asarray(voiced_prob, dtype=np.float64)
    n_frames = len(f0)
    if len(rms) != n_frames and len(rms) > 0:
        rms = np.interp(np.linspace(0, 1, n_frames), np.linspace(0, 1, len(rms)), rms)
    elif len(rms) == 0:
        rms = np.zeros(n_frames, dtype=np.float64)

    above_floor = rms >= max(0.0008 * ref_rms, 5e-6)
    v_thresh = 0.025 if normalize_dynamics else 0.15
    voiced = (
        np.isfinite(f0)
        & (f0 > 0.0)
        & ((above_floor & (vprob >= v_thresh)) | ((rms >= 2e-5) & (vprob >= 0.35)))
    )

    f0, voiced = _fill_energy_sustained_gaps(
        f0, voiced, above_floor, max_silent_gap=4, max_sustained_gap=18
    )

    # Light median smoothing within contiguous voiced runs to suppress octave glitches.
    f0_clean = np.zeros_like(f0)
    i = 0
    while i < n_frames:
        if voiced[i]:
            j = i
            while j < n_frames and voiced[j]:
                j += 1
            seg_f0 = f0[i:j]
            if len(seg_f0) >= 3:
                f0_clean[i:j] = median_filter(seg_f0, size=3)
            else:
                f0_clean[i:j] = seg_f0
            i = j
        else:
            i += 1

    if snap_semitones:
        f0_clean = _flatten_vibrato_midi(
            f0_clean, voiced, vibrato_win=9, min_note_frames=4
        )

    # Interpolate pitch across silent gaps so phase stays continuous.
    f0_interp = f0_clean.copy()
    valid_idx = np.flatnonzero(voiced)
    if valid_idx.size > 0:
        all_idx = np.arange(n_frames)
        f0_interp = np.interp(all_idx, valid_idx, f0_clean[valid_idx])
    else:
        f0_interp[:] = 0.0

    if rms_peak <= 1e-8:
        amp = np.zeros_like(rms, dtype=np.float64)
    elif snap_semitones:
        amp = _build_flat_note_envelope(
            f0_clean, voiced, rms, ref_rms, normalize_dynamics=normalize_dynamics
        )
    elif normalize_dynamics:
        # Smooth 1.2s local envelope keeps soft sustained passages full and steady.
        local_win = max(5, int(round(1.2 * sr / hop_length)))
        local_env = uniform_filter1d(rms, size=local_win)
        denom = np.maximum(local_env, max(0.004 * ref_rms, 1e-5))
        rel = np.clip(rms / denom, 0.0, 1.0)
        amp = _apply_note_articulation(
            (0.68 + 0.32 * (rel ** 0.40)) * voiced.astype(np.float64), f0_clean, voiced
        )
    else:
        amp = _apply_note_articulation(
            (rms / rms_peak) * voiced.astype(np.float64), f0_clean, voiced
        )

    n_samples = len(seg)
    frame_times = np.linspace(0.0, 1.0, n_frames)
    sample_times = np.linspace(0.0, 1.0, n_samples)
    f0_samples = np.interp(sample_times, frame_times, f0_interp)
    amp_samples = np.interp(sample_times, frame_times, amp)

    # Sample-level smoothing prevents step-edge clicks/pops at note transitions.
    amp_win = max(1, int(round(0.006 * sr)))
    f0_win = max(1, int(round(0.003 * sr)))
    if amp_win > 1 and n_samples >= amp_win:
        amp_samples = uniform_filter1d(amp_samples, size=amp_win)
    if f0_win > 1 and n_samples >= f0_win:
        f0_samples = uniform_filter1d(f0_samples, size=f0_win)

    phase = 2.0 * np.pi * np.cumsum(f0_samples / float(sr))
    synth = amp_samples * (
        1.00 * np.sin(phase)
        + 0.50 * np.sin(2.0 * phase)
        + 0.30 * np.sin(3.0 * phase)
        + 0.18 * np.sin(4.0 * phase)
        + 0.08 * np.sin(5.0 * phase)
    )
    # Gentle soft limiter on transient spikes + headroom so output never clips/pops.
    s_peak = float(np.max(np.abs(synth)))
    if s_peak > 1e-8:
        norm = synth / s_peak
        limited = np.tanh(norm * 1.15) / np.tanh(1.15)
        synth = (limited * 0.82).astype(np.float32)
    else:
        synth = synth.astype(np.float32)

    # Short 5 ms fade-in/fade-out eliminates boundary clicks at clip start/end.
    fade_len = min(max(1, int(round(0.005 * sr))), synth.size // 2)
    if fade_len > 1:
        fade_in = np.linspace(0.0, 1.0, fade_len, dtype=np.float32)
        synth[:fade_len] *= fade_in
        synth[-fade_len:] *= fade_in[::-1]

    meta = {
        "start_sec": round(chosen_start, 2),
        "duration_sec": round(float(n_samples) / float(sr), 2),
        "voiced_ratio": round(float(np.mean(voiced)) if n_frames > 0 else 0.0, 3),
    }
    return synth, meta


def write_wav(path: str | Path, y: np.ndarray, sr: int = 22050) -> None:
    """Write mono float32 samples in [-1, 1] as 16-bit PCM WAV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.asarray(y, dtype=np.float32), -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)
    wavfile.write(str(out), int(sr), pcm16)


def synth_melody_file(
    audio_path: str | Path,
    out_wav: str | Path,
    duration_sec: float | None = None,
    start_sec: float | None = None,
    snap_semitones: bool = True,
    normalize_dynamics: bool = True,
    sr: int = 22050,
) -> dict[str, Any]:
    """Load an audio file, synthesize a desensitized melody clip, and save as WAV."""
    y = load_audio(Path(audio_path), target_sr=sr)
    synth, meta = synthesize_desensitized_melody(
        y,
        sr=sr,
        duration_sec=duration_sec,
        start_sec=start_sec,
        snap_semitones=snap_semitones,
        normalize_dynamics=normalize_dynamics,
    )
    write_wav(out_wav, synth, sr=sr)
    return meta


def synth_melody_for_group(
    db_path: str | Path,
    group_id: str,
    out_dir: str | Path,
    duration_sec: float | None = None,
    start_sec: float | None = None,
    snap_semitones: bool = True,
    normalize_dynamics: bool = True,
    source_path: str | Path | None = None,
    sr: int = 22050,
) -> tuple[Path, dict[str, Any]]:
    """Synthesize a desensitized WAV clip for a group (full track by default)."""
    if source_path is not None and Path(source_path).is_file():
        rep_path = Path(source_path)
    else:
        with FeatureCache(db_path) as cache:
            if cache.get_group(group_id) is None:
                raise KeyError(f"Group not found: {group_id}")
            members = cache.load_by_group(group_id)

        existing = [m for m in members if Path(m.path).is_file()]
        if not existing:
            raise FileNotFoundError(f"No existing audio files on disk for group: {group_id}")

        existing.sort(key=lambda r: r.active_duration)
        rep_path = Path(existing[len(existing) // 2].path)

    out_path = Path(out_dir) / f"{group_id}_synth.wav"
    meta = synth_melody_file(
        rep_path,
        out_path,
        duration_sec=duration_sec,
        start_sec=start_sec,
        snap_semitones=snap_semitones,
        normalize_dynamics=normalize_dynamics,
        sr=sr,
    )
    meta["source_file"] = rep_path.name
    meta["group_id"] = group_id
    return out_path, meta
