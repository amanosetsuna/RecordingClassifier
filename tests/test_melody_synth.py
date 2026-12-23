"""Tests for local desensitized melody synthesis (f0 + leveled RMS harmonic tone)."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np
from scipy.io import wavfile

from recording_classifier.cache import FeatureCache, RecordingRecord
from recording_classifier.melody_synth import (
    synth_melody_for_group,
    synthesize_desensitized_melody,
)

SR = 22050


def _synth_notes(
    notes: list[tuple[int, float, float]], sr: int = SR
) -> np.ndarray:
    """Synthesize notes as (midi, duration_sec, amplitude)."""
    chunks = []
    for midi, dur, amp in notes:
        n = int(round(dur * sr))
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        t = np.arange(n, dtype=np.float32) / float(sr)
        sig = amp * (
            np.sin(2.0 * np.pi * freq * t)
            + 0.4 * np.sin(2.0 * np.pi * 2.0 * freq * t)
        ).astype(np.float32)
        chunks.append(sig)
    return np.concatenate(chunks, axis=0).astype(np.float32)


def _write_m4a(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    samples = np.asarray(samples, dtype=np.float32).reshape(1, -1)
    with av.open(str(path), mode="w", format="ipod") as container:
        stream = container.add_stream("aac", rate=sr, layout="mono")
        frame_size = 1024
        for start in range(0, samples.shape[1], frame_size):
            chunk = samples[:, start : start + frame_size]
            frame = av.AudioFrame.from_ndarray(chunk, format="fltp", layout="mono")
            frame.sample_rate = sr
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def test_synthesize_full_track_preserves_duration_and_voiced_ratio() -> None:
    melody = [
        (60, 0.5, 0.7), (64, 0.5, 0.7), (67, 0.5, 0.7),
        (72, 0.6, 0.7), (67, 0.5, 0.7), (64, 0.5, 0.7), (60, 0.6, 0.7),
    ]
    y = _synth_notes(melody)
    synth, meta = synthesize_desensitized_melody(
        y, sr=SR, duration_sec=None, snap_semitones=True, normalize_dynamics=True
    )

    assert synth.dtype == np.float32
    assert abs(meta["duration_sec"] - len(y) / SR) < 0.2
    assert meta["voiced_ratio"] > 0.6
    assert 0.5 <= float(np.max(np.abs(synth))) <= 0.85
    # Verify smooth boundaries and bounded sample-to-sample derivative (no click/pop spikes)
    assert abs(float(synth[0])) < 0.05
    assert abs(float(synth[-1])) < 0.05
    assert float(np.max(np.abs(np.diff(synth)))) < 0.55


def test_synthesize_boosts_soft_passages_with_dynamic_leveling() -> None:
    # First 5s loud (amp=0.9), next 5s soft (amp=0.08)
    loud = [(60 + (i % 5), 0.5, 0.9) for i in range(10)]
    soft = [(62 + (i % 5), 0.5, 0.08) for i in range(10)]
    y = _synth_notes(loud + soft)

    synth, _meta = synthesize_desensitized_melody(
        y, sr=SR, duration_sec=None, normalize_dynamics=True
    )
    mid = len(synth) // 2
    rms_loud = float(np.sqrt(np.mean(synth[:mid] ** 2)))
    rms_soft = float(np.sqrt(np.mean(synth[mid:] ** 2)))
    assert rms_soft >= 0.35 * rms_loud


def test_synthesize_preserves_very_soft_passages_and_keeps_silence_quiet() -> None:
    # 3s loud (0.9) + 3s very soft (0.025, ~ -31 dB) + 2s pure silence (0.0)
    loud = [(60 + (i % 4), 0.75, 0.9) for i in range(4)]
    soft = [(62 + (i % 4), 0.75, 0.025) for i in range(4)]
    silence = np.zeros(int(2.0 * SR), dtype=np.float32)
    y = np.concatenate([_synth_notes(loud), _synth_notes(soft), silence], axis=0)

    synth, _meta = synthesize_desensitized_melody(
        y, sr=SR, duration_sec=None, normalize_dynamics=True
    )
    n_loud = int(3.0 * SR)
    n_soft = int(3.0 * SR)
    rms_loud = float(np.sqrt(np.mean(synth[:n_loud] ** 2)))
    rms_soft = float(np.sqrt(np.mean(synth[n_loud : n_loud + n_soft] ** 2)))
    # Trailing silence may be trimmed; if present, assert it stays near zero.
    assert rms_soft >= 0.30 * rms_loud
    if synth.size > n_loud + n_soft + int(0.5 * SR):
        rms_sil = float(np.sqrt(np.mean(synth[n_loud + n_soft :] ** 2)))
        assert rms_sil < 0.05 * rms_loud


def test_synthesize_preserves_low_sustained_very_soft_note() -> None:
    # Loud passage (0.9) followed by ultra-soft low sustained note (G2, amp=0.003, ~ -50 dB)
    loud = [(64, 1.5, 0.9), (67, 1.5, 0.9)]
    low_soft = [(43, 3.0, 0.003)]
    y = np.concatenate([_synth_notes(loud), _synth_notes(low_soft)], axis=0)

    synth, _meta = synthesize_desensitized_melody(
        y, sr=SR, duration_sec=None, normalize_dynamics=True
    )
    n_loud = int(3.0 * SR)
    rms_loud = float(np.sqrt(np.mean(synth[:n_loud] ** 2)))
    rms_soft = float(np.sqrt(np.mean(synth[n_loud:] ** 2)))
    assert rms_soft >= 0.30 * rms_loud


def test_synthesize_flattens_pitch_and_amplitude_vibrato() -> None:
    import librosa

    dur = 4.0
    n = int(round(dur * SR))
    t = np.arange(n, dtype=np.float64) / float(SR)
    # A4 (440 Hz) with strong 6 Hz pitch vibrato (+/- 0.8 semitones)
    # AND strong 6 Hz amplitude vibrato (+/- 35%)
    midi_vib = 69.0 + 0.8 * np.sin(2.0 * np.pi * 6.0 * t)
    f0_vib = 440.0 * (2.0 ** ((midi_vib - 69.0) / 12.0))
    amp_vib = 0.65 * (1.0 + 0.35 * np.sin(2.0 * np.pi * 6.0 * t))
    phase = 2.0 * np.pi * np.cumsum(f0_vib / float(SR))
    y = (amp_vib * (np.sin(phase) + 0.3 * np.sin(2.0 * phase))).astype(np.float32)

    synth, _meta = synthesize_desensitized_melody(
        y, sr=SR, duration_sec=None, snap_semitones=True, normalize_dynamics=True
    )

    mid = synth[SR : 3 * SR]
    f0_out, _vf, _vp = librosa.pyin(
        mid, fmin=220.0, fmax=880.0, sr=SR, frame_length=2048, hop_length=512
    )
    valid = f0_out[np.isfinite(f0_out)]
    assert valid.size > 20
    midi_out = 69.0 + 12.0 * np.log2(valid / 440.0)
    assert float(np.std(midi_out)) < 0.15

    # Check amplitude vibrato is completely flattened across 50ms hops
    hop = int(0.05 * SR)
    rms_hops = np.array(
        [
            float(np.sqrt(np.mean(mid[k : k + hop] ** 2)))
            for k in range(0, len(mid) - hop, hop)
        ]
    )
    assert float(np.std(rms_hops) / np.mean(rms_hops)) < 0.08


def test_synth_melody_for_group_supports_explicit_source_path(tmp_path: Path) -> None:
    melody = [(60, 0.4, 0.7), (62, 0.4, 0.7), (64, 0.4, 0.7), (67, 0.4, 0.7)]
    m4a_path = tmp_path / "chosen_take.m4a"
    _write_m4a(m4a_path, _synth_notes(melody))

    db_path = tmp_path / "synth.db"
    with FeatureCache(db_path) as cache:
        grp = cache.create_group("instrumental", name="Test Group")
        cache.upsert(
            RecordingRecord(
                path=str(m4a_path),
                file_hash="sh1",
                size_bytes=m4a_path.stat().st_size,
                mtime=1.0,
                original_duration=1.6,
                active_duration=1.6,
                modality="instrumental",
                modality_score=0.0,
                transcript="",
                normalized_lyrics="",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=grp.id,
            )
        )

    out_dir = tmp_path / "out_wavs"
    wav_path, meta = synth_melody_for_group(
        db_path, grp.id, out_dir, duration_sec=None, source_path=m4a_path
    )
    assert wav_path.is_file()
    sr_read, data = wavfile.read(str(wav_path))
    assert sr_read == SR
    assert data.ndim == 1
    assert data.size > SR
    assert meta["source_file"] == "chosen_take.m4a"
