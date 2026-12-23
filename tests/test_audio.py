"""Tests for audio decoding (PyAV .m4a round-trip) and silence-trimming preprocessing."""

from __future__ import annotations

from pathlib import Path

import av
import numpy as np

from recording_classifier.audio import load_audio, preprocess_audio
from recording_classifier.config import AudioConfig


def _write_m4a(path: Path, samples: np.ndarray, sr: int = 22050) -> None:
    """Encode mono float32 samples into a real AAC-in-M4A container via PyAV."""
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


def test_m4a_roundtrip_decode(tmp_path: Path) -> None:
    sr = 22050
    t = np.linspace(0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    tone = 0.5 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    m4a_path = tmp_path / "sample.m4a"
    _write_m4a(m4a_path, tone, sr=sr)

    decoded = load_audio(m4a_path, target_sr=sr)
    assert decoded.dtype == np.float32
    assert decoded.ndim == 1
    decoded_dur = len(decoded) / sr
    assert 1.35 <= decoded_dur <= 1.7
    assert float(np.max(np.abs(decoded))) > 0.2


def test_preprocess_trims_silence_and_compresses_pauses() -> None:
    sr = 22050
    t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
    tone = (0.4 * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)

    lead = np.zeros(int(2.0 * sr), dtype=np.float32)
    gap = np.zeros(int(3.0 * sr), dtype=np.float32)
    tail = np.zeros(int(2.0 * sr), dtype=np.float32)

    raw = np.concatenate([lead, tone, gap, tone, tail])
    cfg = AudioConfig(sample_rate=sr, trim_top_db=30.0, pause_gap_sec=0.15)
    y_active, orig_dur, active_dur = preprocess_audio(raw, sr, cfg)

    assert abs(orig_dur - 9.0) < 0.05
    # Two 1.0s active segments + ~0.15s compressed pause should be close to 2.15s
    assert 1.9 <= active_dur <= 2.6
    assert abs(float(np.max(np.abs(y_active))) - 0.95) < 0.02
