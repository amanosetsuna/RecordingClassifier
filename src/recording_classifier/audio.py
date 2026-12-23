"""Audio discovery, PyAV decoding, hashing, and silence-trimming preprocessing."""

from __future__ import annotations

import hashlib
from pathlib import Path

import av
import librosa
import numpy as np

from recording_classifier.config import SUPPORTED_EXTENSIONS, AudioConfig


def discover_audio_files(root: Path) -> list[Path]:
    """Recursively discover supported audio files sorted deterministically."""
    root = Path(root).expanduser().resolve()
    if root.is_file():
        return [root] if root.suffix.lower() in SUPPORTED_EXTENSIONS else []
    if not root.exists():
        raise FileNotFoundError(f"Input path does not exist: {root}")

    files = [
        p
        for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    files.sort(key=lambda p: str(p))
    return files


def compute_file_hash(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute SHA-256 hex digest of a file via chunked reading."""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def load_audio(path: Path, target_sr: int = 22050) -> np.ndarray:
    """Decode any FFmpeg-supported audio file to mono float32 via PyAV."""
    path = Path(path)
    chunks: list[np.ndarray] = []

    with av.open(str(path)) as container:
        audio_streams = [s for s in container.streams if s.type == "audio"]
        if not audio_streams:
            raise ValueError(f"No audio stream found in file: {path}")
        stream = audio_streams[0]
        resampler = av.AudioResampler(format="flt", layout="mono", rate=target_sr)

        for frame in container.decode(stream):
            resampled = resampler.resample(frame)
            if resampled is None:
                continue
            for rframe in resampled:
                arr = rframe.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32, copy=False))

        # Flush buffered samples from the resampler
        flushed = resampler.resample(None)
        if flushed is not None:
            for rframe in flushed:
                arr = rframe.to_ndarray()
                chunks.append(arr.reshape(-1).astype(np.float32, copy=False))

    if not chunks:
        raise ValueError(f"Decoded audio is empty: {path}")

    y = np.concatenate(chunks, axis=0)
    if y.size == 0:
        raise ValueError(f"Decoded audio has zero samples: {path}")
    return y.astype(np.float32, copy=False)


def preprocess_audio(
    y: np.ndarray, sr: int, cfg: AudioConfig | None = None
) -> tuple[np.ndarray, float, float]:
    """Normalize audio, trim leading/trailing silence, and compress long pauses.

    Returns:
        (y_active, original_duration_sec, active_duration_sec)
    """
    if cfg is None:
        cfg = AudioConfig(sample_rate=sr)

    y = np.asarray(y, dtype=np.float32).reshape(-1)
    original_duration = float(len(y)) / float(sr) if sr > 0 else 0.0
    if y.size == 0:
        return np.zeros(0, dtype=np.float32), original_duration, 0.0

    peak = float(np.max(np.abs(y)))
    if peak > 1e-8:
        y = y * (0.95 / peak)
    else:
        return np.zeros(0, dtype=np.float32), original_duration, 0.0

    intervals = librosa.effects.split(
        y,
        top_db=cfg.trim_top_db,
        frame_length=cfg.frame_length,
        hop_length=cfg.hop_length,
    )
    if len(intervals) == 0:
        return np.zeros(0, dtype=np.float32), original_duration, 0.0

    gap_samples = max(0, int(round(cfg.pause_gap_sec * sr)))
    gap = np.zeros(gap_samples, dtype=np.float32)

    pieces: list[np.ndarray] = []
    cur_start, cur_end = int(intervals[0][0]), int(intervals[0][1])

    for start_raw, end_raw in intervals[1:]:
        start, end = int(start_raw), int(end_raw)
        if start - cur_end <= gap_samples:
            # Close enough: preserve natural gap without extra silence compression
            cur_end = max(cur_end, end)
        else:
            pieces.append(y[cur_start:cur_end])
            if gap_samples > 0:
                pieces.append(gap)
            cur_start, cur_end = start, end

    pieces.append(y[cur_start:cur_end])
    y_active = np.concatenate(pieces, axis=0).astype(np.float32, copy=False)
    active_duration = float(len(y_active)) / float(sr) if sr > 0 else 0.0
    return y_active, original_duration, active_duration
