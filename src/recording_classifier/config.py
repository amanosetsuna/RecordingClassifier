"""Configuration dataclasses and defaults for RecordingClassifier."""

from __future__ import annotations

from dataclasses import dataclass, field

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".m4a", ".mp3", ".wav", ".flac", ".ogg", ".aac", ".opus", ".wma"}
)


@dataclass(slots=True)
class AudioConfig:
    sample_rate: int = 22050
    trim_top_db: float = 30.0
    pause_gap_sec: float = 0.15
    min_active_sec: float = 2.0
    frame_length: int = 2048
    hop_length: int = 512


@dataclass(slots=True)
class InstrumentalConfig:
    hop_length: int = 512
    cens_win_len_smooth: int = 21
    downsample_factor: int = 8
    event_merge_cos_thresh: float = 0.92
    event_max_merge_frames: int = 15
    sw_match_thresh: float = 0.75
    sw_gap_penalty: float = 0.12
    sw_length_prior: float = 8.0
    top_k_candidates: int = 60
    transposition_invariant: bool = True
    cluster_threshold: float = 0.30


@dataclass(slots=True)
class VocalConfig:
    whisper_model: str = "small"
    whisper_device: str = "auto"
    whisper_compute_type: str = "auto"
    vocal_probe_sec: float = 45.0
    vocal_min_units_per_min: float = 16.0
    vocal_min_unique_units: int = 9
    cluster_threshold: float = 0.32


@dataclass(slots=True)
class ClusterConfig:
    resolution: float = 1.0
    min_cluster_size: int = 2
    seed: int = 42


@dataclass(slots=True)
class AppConfig:
    audio: AudioConfig = field(default_factory=AudioConfig)
    instrumental: InstrumentalConfig = field(default_factory=InstrumentalConfig)
    vocal: VocalConfig = field(default_factory=VocalConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
