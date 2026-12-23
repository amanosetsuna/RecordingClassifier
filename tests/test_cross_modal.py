"""Tests for cross-modal melody merge suggestions and confirmation-gated application."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from recording_classifier.cache import FeatureCache, RecordingRecord
from recording_classifier.config import InstrumentalConfig
from recording_classifier.instrumental import extract_instrumental_features
from recording_classifier.pipeline import (
    apply_merge_suggestions,
    find_cross_modal_suggestions,
)

SR = 22050


def _synth_melody(notes: list[tuple[int, float]], sr: int = SR, shift: int = 0) -> np.ndarray:
    chunks = []
    for midi, dur in notes:
        n = int(round(dur * sr))
        freq = 440.0 * (2.0 ** ((midi + shift - 69) / 12.0))
        t = np.arange(n, dtype=np.float32) / float(sr)
        sig = (
            np.sin(2.0 * np.pi * freq * t)
            + 0.45 * np.sin(2.0 * np.pi * 2.0 * freq * t)
        ).astype(np.float32)
        chunks.append(sig)
    y = np.concatenate(chunks, axis=0)
    return (y * (0.8 / np.max(np.abs(y)))).astype(np.float32)


def test_cross_modal_suggestions_match_same_melody_and_skip_unrelated(tmp_path: Path) -> None:
    song_a = [
        (60, 0.45), (62, 0.45), (64, 0.45), (67, 0.45),
        (69, 0.50), (67, 0.45), (64, 0.45), (62, 0.45),
        (60, 0.45), (64, 0.45), (67, 0.45), (72, 0.60),
    ]
    song_b = [
        (55, 0.45), (58, 0.45), (61, 0.45), (63, 0.45),
        (66, 0.50), (63, 0.45), (61, 0.45), (58, 0.45),
        (56, 0.45), (59, 0.45), (63, 0.45), (68, 0.55),
    ]
    cfg = InstrumentalConfig()
    db_path = tmp_path / "xmodal.db"

    def _rec(name: str, modality: str, y: np.ndarray, gid: str | None) -> RecordingRecord:
        ev, coarse = extract_instrumental_features(y, SR, cfg)
        dur = float(len(y)) / float(SR)
        return RecordingRecord(
            path=str(tmp_path / name),
            file_hash=name,
            size_bytes=100,
            mtime=1.0,
            original_duration=dur,
            active_duration=dur,
            modality=modality,
            modality_score=60.0 if modality == "vocal" else 0.0,
            transcript="sample lyric" if modality == "vocal" else "",
            normalized_lyrics="sample lyric" if modality == "vocal" else "",
            chroma_events=ev,
            coarse_vec=coarse,
            updated_at=1.0,
            group_id=gid,
        )

    with FeatureCache(db_path) as cache:
        g_va = cache.create_group("vocal", name="Song Alpha")
        g_ia = cache.create_group("instrumental", name="")
        g_ib = cache.create_group("instrumental", name="")

        cache.upsert(_rec("va1.m4a", "vocal", _synth_melody(song_a), g_va.id))
        cache.upsert(_rec("va2.m4a", "vocal", _synth_melody(song_a, shift=1), g_va.id))

        cache.upsert(
            _rec("ia1.m4a", "instrumental", _synth_melody([(m, d * 1.4) for m, d in song_a], shift=2), g_ia.id)
        )
        cache.upsert(
            _rec("ia2.m4a", "instrumental", _synth_melody([(m, d * 1.2) for m, d in song_a], shift=3), g_ia.id)
        )
        # Unclustered instrumental take of Song A
        cache.upsert(
            _rec("ia_solo.m4a", "instrumental", _synth_melody([(m, d * 1.3) for m, d in song_a], shift=0), None)
        )

        # Unrelated Song B
        cache.upsert(_rec("ib1.m4a", "instrumental", _synth_melody(song_b), g_ib.id))
        cache.upsert(_rec("ib2.m4a", "instrumental", _synth_melody(song_b, shift=1), g_ib.id))

    suggestions = find_cross_modal_suggestions(
        db_path, inst_cfg=cfg, threshold=0.35, include_unclustered=True
    )
    by_src = {(s.kind, s.source_id): s for s in suggestions}
    assert ("group", g_ia.id) in by_src
    assert by_src[("group", g_ia.id)].target_id == g_va.id
    assert ("file", str(tmp_path / "ia_solo.m4a")) in by_src
    assert by_src[("file", str(tmp_path / "ia_solo.m4a"))].target_id == g_va.id
    assert ("group", g_ib.id) not in by_src

    res = apply_merge_suggestions(db_path, suggestions, out_path=None)
    assert res == {"merged_groups": 1, "moved_files": 1}

    with FeatureCache(db_path) as cache:
        assert cache.get_group(g_ia.id) is None
        va = cache.get_group(g_va.id)
        assert va is not None and va.name == "Song Alpha"
        assert len(cache.load_by_group(g_va.id)) == 5
        assert len(cache.load_by_group(g_ib.id)) == 2
