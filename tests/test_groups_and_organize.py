"""Tests for legacy DB migration, persistent incremental grouping, in-place move, and undo."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import av
import numpy as np

from recording_classifier.cache import FeatureCache, RecordingRecord
from recording_classifier.organize import (
    apply_in_place_moves,
    apply_moves,
    undo_last_move,
)
from recording_classifier.pipeline import (
    recluster_single_group,
    run_incremental_group,
    run_scan,
)

SR = 22050


def _write_m4a(path: Path, samples: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def _synth_melody(notes: list[tuple[int, float]], sr: int = SR, shift: int = 0) -> np.ndarray:
    chunks = []
    for midi, dur in notes:
        n = int(round(dur * sr))
        freq = 440.0 * (2.0 ** ((midi + shift - 69) / 12.0))
        t = np.arange(n, dtype=np.float32) / float(sr)
        sig = (
            np.sin(2.0 * np.pi * freq * t)
            + 0.4 * np.sin(2.0 * np.pi * 2.0 * freq * t)
        ).astype(np.float32)
        chunks.append(sig)
    y = np.concatenate(chunks, axis=0)
    return (y * (0.7 / np.max(np.abs(y)))).astype(np.float32)


def test_legacy_db_migrates_cleanly(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE recordings (
            path TEXT PRIMARY KEY,
            file_hash TEXT NOT NULL,
            size_bytes INTEGER NOT NULL,
            mtime REAL NOT NULL,
            original_duration REAL NOT NULL,
            active_duration REAL NOT NULL,
            modality TEXT NOT NULL,
            modality_score REAL NOT NULL,
            transcript TEXT NOT NULL,
            normalized_lyrics TEXT NOT NULL,
            chroma_events BLOB,
            coarse_vec BLOB,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO recordings VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("/tmp/old.m4a", "abc123", 100, 1.0, 10.0, 9.0, "vocal", 50.0, "hi", "hi", None, None, 2.0),
    )
    conn.commit()
    conn.close()

    with FeatureCache(db_path) as cache:
        rec = cache.get("/tmp/old.m4a")
        assert rec is not None
        assert rec.group_id is None
        assert rec.assignment_source == "auto"
        assert cache.list_groups() == []
        assert cache.count_active_move_batches() == 0


def test_incremental_groups_merge_recluster_move_and_undo(tmp_path: Path) -> None:
    root = tmp_path / "recordings"
    sub = root / "sub"
    root.mkdir()
    sub.mkdir()
    db_path = tmp_path / "cache.db"

    song_a = [
        (60, 0.4), (62, 0.4), (64, 0.4), (67, 0.4),
        (69, 0.4), (67, 0.4), (64, 0.4), (62, 0.4),
        (60, 0.4), (64, 0.4), (67, 0.4), (72, 0.5),
    ]
    song_b = [
        (55, 0.4), (58, 0.4), (61, 0.4), (63, 0.4),
        (66, 0.4), (63, 0.4), (61, 0.4), (58, 0.4),
        (56, 0.4), (59, 0.4), (63, 0.4), (68, 0.5),
    ]
    song_c = [
        (57, 0.4), (60, 0.4), (65, 0.4), (62, 0.4),
        (68, 0.4), (65, 0.4), (60, 0.4), (57, 0.4),
        (59, 0.4), (63, 0.4), (66, 0.4), (70, 0.5),
    ]

    # Batch 1: Song A x2 (one in sub/) and Song B x2
    a1 = root / "a1.m4a"
    a2 = sub / "a2.m4a"
    b1 = root / "b1.m4a"
    b2 = root / "b2.m4a"
    _write_m4a(a1, _synth_melody(song_a))
    _write_m4a(a2, _synth_melody([(m, d * 1.4) for m, d in song_a], shift=1))
    _write_m4a(b1, _synth_melody(song_b))
    _write_m4a(b2, _synth_melody([(m, d * 1.2) for m, d in song_b], shift=2))

    run_scan(root, db_path=db_path, mode="instrumental")
    r1 = run_incremental_group(db_path, out_path=None)
    assert r1["summary"]["instrumental_clusters"] == 2
    assert r1["summary"]["instrumental_unclustered"] == 0

    # Find group IDs for Song A and Song B
    gid_a = next(c["id"] for c in r1["clusters"] if any(f["filename"] == "a1.m4a" for f in c["files"]))
    gid_b = next(c["id"] for c in r1["clusters"] if any(f["filename"] == "b1.m4a" for f in c["files"]))

    with FeatureCache(db_path) as cache:
        cache.rename_group(gid_a, "Piece Alpha")

    # Batch 2: 1 new take of Song A + 2 takes of Song C
    a3 = root / "a3.m4a"
    c1 = root / "c1.m4a"
    c2 = root / "c2.m4a"
    _write_m4a(a3, _synth_melody([(m, d * 1.5) for m, d in song_a], shift=3))
    _write_m4a(c1, _synth_melody(song_c))
    _write_m4a(c2, _synth_melody([(m, d * 1.3) for m, d in song_c], shift=2))

    run_scan(root, db_path=db_path, mode="instrumental")
    r2 = run_incremental_group(db_path, out_path=None)
    assert r2["summary"]["instrumental_clusters"] == 3

    group_a_after = next(c for c in r2["clusters"] if c["id"] == gid_a)
    assert group_a_after["name"] == "Piece Alpha"
    assert {f["filename"] for f in group_a_after["files"]} == {"a1.m4a", "a2.m4a", "a3.m4a"}

    gid_c = next(c["id"] for c in r2["clusters"] if any(f["filename"] == "c1.m4a" for f in c["files"]))
    assert gid_c not in {gid_a, gid_b}

    # Manually merge Song C into Song A; verify incremental grouping preserves manual merge
    with FeatureCache(db_path) as cache:
        cache.merge_groups(gid_c, gid_a)
    r3 = run_incremental_group(db_path, out_path=None)
    assert r3["summary"]["instrumental_clusters"] == 2

    # Re-cluster ONLY Song A group; Song C should split back out without touching Song B
    r4 = recluster_single_group(db_path, gid_a, out_path=None)
    assert r4["summary"]["instrumental_clusters"] == 3
    group_a_split = next(c for c in r4["clusters"] if c["id"] == gid_a)
    assert {f["filename"] for f in group_a_split["files"]} == {"a1.m4a", "a2.m4a", "a3.m4a"}
    group_b_intact = next(c for c in r4["clusters"] if c["id"] == gid_b)
    assert {f["filename"] for f in group_b_intact["files"]} == {"b1.m4a", "b2.m4a"}

    # In-place move into group subfolders under root
    move_res = apply_in_place_moves(db_path, root, include_unclustered=False)
    assert move_res["moved"] == 7
    assert (root / "Piece Alpha" / "a1.m4a").is_file()
    assert (root / "Piece Alpha" / "a2.m4a").is_file()
    assert not a2.exists()

    # Scanning after in-place move must skip all 7 files (DB paths stayed in sync!)
    scan_after = run_scan(root, db_path=db_path, mode="instrumental")
    assert scan_after.processed == 0
    assert scan_after.skipped == 7

    # Undo restores every file back to exact original path (including sub/a2.m4a)
    undo_res = undo_last_move(db_path)
    assert undo_res["restored"] == 7
    assert undo_res["missing"] == 0
    assert a1.is_file()
    assert a2.is_file()
    assert not (root / "Piece Alpha").exists()

    # After undo, DB paths are restored too and cache features remain intact
    scan_after_undo = run_scan(root, db_path=db_path, mode="instrumental")
    assert scan_after_undo.processed == 0
    assert scan_after_undo.skipped == 7


def test_move_to_separate_target_dir_keeps_source_and_undoes_cleanly(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    sub = staging / "old_sub"
    target = tmp_path / "library"
    sub.mkdir(parents=True)
    db_path = tmp_path / "sep.db"

    keep_file = staging / "notes.txt"
    keep_file.write_text("unrelated user note", encoding="utf-8")

    with FeatureCache(db_path) as cache:
        grp = cache.create_group("vocal", name="Track One")
        f1 = staging / "t1.m4a"
        f2 = sub / "t2.m4a"
        f1.write_bytes(b"fake1")
        f2.write_bytes(b"fake2")
        for idx, p in enumerate((f1, f2)):
            cache.upsert(
                RecordingRecord(
                    path=str(p),
                    file_hash=f"h_{idx}",
                    size_bytes=5,
                    mtime=1.0,
                    original_duration=10.0,
                    active_duration=9.0,
                    modality="vocal",
                    modality_score=60.0,
                    transcript="la la",
                    normalized_lyrics="la la",
                    chroma_events=np.zeros((0, 12), dtype=np.float32),
                    coarse_vec=np.zeros(300, dtype=np.float32),
                    updated_at=1.0,
                    group_id=grp.id,
                )
            )

    res = apply_moves(db_path, staging, target_dir=target, include_unclustered=False)
    assert res["moved"] == 2
    assert (target / "Track One" / "t1.m4a").is_file()
    assert (target / "Track One" / "t2.m4a").is_file()
    assert staging.is_dir()
    assert keep_file.read_text(encoding="utf-8") == "unrelated user note"

    with FeatureCache(db_path) as cache:
        assert cache.get(str((target / "Track One" / "t1.m4a").resolve())) is not None
        assert cache.get(str(f1.resolve())) is None

    undo_res = undo_last_move(db_path)
    assert undo_res["restored"] == 2
    assert f1.is_file()
    assert f2.is_file()
    assert not target.exists()


def test_batched_move_and_undo_150_files_is_fast(tmp_path: Path) -> None:
    import time

    staging = tmp_path / "batch_src"
    target = tmp_path / "batch_dst"
    staging.mkdir()
    db_path = tmp_path / "batch.db"

    with FeatureCache(db_path) as cache:
        grp = cache.create_group("instrumental", name="Large Piece")
        for i in range(150):
            p = staging / f"rec_{i:03d}.m4a"
            p.write_bytes(b"x")
            cache.upsert(
                RecordingRecord(
                    path=str(p),
                    file_hash=f"bh_{i}",
                    size_bytes=1,
                    mtime=1.0,
                    original_duration=10.0,
                    active_duration=9.0,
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

    t0 = time.perf_counter()
    res = apply_moves(db_path, staging, target_dir=target, commit_batch_size=50)
    undo_res = undo_last_move(db_path, commit_batch_size=50)
    elapsed = time.perf_counter() - t0

    assert res["moved"] == 150
    assert undo_res["restored"] == 150
    assert elapsed < 2.0
