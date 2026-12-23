"""End-to-end CLI pipeline test using real .m4a files, cache reuse, clustering, and symlink export."""

from __future__ import annotations

import json
from pathlib import Path

import av
import numpy as np

from recording_classifier.cli import main

SR = 22050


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


def test_end_to_end_scan_cache_cluster_export(tmp_path: Path, capsys) -> None:
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    db_path = tmp_path / "cache.db"
    report_path = tmp_path / "clusters.json"
    export_dir = tmp_path / "exported"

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

    _write_m4a(rec_dir / "take_a1.m4a", _synth_melody(song_a))
    _write_m4a(
        rec_dir / "take_a2_slow.m4a",
        _synth_melody([(m, d * 1.6) for m, d in song_a], shift=2),
    )
    _write_m4a(rec_dir / "take_b1.m4a", _synth_melody(song_b))

    # First scan
    rc = main(["scan", str(rec_dir), "--db", str(db_path), "--mode", "instrumental"])
    assert rc == 0
    out1 = capsys.readouterr().out
    assert "processed=3" in out1

    # Second scan reuses cache
    rc = main(["scan", str(rec_dir), "--db", str(db_path), "--mode", "instrumental"])
    assert rc == 0
    out2 = capsys.readouterr().out
    assert "processed=0" in out2
    assert "skipped=3" in out2

    # Cluster
    rc = main(["cluster", "--db", str(db_path), "--out", str(report_path)])
    assert rc == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["summary"]["total_recordings"] == 3
    # 1 matched song group + 1 Miscellaneous group holding the singleton
    assert report["summary"]["instrumental_clusters"] == 2
    assert report["summary"]["instrumental_unclustered"] == 0
    song_cluster = next(c for c in report["clusters"] if c["size"] == 2)
    assert song_cluster["id"].startswith("grp_")
    misc_cluster = next(c for c in report["clusters"] if c["category_id"] == "misc")
    assert misc_cluster["size"] == 1

    # Export symlinks
    rc = main(["export", str(report_path), str(export_dir), "--action", "symlink"])
    assert rc == 0
    assert (export_dir / "clusters.json").exists()
    assert (export_dir / "manifest.csv").exists()
    cluster_dir = export_dir / song_cluster["id"]
    assert cluster_dir.is_dir()
    links = sorted(p.name for p in cluster_dir.iterdir() if p.is_symlink())
    assert links == ["take_a1.m4a", "take_a2_slow.m4a"]
    for name in links:
        assert (cluster_dir / name).resolve().exists()

    # Re-exporting cleans old managed symlinks without touching unrelated user folders
    keep_dir = export_dir / "notes_keep"
    keep_dir.mkdir()
    keep_file = keep_dir / "keep.txt"
    keep_file.write_text("user notes", encoding="utf-8")

    rc = main(["export", str(report_path), str(export_dir), "--action", "symlink"])
    assert rc == 0
    links_after = sorted(p.name for p in cluster_dir.iterdir() if p.is_symlink())
    assert links_after == ["take_a1.m4a", "take_a2_slow.m4a"]
    assert keep_file.read_text(encoding="utf-8") == "user notes"

    # Moving/renaming an already-scanned file reuses cached features by content hash
    moved_dir = rec_dir / "sub"
    moved_dir.mkdir()
    (rec_dir / "take_b1.m4a").rename(moved_dir / "take_b1_renamed.m4a")
    rc = main(["scan", str(rec_dir), "--db", str(db_path), "--mode", "instrumental"])
    assert rc == 0
    out3 = capsys.readouterr().out
    assert "processed=0" in out3
    assert "skipped=2" in out3
    assert "reused_by_hash=1" in out3
    assert "'total': 3" in out3
