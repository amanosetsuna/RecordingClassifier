"""Tests for the local zero-dependency Web UI HTTP server and API."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import av
import numpy as np

from recording_classifier.web.server import create_server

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


def _req(url: str, method: str = "GET", payload: dict | None = None, headers: dict | None = None):
    hdrs = dict(headers or {})
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    return urllib.request.urlopen(req, timeout=10)


def test_web_ui_end_to_end_and_audio_security(tmp_path: Path) -> None:
    rec_dir = tmp_path / "recordings"
    rec_dir.mkdir()
    out_dir = tmp_path / "exported"
    db_path = tmp_path / "ui_cache.db"
    report_path = tmp_path / "ui_clusters.json"
    state_file = tmp_path / "ui_state.json"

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

    a1 = rec_dir / "a1.m4a"
    a2 = rec_dir / "a2.m4a"
    b1 = rec_dir / "b1.m4a"
    _write_m4a(a1, _synth_melody(song_a))
    _write_m4a(a2, _synth_melody([(m, d * 1.4) for m, d in song_a], shift=2))
    _write_m4a(b1, _synth_melody(song_b))

    server = create_server(
        host="127.0.0.1",
        port=0,
        db_path=db_path,
        report_path=report_path,
        state_file=state_file,
    )
    port = server.server_address[1]
    base = f"http://127.0.0.1:{port}"
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        # 1. HTML index
        with _req(f"{base}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "RecordingClassifier" in html

        # 2. Browse endpoint
        with _req(f"{base}/api/browse?path={urllib.parse.quote(str(tmp_path))}") as resp:
            assert resp.status == 200
            bdata = json.loads(resp.read().decode("utf-8"))
            assert any(d["name"] == "recordings" for d in bdata["dirs"])

        # 3. Scan & cluster asynchronously
        with _req(
            f"{base}/api/scan",
            method="POST",
            payload={
                "input_dir": str(rec_dir),
                "output_dir": str(out_dir),
                "mode": "instrumental",
                "run_cluster": True,
                "offline": True,
            },
        ) as resp:
            assert resp.status == 202

        deadline = time.time() + 30.0
        state_data = None
        while time.time() < deadline:
            with _req(f"{base}/api/state") as resp:
                state_data = json.loads(resp.read().decode("utf-8"))
            if state_data["job"]["state"] in {"done", "error"}:
                break
            time.sleep(0.15)
        assert state_data is not None
        assert state_data["job"]["state"] == "done"
        report = state_data["report"]
        # 1 matched group (size=2) + 1 Miscellaneous group (size=1)
        assert report["summary"]["instrumental_clusters"] == 2
        assert report["summary"]["instrumental_unclustered"] == 0
        song_cluster = next(c for c in report["clusters"] if c["size"] == 2)

        # 4. Audio endpoint security & Range support
        try:
            _req(f"{base}/api/audio?path={urllib.parse.quote('/etc/passwd')}")
            raise AssertionError("Expected 403 for uncached path")
        except urllib.error.HTTPError as exc:
            assert exc.code == 403

        audio_url = f"{base}/api/audio?path={urllib.parse.quote(str(a1.resolve()))}"
        with _req(audio_url) as resp:
            assert resp.status == 200
            assert "audio/mp4" in resp.headers.get("Content-Type", "")
            assert len(resp.read()) > 1000

        with _req(audio_url, headers={"Range": "bytes=0-1023"}) as resp:
            assert resp.status == 206
            assert len(resp.read()) == 1024

        # 5. Rename cluster -> export custom folder -> rename again -> export cleans old folder
        cid = song_cluster["id"]
        with _req(
            f"{base}/api/clusters/rename",
            method="POST",
            payload={"cluster_id": cid, "name": "Song Alpha"},
        ) as resp:
            assert resp.status == 200

        with _req(
            f"{base}/api/export",
            method="POST",
            payload={"output_dir": str(out_dir), "action": "symlink"},
        ) as resp:
            assert resp.status == 200
        assert (out_dir / "Song Alpha").is_dir()

        # Unrelated user folder must survive re-export cleanup
        keep_dir = out_dir / "my_notes"
        keep_dir.mkdir()
        (keep_dir / "memo.txt").write_text("keep", encoding="utf-8")

        with _req(
            f"{base}/api/clusters/rename",
            method="POST",
            payload={"cluster_id": cid, "name": "Song Alpha Final"},
        ) as resp:
            assert resp.status == 200

        with _req(
            f"{base}/api/export",
            method="POST",
            payload={"output_dir": str(out_dir), "action": "symlink"},
        ) as resp:
            assert resp.status == 200
        assert not (out_dir / "Song Alpha").exists()
        assert (out_dir / "Song Alpha Final").is_dir()
        assert (keep_dir / "memo.txt").read_text(encoding="utf-8") == "keep"

        # 6. Move singleton from Miscellaneous into the song cluster
        with _req(
            f"{base}/api/clusters/move-file",
            method="POST",
            payload={"file_path": str(b1.resolve()), "target_id": cid},
        ) as resp:
            moved_report = json.loads(resp.read().decode("utf-8"))["report"]
        assert moved_report["summary"]["instrumental_unclustered"] == 0
        assert next(c for c in moved_report["clusters"] if c["id"] == cid)["size"] == 3
    finally:
        server.shutdown()
        server.server_close()
