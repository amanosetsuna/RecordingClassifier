"""Zero-dependency local HTTP server for the RecordingClassifier Web UI."""

from __future__ import annotations

import json
import mimetypes
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from recording_classifier.cache import FeatureCache
from recording_classifier.cluster import (
    export_clusters,
    merge_clusters,
    move_file_to_cluster,
    rename_cluster,
)
from recording_classifier.config import (
    AudioConfig,
    ClusterConfig,
    InstrumentalConfig,
    VocalConfig,
)
from recording_classifier.pipeline import ScanProgress, run_cluster, run_scan

_UI_HTML_PATH = Path(__file__).with_name("index.html")
_STATE_FILE_DEFAULT = Path(".cache/ui_state.json")

_MIME_OVERRIDES = {
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".flac": "audio/flac",
    ".ogg": "audio/ogg",
    ".opus": "audio/ogg",
    ".wma": "audio/x-ms-wma",
}


class JobManager:
    """Thread-safe tracker for a single background scan/cluster job."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._state: dict[str, Any] = self._idle_state()

    @staticmethod
    def _idle_state() -> dict[str, Any]:
        return {
            "state": "idle",
            "phase": "idle",
            "done": 0,
            "total": 0,
            "processed": 0,
            "skipped": 0,
            "reused_by_hash": 0,
            "failed": 0,
            "current_file": "",
            "device_used": None,
            "message": "",
            "errors": [],
            "started_at": None,
            "finished_at": None,
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def is_running(self) -> bool:
        with self._lock:
            return self._state["state"] == "running"

    def update(self, **kwargs: Any) -> None:
        with self._lock:
            self._state.update(kwargs)

    def cancel(self) -> None:
        self._cancel_event.set()

    def start(self, target_fn) -> bool:
        with self._lock:
            if self._state["state"] == "running":
                return False
            self._cancel_event = threading.Event()
            self._state = self._idle_state()
            self._state["state"] = "running"
            self._state["phase"] = "starting"
            self._state["started_at"] = time.time()
            cancel_event = self._cancel_event

        def _runner() -> None:
            try:
                target_fn(self, cancel_event)
            except Exception as exc:
                self.update(
                    state="error",
                    phase="error",
                    message=str(exc),
                    finished_at=time.time(),
                )

        self._thread = threading.Thread(target=_runner, daemon=True)
        self._thread.start()
        return True


class UIContext:
    """Shared state and settings persistence for the local Web UI server."""

    def __init__(
        self,
        db_path: str | Path = "recordings_cache.db",
        report_path: str | Path = "clusters.json",
        state_file: str | Path = _STATE_FILE_DEFAULT,
    ) -> None:
        self._lock = threading.Lock()
        self.state_file = Path(state_file)
        self.jobs = JobManager()
        self.settings: dict[str, Any] = {
            "input_dir": "",
            "output_dir": str(Path("output").resolve()),
            "db_path": str(Path(db_path).resolve()),
            "report_path": str(Path(report_path).resolve()),
            "mode": "auto",
            "action": "symlink",
            "offline": True,
            "whisper_model": "small",
            "inst_threshold": 0.30,
            "vocal_threshold": 0.32,
            "transposition_invariant": True,
            "melody_only": False,
            "rescan": False,
            "clean": True,
        }
        self._load_settings()

    def _load_settings(self) -> None:
        if not self.state_file.is_file():
            return
        try:
            saved = json.loads(self.state_file.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for key in self.settings:
                    if key in saved:
                        self.settings[key] = saved[key]
        except Exception:
            pass

    def save_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            for key, val in updates.items():
                if key in self.settings:
                    self.settings[key] = val
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(
                json.dumps(self.settings, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            return dict(self.settings)

    def get_settings(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.settings)

    def read_cache_stats(self) -> dict[str, int]:
        db_path = Path(self.get_settings()["db_path"])
        if not db_path.exists():
            return {"total": 0, "vocal": 0, "instrumental": 0, "too_short": 0}
        try:
            with FeatureCache(db_path) as cache:
                stats = cache.stats()
            return {
                "total": int(stats.get("total", 0)),
                "vocal": int(stats.get("vocal", 0)),
                "instrumental": int(stats.get("instrumental", 0)),
                "too_short": int(stats.get("too_short", 0)),
            }
        except Exception:
            return {"total": 0, "vocal": 0, "instrumental": 0, "too_short": 0}

    def read_report(self) -> dict[str, Any] | None:
        report_path = Path(self.get_settings()["report_path"])
        if not report_path.is_file():
            return None
        try:
            return json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            return None

    def write_report(self, report: dict[str, Any]) -> None:
        report_path = Path(self.get_settings()["report_path"])
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def is_path_cached(self, file_path: str) -> bool:
        db_path = Path(self.get_settings()["db_path"])
        if not db_path.exists():
            return False
        try:
            with FeatureCache(db_path) as cache:
                return cache.get(file_path) is not None
        except Exception:
            return False


def _list_subdirectories(path_str: str | None) -> dict[str, Any]:
    target = Path(path_str).expanduser() if path_str else Path.home()
    if not target.exists() or not target.is_dir():
        target = Path.cwd()
    target = target.resolve()

    dirs: list[dict[str, str]] = []
    try:
        for entry in sorted(target.iterdir(), key=lambda p: p.name.lower()):
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                dirs.append({"name": entry.name, "path": str(entry)})
    except PermissionError:
        pass

    parent = str(target.parent) if target.parent != target else None
    return {"path": str(target), "parent": parent, "dirs": dirs}


def _guess_audio_mime(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[ext]
    mime, _ = mimetypes.guess_type(str(path))
    return mime or "application/octet-stream"


def _make_handler(ctx: UIContext):
    class RecordingClassifierHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Any, status: int = 200) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8"))

        def _serve_audio(self, file_path: str) -> None:
            if not file_path or not ctx.is_path_cached(file_path):
                self._send_json({"error": "Audio path is not in cache"}, status=403)
                return
            path = Path(file_path)
            if not path.is_file():
                self._send_json({"error": "Audio file not found on disk"}, status=404)
                return

            size = path.stat().st_size
            mime = _guess_audio_mime(path)
            range_hdr = self.headers.get("Range")

            start = 0
            end = size - 1
            status = HTTPStatus.OK

            if range_hdr and range_hdr.startswith("bytes="):
                spec = range_hdr.removeprefix("bytes=").split(",", 1)[0].strip()
                parts = spec.split("-", 1)
                try:
                    if parts[0]:
                        start = int(parts[0])
                        end = int(parts[1]) if parts[1] else size - 1
                    elif parts[1]:
                        suffix = int(parts[1])
                        start = max(0, size - suffix)
                        end = size - 1
                    if start >= size or end < start:
                        self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                        self.send_header("Content-Range", f"bytes */{size}")
                        self.end_headers()
                        return
                    end = min(end, size - 1)
                    status = HTTPStatus.PARTIAL_CONTENT
                except ValueError:
                    start, end, status = 0, size - 1, HTTPStatus.OK

            content_length = end - start + 1
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(content_length))
            if status == HTTPStatus.PARTIAL_CONTENT:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()

            chunk_size = 64 * 1024
            try:
                with path.open("rb") as fh:
                    fh.seek(start)
                    remaining = content_length
                    while remaining > 0:
                        data = fh.read(min(chunk_size, remaining))
                        if not data:
                            break
                        self.wfile.write(data)
                        remaining -= len(data)
            except (BrokenPipeError, ConnectionResetError):
                return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)

            if parsed.path == "/":
                html = _UI_HTML_PATH.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
                return

            if parsed.path == "/api/state":
                self._send_json(
                    {
                        "settings": ctx.get_settings(),
                        "cache_stats": ctx.read_cache_stats(),
                        "job": ctx.jobs.snapshot(),
                        "report": ctx.read_report(),
                    }
                )
                return

            if parsed.path == "/api/browse":
                req_path = qs.get("path", [None])[0]
                self._send_json(_list_subdirectories(req_path))
                return

            if parsed.path == "/api/audio":
                req_path = qs.get("path", [""])[0]
                self._serve_audio(req_path)
                return

            self._send_json({"error": "Not found"}, status=404)

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            try:
                body = self._read_json()
            except Exception as exc:
                self._send_json({"error": f"Invalid JSON: {exc}"}, status=400)
                return

            if parsed.path == "/api/scan":
                settings = ctx.save_settings(body)
                input_dir = str(settings.get("input_dir", "")).strip()
                if not input_dir:
                    self._send_json({"error": "input_dir is required"}, status=400)
                    return
                if not Path(input_dir).exists():
                    self._send_json({"error": f"Directory not found: {input_dir}"}, status=400)
                    return

                also_cluster = bool(body.get("run_cluster", True))

                def _scan_job(jm: JobManager, cancel_ev: threading.Event) -> None:
                    jm.update(phase="scanning", message="Scanning recordings...")
                    vocal_cfg = VocalConfig(
                        whisper_model=str(settings["whisper_model"]),
                        cluster_threshold=float(settings["vocal_threshold"]),
                    )
                    inst_cfg = InstrumentalConfig(
                        transposition_invariant=bool(settings["transposition_invariant"]),
                        cluster_threshold=float(settings["inst_threshold"]),
                    )

                    def _on_prog(p: ScanProgress) -> None:
                        jm.update(
                            phase="scanning",
                            done=p.done,
                            total=p.total,
                            processed=p.processed,
                            skipped=p.skipped,
                            reused_by_hash=p.reused_by_hash,
                            failed=p.failed,
                            current_file=p.current_file,
                            device_used=p.device_used,
                        )

                    summary = run_scan(
                        input_dir=input_dir,
                        db_path=settings["db_path"],
                        mode=str(settings["mode"]),
                        audio_cfg=AudioConfig(),
                        inst_cfg=inst_cfg,
                        vocal_cfg=vocal_cfg,
                        rescan=bool(settings["rescan"]),
                        offline=bool(settings["offline"]),
                        on_progress=_on_prog,
                        cancel_event=cancel_ev,
                    )

                    err_list = [f"{Path(p).name}: {m}" for p, m in summary.errors[:10]]
                    if (
                        summary.failed > 0
                        and summary.processed == 0
                        and summary.skipped == 0
                        and summary.reused_by_hash == 0
                    ):
                        jm.update(
                            state="error",
                            phase="error",
                            message="Scan failed for all files.",
                            errors=err_list,
                            finished_at=time.time(),
                        )
                        return

                    if also_cluster and not summary.cancelled:
                        jm.update(phase="clustering", message="Clustering recordings...")
                        run_cluster(
                            db_path=settings["db_path"],
                            out_path=settings["report_path"],
                            inst_cfg=inst_cfg,
                            vocal_cfg=vocal_cfg,
                            cluster_cfg=ClusterConfig(),
                            melody_only=bool(settings["melody_only"]),
                        )

                    msg = "Cancelled" if summary.cancelled else "Done"
                    jm.update(
                        state="done",
                        phase="done",
                        done=summary.total if not summary.cancelled else jm.snapshot()["done"],
                        total=summary.total,
                        processed=summary.processed,
                        skipped=summary.skipped,
                        reused_by_hash=summary.reused_by_hash,
                        failed=summary.failed,
                        device_used=summary.device_used,
                        errors=err_list,
                        message=msg,
                        finished_at=time.time(),
                    )

                if not ctx.jobs.start(_scan_job):
                    self._send_json({"error": "Another job is already running"}, status=409)
                    return
                self._send_json({"job": ctx.jobs.snapshot()}, status=202)
                return

            if parsed.path == "/api/cancel":
                ctx.jobs.cancel()
                self._send_json({"ok": True})
                return

            if parsed.path == "/api/cluster":
                if ctx.jobs.is_running():
                    self._send_json({"error": "Another job is already running"}, status=409)
                    return
                settings = ctx.save_settings(body)
                inst_cfg = InstrumentalConfig(
                    transposition_invariant=bool(settings["transposition_invariant"]),
                    cluster_threshold=float(settings["inst_threshold"]),
                )
                vocal_cfg = VocalConfig(
                    cluster_threshold=float(settings["vocal_threshold"]),
                )
                report = run_cluster(
                    db_path=settings["db_path"],
                    out_path=settings["report_path"],
                    inst_cfg=inst_cfg,
                    vocal_cfg=vocal_cfg,
                    cluster_cfg=ClusterConfig(),
                    melody_only=bool(settings["melody_only"]),
                )
                self._send_json({"report": report, "cache_stats": ctx.read_cache_stats()})
                return

            if parsed.path == "/api/export":
                settings = ctx.save_settings(body)
                report = ctx.read_report()
                if report is None:
                    self._send_json({"error": "No cluster report found yet"}, status=400)
                    return
                out_dir = str(settings.get("output_dir", "")).strip()
                if not out_dir:
                    self._send_json({"error": "output_dir is required"}, status=400)
                    return
                res = export_clusters(
                    report,
                    Path(out_dir),
                    action=str(settings.get("action", "symlink")),
                    clean=bool(settings.get("clean", True)),
                )
                self._send_json({"result": res, "output_dir": str(Path(out_dir).resolve())})
                return

            if parsed.path == "/api/clusters/rename":
                report = ctx.read_report()
                if report is None:
                    self._send_json({"error": "No cluster report found"}, status=400)
                    return
                cid = str(body.get("cluster_id", ""))
                new_name = str(body.get("name", ""))
                try:
                    updated = rename_cluster(report, cid, new_name)
                except KeyError as exc:
                    self._send_json({"error": str(exc)}, status=404)
                    return
                db_path = Path(ctx.get_settings()["db_path"])
                if db_path.exists():
                    try:
                        with FeatureCache(db_path) as cache:
                            if cache.get_group(cid) is not None:
                                cache.rename_group(cid, new_name)
                    except Exception:
                        pass
                ctx.write_report(updated)
                self._send_json({"report": updated})
                return

            if parsed.path == "/api/clusters/merge":
                report = ctx.read_report()
                if report is None:
                    self._send_json({"error": "No cluster report found"}, status=400)
                    return
                source_id = str(body.get("source_id", ""))
                target_id = str(body.get("target_id", ""))
                try:
                    updated = merge_clusters(report, source_id, target_id)
                except (KeyError, ValueError) as exc:
                    self._send_json({"error": str(exc)}, status=400)
                    return
                db_path = Path(ctx.get_settings()["db_path"])
                if db_path.exists():
                    try:
                        with FeatureCache(db_path) as cache:
                            if (
                                cache.get_group(source_id) is not None
                                and cache.get_group(target_id) is not None
                            ):
                                cache.merge_groups(source_id, target_id)
                    except Exception:
                        pass
                ctx.write_report(updated)
                self._send_json({"report": updated})
                return

            if parsed.path == "/api/clusters/move-file":
                report = ctx.read_report()
                if report is None:
                    self._send_json({"error": "No cluster report found"}, status=400)
                    return
                file_path = str(body.get("file_path", ""))
                target_id = str(body.get("target_id", ""))
                try:
                    updated = move_file_to_cluster(report, file_path, target_id)
                except KeyError as exc:
                    self._send_json({"error": str(exc)}, status=404)
                    return
                db_path = Path(ctx.get_settings()["db_path"])
                if db_path.exists():
                    try:
                        with FeatureCache(db_path) as cache:
                            gid = None if target_id.startswith("unclustered_") else target_id
                            cache.set_recording_group(file_path, gid, source="manual")
                    except Exception:
                        pass
                ctx.write_report(updated)
                self._send_json({"report": updated})
                return

            self._send_json({"error": "Not found"}, status=404)

    return RecordingClassifierHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    db_path: str | Path = "recordings_cache.db",
    report_path: str | Path = "clusters.json",
    state_file: str | Path = _STATE_FILE_DEFAULT,
) -> ThreadingHTTPServer:
    """Create a configured ThreadingHTTPServer for the local Web UI."""
    ctx = UIContext(db_path=db_path, report_path=report_path, state_file=state_file)
    handler_cls = _make_handler(ctx)
    return ThreadingHTTPServer((host, int(port)), handler_cls)
