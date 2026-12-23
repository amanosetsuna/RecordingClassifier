"""Command-line interface for RecordingClassifier."""

from __future__ import annotations

import argparse
import json
import webbrowser
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from recording_classifier.cache import FeatureCache
from recording_classifier.cluster import export_clusters
from recording_classifier.config import (
    AudioConfig,
    ClusterConfig,
    InstrumentalConfig,
    VocalConfig,
)
from recording_classifier.lookup import (
    prepare_group_lookup,
    search_lyrics_online,
    search_melody_online,
)
from recording_classifier.melody_synth import synth_melody_file, synth_melody_for_group
from recording_classifier.organize import (
    apply_moves,
    plan_moves,
    undo_last_move,
)
from recording_classifier.pipeline import (
    ScanProgress,
    apply_merge_suggestions,
    find_cross_modal_suggestions,
    run_cluster,
    run_scan,
)

console = Console()


def _run_scan(args: argparse.Namespace) -> int:
    input_dir = Path(args.input_dir)
    audio_cfg = AudioConfig(
        trim_top_db=args.trim_top_db,
        min_active_sec=args.min_active_sec,
    )
    inst_cfg = InstrumentalConfig()
    vocal_cfg = VocalConfig(
        whisper_model=args.whisper_model,
        whisper_device=args.device,
        whisper_compute_type=args.compute_type,
        vocal_min_units_per_min=args.vocal_min_units_per_min,
    )

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Scanning recordings...", total=1)

        def _on_progress(p: ScanProgress) -> None:
            progress.update(task, total=max(1, p.total), completed=p.done)

        def _on_device(device_used: str) -> None:
            console.print(f"[dim]Vocal transcription device: {device_used}[/dim]")

        def _on_error(path: Path, exc: Exception) -> None:
            console.print(f"[red]Error processing {path}:[/red] {exc}")

        summary = run_scan(
            input_dir=input_dir,
            db_path=args.db,
            mode=args.mode,
            audio_cfg=audio_cfg,
            inst_cfg=inst_cfg,
            vocal_cfg=vocal_cfg,
            rescan=args.rescan,
            on_progress=_on_progress,
            on_device=_on_device,
            on_error=_on_error,
        )

    if summary.total == 0:
        console.print(f"[yellow]No supported audio files found under:[/yellow] {input_dir}")
        return 0

    console.print(
        f"[green]Scan complete.[/green] processed={summary.processed}, "
        f"skipped={summary.skipped}, reused_by_hash={summary.reused_by_hash}, "
        f"failed={summary.failed} | cache={summary.cache_stats}"
    )
    if (
        summary.failed > 0
        and summary.processed == 0
        and summary.skipped == 0
        and summary.reused_by_hash == 0
    ):
        return 2
    return 0 if summary.failed == 0 else 1


def _print_cluster_summary(report: dict) -> None:
    summary = report["summary"]
    table = Table(title="Clustering Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Total recordings", str(summary["total_recordings"]))
    table.add_row("Vocal recordings", str(summary["vocal_recordings"]))
    table.add_row("Vocal clusters", str(summary["vocal_clusters"]))
    table.add_row("Vocal unclustered", str(summary["vocal_unclustered"]))
    table.add_row("Instrumental recordings", str(summary["instrumental_recordings"]))
    table.add_row("Instrumental clusters", str(summary["instrumental_clusters"]))
    table.add_row("Instrumental unclustered", str(summary["instrumental_unclustered"]))
    table.add_row("Too short", str(summary["too_short_recordings"]))
    console.print(table)

    clusters = report.get("clusters", [])
    if clusters:
        ctable = Table(title="Top Clusters (up to 15)")
        ctable.add_column("Cluster ID", style="green")
        ctable.add_column("Modality")
        ctable.add_column("Size", justify="right")
        ctable.add_column("Avg Dur (s)", justify="right")
        ctable.add_column("Preview")
        for c in clusters[:15]:
            preview = c.get("name") or c["preview_lyrics"] or c["files"][0]["filename"]
            ctable.add_row(
                c["id"],
                c["modality"],
                str(c["size"]),
                f"{c['avg_duration_sec']:.1f}",
                preview[:60],
            )
        console.print(ctable)


def _run_cluster(args: argparse.Namespace) -> int:
    inst_cfg = InstrumentalConfig(
        top_k_candidates=args.top_k,
        transposition_invariant=not args.no_transposition_invariant,
        cluster_threshold=args.inst_threshold,
    )
    vocal_cfg = VocalConfig(cluster_threshold=args.vocal_threshold)
    cluster_cfg = ClusterConfig(resolution=args.resolution)

    report = run_cluster(
        db_path=args.db,
        out_path=args.out,
        inst_cfg=inst_cfg,
        vocal_cfg=vocal_cfg,
        cluster_cfg=cluster_cfg,
        melody_only=args.melody_only,
        reset=getattr(args, "reset", False),
    )
    _print_cluster_summary(report)
    console.print(f"[green]Report written to:[/green] {args.out}")
    return 0


def _run_export(args: argparse.Namespace) -> int:
    report_path = Path(args.clusters_json)
    if not report_path.exists():
        console.print(f"[red]Cluster report not found:[/red] {report_path}")
        return 1

    report = json.loads(report_path.read_text(encoding="utf-8"))
    result = export_clusters(
        report,
        Path(args.output_dir),
        action=args.action,
        clean=not getattr(args, "no_clean", False),
    )
    console.print(
        f"[green]Export complete.[/green] action={args.action}, "
        f"exported={result['exported']}, missing={result['missing']}, "
        f"output_dir={args.output_dir}"
    )
    return 0


def _run_pipeline(args: argparse.Namespace) -> int:
    rc = _run_scan(args)
    if rc == 2:
        console.print(
            "[red]Scan failed for all files; aborting before clustering/export.[/red]"
        )
        return 1
    if rc != 0:
        console.print("[yellow]Continuing to clustering despite scan errors.[/yellow]")
    rc = _run_cluster(args)
    if rc != 0:
        return rc
    if args.export_dir:
        export_args = argparse.Namespace(
            clusters_json=args.out,
            output_dir=args.export_dir,
            action=args.action,
            no_clean=args.no_clean,
        )
        return _run_export(export_args)
    return 0


def _run_status(args: argparse.Namespace) -> int:
    db_path = Path(args.db)
    if not db_path.exists():
        console.print(f"[yellow]Cache database does not exist yet:[/yellow] {db_path}")
        return 0
    with FeatureCache(db_path) as cache:
        stats = cache.stats()
    table = Table(title=f"Cache Status ({db_path})")
    table.add_column("Modality", style="cyan")
    table.add_column("Count", justify="right")
    for key in ("total", "vocal", "instrumental", "too_short"):
        table.add_row(key, str(stats.get(key, 0)))
    console.print(table)
    return 0


def _run_organize(args: argparse.Namespace) -> int:
    root_dir = Path(args.root_dir)
    target_dir = Path(args.target_dir) if args.target_dir else None
    if args.dry_run:
        plan = plan_moves(
            args.db,
            root_dir,
            target_dir=target_dir,
            include_unclustered=args.include_unclustered,
            use_category_dirs=args.by_category,
        )
        console.print(
            f"[cyan]Dry run:[/cyan] {len(plan)} file(s) would be moved from {root_dir} "
            f"to {target_dir or root_dir}"
        )
        for item in plan[:20]:
            console.print(f"  {item.src_path.name} -> {item.group_folder}/{item.dst_path.name}")
        if len(plan) > 20:
            console.print(f"  ... and {len(plan) - 20} more")
        return 0

    result = apply_moves(
        args.db,
        root_dir,
        target_dir=target_dir,
        include_unclustered=args.include_unclustered,
        use_category_dirs=args.by_category,
    )
    if result["batch_id"] is None:
        console.print("[yellow]No files needed moving.[/yellow]")
        return 0
    console.print(
        f"[green]Organized.[/green] moved={result['moved']}, "
        f"batch_id={result['batch_id']}, root_dir={result['root_dir']}"
    )
    return 0


def _run_undo(args: argparse.Namespace) -> int:
    result = undo_last_move(args.db)
    if result["batch_id"] is None:
        console.print("[yellow]No active move batches to undo.[/yellow]")
        return 0
    console.print(
        f"[green]Undone batch #{result['batch_id']}.[/green] "
        f"restored={result['restored']}, missing={result['missing']}"
    )
    return 0


def _run_lookup(args: argparse.Namespace) -> int:
    q = prepare_group_lookup(args.db, args.group_id)
    console.print(f"[cyan]Kind:[/cyan] {q.kind}")
    console.print(f"[cyan]Desensitized query:[/cyan] {q.query_text}")
    console.print(f"[dim]{q.detail}[/dim]")
    if q.preview_url:
        console.print(f"[dim]Musipedia URL: {q.preview_url}[/dim]")

    if not args.send:
        console.print("[yellow]Dry preview only (no network request sent). Pass --send to query online.[/yellow]")
        return 0

    if q.kind == "melody":
        console.print(
            "[yellow]Direct online melody contour lookup is currently paused.[/yellow] "
            f"Use 'recording-classifier synth-melody --groups {args.group_id}' "
            "or the Desktop GUI 'Synth Melody...' button instead."
        )
        return 0

    cands = search_lyrics_online(q.query_text)

    if not cands:
        console.print("[yellow]No online matches found.[/yellow]")
        return 0

    for idx, c in enumerate(cands, start=1):
        label = f"{c.title} - {c.artist}" if c.artist else c.title
        console.print(f"  {idx}. [{c.source}] {label}")
    return 0


def _run_synth_melody(args: argparse.Namespace) -> int:
    out_dir = Path(args.out_dir)
    snap = not args.no_snap_semitones
    norm_dyn = not args.no_normalize_dynamics
    if args.file:
        src = Path(args.file)
        out_wav = out_dir / f"{src.stem}_synth.wav"
        meta = synth_melody_file(
            src,
            out_wav,
            duration_sec=args.duration,
            start_sec=args.start,
            snap_semitones=snap,
            normalize_dynamics=norm_dyn,
        )
        console.print(
            f"[green]Synthesized:[/green] {out_wav} "
            f"(start={meta['start_sec']}s, dur={meta['duration_sec']}s, voiced={meta['voiced_ratio']})"
        )
        return 0

    group_ids: list[str] = list(args.groups or [])
    if not group_ids:
        with FeatureCache(args.db) as cache:
            groups = cache.list_groups()
            ranked = sorted(
                ((len(cache.load_by_group(g.id)), g.id) for g in groups),
                reverse=True,
            )
        group_ids = [gid for cnt, gid in ranked[:5] if cnt > 0]

    if not group_ids:
        console.print("[yellow]No groups found to synthesize.[/yellow]")
        return 0

    for gid in group_ids:
        try:
            out_wav, meta = synth_melody_for_group(
                args.db,
                gid,
                out_dir,
                duration_sec=args.duration,
                start_sec=args.start,
                snap_semitones=snap,
                normalize_dynamics=norm_dyn,
            )
            console.print(
                f"[green]Synthesized:[/green] {out_wav} "
                f"(src={meta['source_file']}, start={meta['start_sec']}s, "
                f"dur={meta['duration_sec']}s, voiced={meta['voiced_ratio']})"
            )
        except Exception as exc:
            console.print(f"[red]Failed for {gid}:[/red] {exc}")
    return 0


def _run_suggest_merges(args: argparse.Namespace) -> int:
    inst_cfg = InstrumentalConfig(
        transposition_invariant=not args.no_transposition_invariant,
    )
    suggestions = find_cross_modal_suggestions(
        db_path=args.db,
        inst_cfg=inst_cfg,
        threshold=args.threshold,
        include_unclustered=not args.no_unclustered,
    )
    if not suggestions:
        console.print("[yellow]No cross-modal merge suggestions found.[/yellow]")
        return 0

    table = Table(title="Cross-Modal Melody Merge Suggestions")
    table.add_column("#", justify="right")
    table.add_column("Type")
    table.add_column("Source", style="cyan")
    table.add_column("Target", style="green")
    table.add_column("Sim (top/med/max)", justify="right")
    table.add_column("Avg Dur (s)", justify="right")
    for idx, s in enumerate(suggestions, start=1):
        table.add_row(
            str(idx),
            s.kind,
            f"{s.source_label} ({s.source_size})",
            f"{s.target_label} ({s.target_size})",
            f"{s.similarity:.3f} / {s.median_similarity:.3f} / {s.max_similarity:.3f}",
            f"{s.source_avg_dur:.1f} → {s.target_avg_dur:.1f}",
        )
    console.print(table)

    if not args.apply:
        console.print("[yellow]Preview only (no changes made). Pass --apply to merge.[/yellow]")
        return 0

    res = apply_merge_suggestions(args.db, suggestions, out_path=args.out)
    console.print(
        f"[green]Applied.[/green] merged_groups={res['merged_groups']}, "
        f"moved_files={res['moved_files']}"
    )
    return 0


def _run_gui(args: argparse.Namespace) -> int:
    from recording_classifier.gui.app import launch_gui

    return launch_gui(db_path=args.db, report_path=args.out)


def _run_ui(args: argparse.Namespace) -> int:
    from recording_classifier.web.server import create_server

    server = create_server(
        host=args.host,
        port=args.port,
        db_path=args.db,
        report_path=args.out,
    )
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}"
    console.print(f"[green]RecordingClassifier Web UI running at:[/green] {url}")
    console.print("[dim]Press Ctrl+C to stop.[/dim]")
    if not args.no_open:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        console.print("\n[dim]Shutting down Web UI...[/dim]")
    finally:
        server.server_close()
    return 0


def _add_scan_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input_dir", help="Directory containing audio recordings")
    parser.add_argument("--db", default="recordings_cache.db", help="Path to SQLite feature cache")
    parser.add_argument(
        "--mode",
        choices=("auto", "instrumental", "vocal"),
        default="auto",
        help="Modality detection mode (default: auto)",
    )
    parser.add_argument("--whisper-model", default="small", help="faster-whisper model name")
    parser.add_argument(
        "--device",
        default="auto",
        choices=("auto", "cuda", "cpu"),
        help="Inference device for vocal transcription",
    )
    parser.add_argument("--compute-type", default="auto", help="CTranslate2 compute type")
    parser.add_argument("--trim-top-db", type=float, default=30.0, help="Silence trim threshold (dB)")
    parser.add_argument(
        "--min-active-sec", type=float, default=2.0, help="Minimum active audio duration (sec)"
    )
    parser.add_argument(
        "--vocal-min-units-per-min",
        type=float,
        default=25.0,
        help="Threshold (syllables/words per min) to classify a recording as vocal",
    )
    parser.add_argument("--rescan", action="store_true", help="Re-extract even if cached")


def _add_cluster_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--out", default="clusters.json", help="Output cluster report JSON path")
    parser.add_argument(
        "--inst-threshold",
        type=float,
        default=0.30,
        help="Similarity threshold for instrumental clustering",
    )
    parser.add_argument(
        "--vocal-threshold",
        type=float,
        default=0.32,
        help="Similarity threshold for vocal lyric clustering",
    )
    parser.add_argument(
        "--top-k", type=int, default=60, help="Top-K coarse candidates per instrumental recording"
    )
    parser.add_argument(
        "--no-transposition-invariant",
        action="store_true",
        help="Disable 12-semitone cyclic shift matching for instrumental recordings",
    )
    parser.add_argument(
        "--resolution", type=float, default=1.0, help="Louvain clustering resolution parameter"
    )
    parser.add_argument(
        "--melody-only",
        action="store_true",
        help="Cluster all cached non-short recordings using melody features only",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear all persistent groups and re-cluster globally",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="recording-classifier",
        description="Unsupervised local clustering tool for vocal and instrumental practice recordings.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Scan audio files and cache extracted features")
    _add_scan_args(p_scan)
    p_scan.set_defaults(func=_run_scan)

    p_cluster = sub.add_parser("cluster", help="Cluster cached recordings into song groups")
    p_cluster.add_argument("--db", default="recordings_cache.db", help="Path to SQLite feature cache")
    _add_cluster_args(p_cluster)
    p_cluster.set_defaults(func=_run_cluster)

    p_export = sub.add_parser("export", help="Export clustered recordings to directories or manifest")
    p_export.add_argument("clusters_json", help="Path to clusters.json report")
    p_export.add_argument("output_dir", help="Target directory for exported groups")
    p_export.add_argument(
        "--action",
        choices=("symlink", "copy", "manifest"),
        default="symlink",
        help="Export mode (default: symlink)",
    )
    p_export.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not clean previous managed cluster directories before exporting",
    )
    p_export.set_defaults(func=_run_export)

    p_run = sub.add_parser("run", help="Run scan, cluster, and optional export end-to-end")
    _add_scan_args(p_run)
    _add_cluster_args(p_run)
    p_run.add_argument("--export-dir", default=None, help="Optional directory to export clusters")
    p_run.add_argument(
        "--action",
        choices=("symlink", "copy", "manifest"),
        default="symlink",
        help="Export mode when --export-dir is specified",
    )
    p_run.add_argument(
        "--no-clean",
        action="store_true",
        help="Do not clean previous managed cluster directories before exporting",
    )
    p_run.set_defaults(func=_run_pipeline)

    p_status = sub.add_parser("status", help="Show summary of cached recordings")
    p_status.add_argument("--db", default="recordings_cache.db", help="Path to SQLite feature cache")
    p_status.set_defaults(func=_run_status)

    p_organize = sub.add_parser(
        "organize",
        help="Move recordings into group subfolders (in-place or --target-dir, undoable)",
    )
    p_organize.add_argument("root_dir", help="Source recordings folder containing grouped files")
    p_organize.add_argument(
        "--target-dir",
        default=None,
        help="Optional destination folder (keeps source folder and unrelated files untouched)",
    )
    p_organize.add_argument("--db", default="recordings_cache.db", help="Path to SQLite feature cache")
    p_organize.add_argument(
        "--include-unclustered",
        action="store_true",
        help="Also move unclustered files into unclustered_* subfolders",
    )
    p_organize.add_argument(
        "--by-category",
        action="store_true",
        help="Organize into category folders (respecting per-category custom target dirs)",
    )
    p_organize.add_argument("--dry-run", action="store_true", help="Preview moves without executing")
    p_organize.set_defaults(func=_run_organize)

    p_undo = sub.add_parser("undo", help="Undo the most recent in-place organize move batch")
    p_undo.add_argument("--db", default="recordings_cache.db", help="Path to SQLite feature cache")
    p_undo.set_defaults(func=_run_undo)

    p_lookup = sub.add_parser(
        "lookup", help="Preview or send a desensitized online title lookup for one group"
    )
    p_lookup.add_argument("group_id", help="Group ID (e.g. vocal_001 or instrumental_001)")
    p_lookup.add_argument("--db", default="recordings_cache.db", help="Path to SQLite feature cache")
    p_lookup.add_argument("--keywords", default="", help="Optional keywords for melody contour lookup")
    p_lookup.add_argument(
        "--send", action="store_true", help="Actually send the desensitized query online"
    )
    p_lookup.set_defaults(func=_run_lookup)

    p_synth = sub.add_parser(
        "synth-melody",
        help="Synthesize desensitized f0+RMS melody WAV clips for recognition testing",
    )
    p_synth.add_argument("--db", default="recordings_cache.db", help="Path to SQLite feature cache")
    p_synth.add_argument(
        "--groups", nargs="+", default=None, help="Group IDs to synthesize (default: top 5)"
    )
    p_synth.add_argument("--file", default=None, help="Synthesize directly from one audio file")
    p_synth.add_argument("--out-dir", default="synth_samples", help="Output folder for WAV clips")
    p_synth.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional clip duration in seconds (default: full track)",
    )
    p_synth.add_argument("--start", type=float, default=None, help="Optional start time in seconds")
    p_synth.add_argument(
        "--no-snap-semitones",
        action="store_true",
        help="Disable semitone pitch snapping",
    )
    p_synth.add_argument(
        "--no-normalize-dynamics",
        action="store_true",
        help="Disable local dynamic-range leveling for soft passages",
    )
    p_synth.set_defaults(func=_run_synth_melody)

    p_suggest = sub.add_parser(
        "suggest-merges",
        help="Suggest merging instrumental groups/files into matching vocal groups via melody",
    )
    p_suggest.add_argument("--db", default="recordings_cache.db", help="Path to SQLite feature cache")
    p_suggest.add_argument("--out", default="clusters.json", help="Path to cluster report JSON")
    p_suggest.add_argument("--threshold", type=float, default=0.35, help="Minimum melody similarity")
    p_suggest.add_argument(
        "--no-unclustered",
        action="store_true",
        help="Only compare instrumental groups (skip unclustered files)",
    )
    p_suggest.add_argument(
        "--no-transposition-invariant",
        action="store_true",
        help="Disable 12-semitone shift search",
    )
    p_suggest.add_argument(
        "--apply",
        action="store_true",
        help="Apply the suggested merges (default is read-only preview)",
    )
    p_suggest.set_defaults(func=_run_suggest_merges)

    p_gui = sub.add_parser("gui", help="Launch the native desktop window GUI (PySide6)")
    p_gui.add_argument("--db", default="recordings_cache.db", help="Path to SQLite feature cache")
    p_gui.add_argument("--out", default="clusters.json", help="Path to cluster report JSON")
    p_gui.set_defaults(func=_run_gui)

    p_ui = sub.add_parser("ui", help="Launch the local browser-based Web UI")
    p_ui.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_ui.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_ui.add_argument("--db", default="recordings_cache.db", help="Path to SQLite feature cache")
    p_ui.add_argument("--out", default="clusters.json", help="Path to cluster report JSON")
    p_ui.add_argument("--no-open", action="store_true", help="Do not open the browser automatically")
    p_ui.set_defaults(func=_run_ui)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
