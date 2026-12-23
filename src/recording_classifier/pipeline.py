"""Reusable scan, persistent incremental grouping, and clustering pipeline."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from recording_classifier.audio import (
    compute_file_hash,
    discover_audio_files,
    load_audio,
    preprocess_audio,
)
from recording_classifier.cache import FeatureCache, ORIGINAL_LOCATION_GROUP_ID, RecordingRecord
from recording_classifier.cluster import cluster_from_edges
from recording_classifier.config import (
    AudioConfig,
    ClusterConfig,
    InstrumentalConfig,
    VocalConfig,
)
from recording_classifier.instrumental import (
    build_instrumental_similarity_edges,
    compute_best_pair_similarity,
    extract_instrumental_features,
    shift_coarse_descriptor,
)
from recording_classifier.speech import classify_vocal_content
from recording_classifier.vocal import (
    VocalTranscriber,
    _token_ngrams,
    build_vocal_similarity_edges,
)


@dataclass(slots=True)
class ScanProgress:
    total: int = 0
    done: int = 0
    processed: int = 0
    skipped: int = 0
    reused_by_hash: int = 0
    failed: int = 0
    current_file: str = ""
    device_used: str | None = None
    cancelled: bool = False


@dataclass(slots=True)
class ScanSummary:
    total: int = 0
    processed: int = 0
    skipped: int = 0
    reused_by_hash: int = 0
    failed: int = 0
    device_used: str | None = None
    cancelled: bool = False
    cache_stats: dict[str, int] = field(default_factory=dict)
    errors: list[tuple[str, str]] = field(default_factory=list)


def _format_record_entry(
    rec: RecordingRecord,
    auto_group_labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    auto_gid = rec.auto_group_id or ""
    auto_lbl = ""
    if auto_gid:
        auto_lbl = (auto_group_labels or {}).get(auto_gid, auto_gid)
    return {
        "path": rec.path,
        "original_path": rec.original_path or rec.path,
        "auto_classified_path": rec.auto_classified_path,
        "auto_group_id": auto_gid,
        "auto_group_label": auto_lbl,
        "filename": Path(rec.path).name,
        "original_duration_sec": round(rec.original_duration, 2),
        "active_duration_sec": round(rec.active_duration, 2),
        "modality_score": round(rec.modality_score, 2),
        "assignment_source": rec.assignment_source,
    }


def _select_representatives(
    records: list[RecordingRecord], max_reps: int = 6
) -> list[RecordingRecord]:
    if len(records) <= max_reps:
        return list(records)
    sorted_recs = sorted(records, key=lambda r: r.active_duration)
    indices = [
        int(round(k * (len(sorted_recs) - 1) / (max_reps - 1)))
        for k in range(max_reps)
    ]
    return [sorted_recs[i] for i in indices]


def build_report_from_db(
    db_path: str | Path = "recordings_cache.db",
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build the standard JSON cluster report from persistent SQLite group state."""
    with FeatureCache(db_path) as cache:
        categories = cache.list_categories()
        groups = cache.list_groups()
        records = cache.load_all()

    cat_map = {c.id: c for c in categories}
    group_map = {g.id: g for g in groups}
    auto_group_labels: dict[str, str] = {}
    for gid, g in group_map.items():
        cat = cat_map.get(g.category_id or g.modality) or cat_map.get(g.modality)
        cat_name = cat.name if cat is not None else g.modality
        g_label = g.name or gid
        auto_group_labels[gid] = f"[{cat_name}] {g_label}"
    members_by_group: dict[str, list[RecordingRecord]] = {g.id: [] for g in groups}
    unclustered_vocal: list[RecordingRecord] = []
    unclustered_inst: list[RecordingRecord] = []
    too_short: list[RecordingRecord] = []

    for rec in records:
        if rec.modality == "too_short":
            too_short.append(rec)
        elif rec.group_id and rec.group_id in group_map:
            members_by_group[rec.group_id].append(rec)
        elif rec.modality == "vocal":
            unclustered_vocal.append(rec)
        else:
            unclustered_inst.append(rec)

    clusters_out: list[dict[str, Any]] = []
    vocal_cluster_count = 0
    inst_cluster_count = 0
    vocal_in_clusters = 0
    inst_in_clusters = 0

    for gid, g in group_map.items():
        members = members_by_group.get(gid, [])
        if not members:
            continue
        if g.modality == "vocal":
            vocal_cluster_count += 1
            vocal_in_clusters += len(members)
        else:
            inst_cluster_count += 1
            inst_in_clusters += len(members)

        preview = ""
        for m in members:
            txt = (m.transcript or "").strip()
            if txt:
                preview = txt[:80] + ("..." if len(txt) > 80 else "")
                break

        cat = cat_map.get(g.category_id or g.modality) or cat_map.get(g.modality)
        cat_id = cat.id if cat is not None else g.modality
        cat_name = cat.name if cat is not None else g.modality

        avg_dur = sum(m.active_duration for m in members) / len(members)
        entry: dict[str, Any] = {
            "id": g.id,
            "modality": g.modality,
            "category_id": cat_id,
            "category_name": cat_name,
            "size": len(members),
            "avg_duration_sec": round(avg_dur, 2),
            "preview_lyrics": preview,
            "files": [_format_record_entry(m, auto_group_labels) for m in members],
        }
        if g.name:
            entry["name"] = g.name
        clusters_out.append(entry)

    # Display largest clusters first while keeping each cluster's permanent ID/name.
    clusters_out.sort(key=lambda c: (-c["size"], c["id"]))

    report = {
        "categories": [
            {
                "id": c.id,
                "name": c.name,
                "strategy": c.strategy,
                "target_dir": c.target_dir,
                "is_builtin": c.is_builtin,
            }
            for c in categories
        ],
        "summary": {
            "total_recordings": (
                vocal_in_clusters
                + len(unclustered_vocal)
                + inst_in_clusters
                + len(unclustered_inst)
                + len(too_short)
            ),
            "vocal_recordings": vocal_in_clusters + len(unclustered_vocal),
            "vocal_clusters": vocal_cluster_count,
            "vocal_unclustered": len(unclustered_vocal),
            "instrumental_recordings": inst_in_clusters + len(unclustered_inst),
            "instrumental_clusters": inst_cluster_count,
            "instrumental_unclustered": len(unclustered_inst),
            "too_short_recordings": len(too_short),
        },
        "clusters": clusters_out,
        "unclustered": {
            "vocal": [_format_record_entry(r, auto_group_labels) for r in unclustered_vocal],
            "instrumental": [_format_record_entry(r, auto_group_labels) for r in unclustered_inst],
            "too_short": [_format_record_entry(r, auto_group_labels) for r in too_short],
        },
    }

    if out_path is not None:
        out_file = Path(out_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return report


def run_scan(
    input_dir: str | Path,
    db_path: str | Path = "recordings_cache.db",
    mode: str = "auto",
    audio_cfg: AudioConfig | None = None,
    inst_cfg: InstrumentalConfig | None = None,
    vocal_cfg: VocalConfig | None = None,
    rescan: bool = False,
    offline: bool = False,
    on_progress: Callable[[ScanProgress], None] | None = None,
    on_device: Callable[[str], None] | None = None,
    on_error: Callable[[Path, Exception], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> ScanSummary:
    """Scan audio files under `input_dir`, updating the SQLite feature cache."""
    audio_cfg = audio_cfg or AudioConfig()
    inst_cfg = inst_cfg or InstrumentalConfig()
    vocal_cfg = vocal_cfg or VocalConfig()

    files = discover_audio_files(Path(input_dir))
    summary = ScanSummary(total=len(files))
    if not files:
        with FeatureCache(db_path) as cache:
            summary.cache_stats = cache.stats()
        if on_progress:
            on_progress(ScanProgress(total=0, done=0))
        return summary

    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    transcriber = VocalTranscriber(vocal_cfg)
    announced_device = False

    def _emit_progress(current_file: str, done_count: int) -> None:
        if on_progress:
            on_progress(
                ScanProgress(
                    total=summary.total,
                    done=done_count,
                    processed=summary.processed,
                    skipped=summary.skipped,
                    reused_by_hash=summary.reused_by_hash,
                    failed=summary.failed,
                    current_file=current_file,
                    device_used=summary.device_used,
                    cancelled=summary.cancelled,
                )
            )

    try:
        with FeatureCache(db_path) as cache:
            done_count = 0
            for path in files:
                if cancel_event is not None and cancel_event.is_set():
                    summary.cancelled = True
                    _emit_progress(path.name, done_count)
                    break

                _emit_progress(path.name, done_count)
                try:
                    stat = path.stat()
                    file_hash = compute_file_hash(path)

                    if not rescan and cache.is_up_to_date(path, file_hash):
                        summary.skipped += 1
                        done_count += 1
                        _emit_progress(path.name, done_count)
                        continue

                    if not rescan:
                        existing = cache.find_by_hash(file_hash)
                        if existing is not None:
                            reused_rec = RecordingRecord(
                                path=str(path),
                                file_hash=file_hash,
                                size_bytes=stat.st_size,
                                mtime=stat.st_mtime,
                                original_duration=existing.original_duration,
                                active_duration=existing.active_duration,
                                modality=existing.modality,
                                modality_score=existing.modality_score,
                                transcript=existing.transcript,
                                normalized_lyrics=existing.normalized_lyrics,
                                chroma_events=existing.chroma_events,
                                coarse_vec=existing.coarse_vec,
                                updated_at=time.time(),
                                group_id=existing.group_id,
                                assignment_source=existing.assignment_source,
                                speech_type=existing.speech_type,
                            )
                            cache.upsert(reused_rec)
                            if (
                                existing.path != str(path)
                                and not Path(existing.path).exists()
                            ):
                                cache.delete(existing.path)
                            summary.reused_by_hash += 1
                            done_count += 1
                            _emit_progress(path.name, done_count)
                            continue

                    prev_rec = cache.get(path)
                    y = load_audio(path, target_sr=audio_cfg.sample_rate)
                    y_active, orig_dur, active_dur = preprocess_audio(
                        y, audio_cfg.sample_rate, audio_cfg
                    )

                    if active_dur < audio_cfg.min_active_sec:
                        rec = RecordingRecord(
                            path=str(path),
                            file_hash=file_hash,
                            size_bytes=stat.st_size,
                            mtime=stat.st_mtime,
                            original_duration=orig_dur,
                            active_duration=active_dur,
                            modality="too_short",
                            modality_score=0.0,
                            transcript="",
                            normalized_lyrics="",
                            chroma_events=np.zeros((0, 12), dtype=np.float32),
                            coarse_vec=np.zeros(300, dtype=np.float32),
                            updated_at=time.time(),
                            group_id=prev_rec.group_id if prev_rec and prev_rec.assignment_source == "manual" else None,
                            assignment_source=prev_rec.assignment_source if prev_rec and prev_rec.assignment_source == "manual" else "auto",
                        )
                        cache.upsert(rec)
                        summary.processed += 1
                        done_count += 1
                        _emit_progress(path.name, done_count)
                        continue

                    vocal_res = transcriber.probe_and_transcribe(
                        y_active, audio_cfg.sample_rate, mode=mode
                    )
                    if not announced_device and transcriber._device_used:
                        summary.device_used = transcriber._device_used
                        announced_device = True
                        if on_device:
                            on_device(transcriber._device_used)

                    # Always cache melody features so melody-only clustering works without re-scanning.
                    events, coarse = extract_instrumental_features(
                        y_active, audio_cfg.sample_rate, inst_cfg
                    )
                    modality = "vocal" if vocal_res.is_vocal else "instrumental"
                    speech_type = ""
                    if modality == "vocal":
                        speech_type = str(
                            classify_vocal_content(
                                y_active,
                                audio_cfg.sample_rate,
                                units_per_min=vocal_res.modality_score,
                                normalized_lyrics=vocal_res.normalized_lyrics,
                            ).get("speech_type", "uncertain")
                        )

                    keep_group = prev_rec is not None and prev_rec.assignment_source == "manual"
                    rec = RecordingRecord(
                        path=str(path),
                        file_hash=file_hash,
                        size_bytes=stat.st_size,
                        mtime=stat.st_mtime,
                        original_duration=orig_dur,
                        active_duration=active_dur,
                        modality=modality,
                        modality_score=vocal_res.modality_score,
                        transcript=vocal_res.raw_transcript,
                        normalized_lyrics=vocal_res.normalized_lyrics,
                        chroma_events=events,
                        coarse_vec=coarse,
                        updated_at=time.time(),
                        group_id=prev_rec.group_id if keep_group else None,
                        assignment_source=prev_rec.assignment_source if keep_group else "auto",
                        speech_type=speech_type,
                    )
                    cache.upsert(rec)
                    summary.processed += 1
                except Exception as exc:
                    summary.failed += 1
                    summary.errors.append((str(path), str(exc)))
                    if on_error:
                        on_error(path, exc)
                finally:
                    done_count += 1
                    _emit_progress(path.name, done_count)

            summary.cache_stats = cache.stats()
    finally:
        if offline:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline

    return summary


def _match_vocals_to_existing(
    ungrouped: list[RecordingRecord],
    grouped_by_id: dict[str, list[RecordingRecord]],
    threshold: float,
) -> tuple[dict[str, str], list[RecordingRecord]]:
    """Assign ungrouped vocal recordings to existing vocal groups when clearly similar."""
    if not ungrouped or not grouped_by_id:
        return {}, ungrouped

    grouped_items: list[tuple[str, RecordingRecord]] = []
    for gid, members in grouped_by_id.items():
        for rec in members:
            if rec.normalized_lyrics.strip():
                grouped_items.append((gid, rec))
    if not grouped_items:
        return {}, ungrouped

    valid_ungrouped = [r for r in ungrouped if r.normalized_lyrics.strip()]
    empty_ungrouped = [r for r in ungrouped if not r.normalized_lyrics.strip()]
    if not valid_ungrouped:
        return {}, ungrouped

    all_texts = [r.normalized_lyrics for r in valid_ungrouped] + [
        r.normalized_lyrics for _, r in grouped_items
    ]
    vec = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 3),
        sublinear_tf=True,
    )
    X = vec.fit_transform(all_texts)
    n_u = len(valid_ungrouped)
    cos_mat = (X[:n_u] @ X[n_u:].T).toarray()
    bg_u = [_token_ngrams(r.normalized_lyrics.split(), n=2) for r in valid_ungrouped]
    bg_g = [_token_ngrams(r.normalized_lyrics.split(), n=2) for _, r in grouped_items]
    pre_thresh = threshold * 0.6

    assigned: dict[str, str] = {}
    still_ungrouped: list[RecordingRecord] = list(empty_ungrouped)

    for i, rec in enumerate(valid_ungrouped):
        scores_by_group: dict[str, list[tuple[float, bool]]] = {}
        row = cos_mat[i]
        for j, (gid, grec) in enumerate(grouped_items):
            cos_sim = float(row[j])
            if cos_sim < pre_thresh:
                continue
            denom = min(len(bg_u[i]), len(bg_g[j])) + 5.0
            overlap = float(len(bg_u[i] & bg_g[j])) / denom if denom > 0 else 0.0
            blended = 0.65 * cos_sim + 0.35 * overlap
            scores_by_group.setdefault(gid, []).append(
                (blended, grec.assignment_source == "manual")
            )

        best_gid: str | None = None
        best_score = -1.0
        for gid, pairs in scores_by_group.items():
            all_sims = sorted((s for s, _m in pairs), reverse=True)
            top_sims = all_sims[:3]
            mean_sim = sum(top_sims) / len(top_sims)
            manual_sims = [s for s, is_m in pairs if is_m]
            manual_best = max(manual_sims) if manual_sims else -1.0
            score = max(mean_sim, manual_best)
            if score >= threshold and score > best_score:
                best_score = score
                best_gid = gid

        if best_gid is not None:
            assigned[rec.path] = best_gid
        else:
            still_ungrouped.append(rec)

    return assigned, still_ungrouped


def _match_instrumentals_to_existing(
    ungrouped: list[RecordingRecord],
    grouped_by_id: dict[str, list[RecordingRecord]],
    inst_cfg: InstrumentalConfig,
) -> tuple[dict[str, str], list[RecordingRecord]]:
    """Assign ungrouped instrumental recordings to existing groups via representatives + manual anchors."""
    if not ungrouped or not grouped_by_id:
        return {}, ungrouped

    reps_by_group: dict[str, list[RecordingRecord]] = {}
    for gid, members in grouped_by_id.items():
        valid = [m for m in members if m.chroma_events.shape[0] > 0 and m.coarse_vec.size == 300]
        if not valid:
            continue
        auto_valid = [m for m in valid if m.assignment_source != "manual"]
        manual_valid = [m for m in valid if m.assignment_source == "manual"]
        chosen: list[RecordingRecord] = []
        seen_paths: set[str] = set()
        for rec in _select_representatives(auto_valid, max_reps=6):
            if rec.path not in seen_paths:
                seen_paths.add(rec.path)
                chosen.append(rec)
        # Always include manually rescued/merged takes as learning anchors (up to 6).
        for rec in _select_representatives(manual_valid, max_reps=6):
            if rec.path not in seen_paths:
                seen_paths.add(rec.path)
                chosen.append(rec)
        if chosen:
            reps_by_group[gid] = chosen
    if not reps_by_group:
        return {}, ungrouped

    rep_flat: list[tuple[str, RecordingRecord]] = [
        (gid, rec) for gid, recs in reps_by_group.items() for rec in recs
    ]
    rep_coarse = np.vstack([r.coarse_vec for _, r in rep_flat]).astype(np.float32)

    assigned: dict[str, str] = {}
    still_ungrouped: list[RecordingRecord] = []
    threshold = inst_cfg.cluster_threshold

    for rec in ungrouped:
        if rec.chroma_events.shape[0] == 0 or rec.coarse_vec.size != 300:
            still_ungrouped.append(rec)
            continue

        # Coarse pre-screen when there are many group representatives.
        if len(rep_flat) > 36:
            shifts = range(12) if inst_cfg.transposition_invariant else (0,)
            best_coarse = np.full(len(rep_flat), -np.inf, dtype=np.float32)
            for s in shifts:
                shifted_q = shift_coarse_descriptor(rec.coarse_vec, s)
                dots = rep_coarse @ shifted_q
                best_coarse = np.maximum(best_coarse, dots)
            cand_indices = np.argsort(best_coarse)[::-1][:36].tolist()
        else:
            cand_indices = list(range(len(rep_flat)))

        scores_by_group: dict[str, list[tuple[float, bool]]] = {}
        for idx in cand_indices:
            gid, rep_rec = rep_flat[idx]
            sim = compute_best_pair_similarity(
                rec.chroma_events,
                rec.coarse_vec,
                rep_rec.chroma_events,
                rep_rec.coarse_vec,
                inst_cfg,
            )
            scores_by_group.setdefault(gid, []).append(
                (sim, rep_rec.assignment_source == "manual")
            )

        best_gid: str | None = None
        best_score = -1.0
        for gid, pairs in scores_by_group.items():
            all_sims = sorted((s for s, _m in pairs), reverse=True)
            top_k = all_sims[:2] if len(reps_by_group[gid]) >= 2 else all_sims[:1]
            mean_sim = sum(top_k) / len(top_k)
            manual_sims = [s for s, is_m in pairs if is_m]
            manual_best = max(manual_sims) if manual_sims else -1.0
            score = max(mean_sim, manual_best)
            if score >= threshold and score > best_score:
                best_score = score
                best_gid = gid

        if best_gid is not None:
            assigned[rec.path] = best_gid
        else:
            still_ungrouped.append(rec)

    return assigned, still_ungrouped


def _cluster_instrumental_records(
    records: list[RecordingRecord],
    inst_cfg: InstrumentalConfig,
    cluster_cfg: ClusterConfig,
) -> tuple[list[list[RecordingRecord]], list[RecordingRecord]]:
    valid = [r for r in records if r.chroma_events.shape[0] > 0 and r.coarse_vec.size == 300]
    invalid = [r for r in records if r.chroma_events.shape[0] == 0 or r.coarse_vec.size != 300]
    if not valid:
        return [], list(records)

    events_list = [r.chroma_events for r in valid]
    coarse_vecs = np.vstack([r.coarse_vec for r in valid]).astype(np.float32)
    edges = build_instrumental_similarity_edges(
        events_list,
        coarse_vecs,
        cfg=inst_cfg,
        threshold=inst_cfg.cluster_threshold,
    )

    def _pair_scorer(u: int, v: int) -> float:
        return compute_best_pair_similarity(
            events_list[u], coarse_vecs[u], events_list[v], coarse_vecs[v], inst_cfg
        )

    c_indices, u_indices = cluster_from_edges(
        len(valid),
        edges,
        resolution=cluster_cfg.resolution,
        min_cluster_size=cluster_cfg.min_cluster_size,
        seed=cluster_cfg.seed,
        merge_threshold=inst_cfg.cluster_threshold * 0.85,
        pair_scorer=_pair_scorer,
        edge_threshold=inst_cfg.cluster_threshold,
    )
    clusters = [[valid[i] for i in idxs] for idxs in c_indices]
    unclustered = [valid[i] for i in u_indices] + invalid
    return clusters, unclustered


def _cluster_vocal_records(
    records: list[RecordingRecord],
    vocal_cfg: VocalConfig,
    cluster_cfg: ClusterConfig,
) -> tuple[list[list[RecordingRecord]], list[RecordingRecord]]:
    if not records:
        return [], []
    lyrics_list = [r.normalized_lyrics for r in records]
    edges = build_vocal_similarity_edges(
        lyrics_list, threshold=vocal_cfg.cluster_threshold
    )
    c_indices, u_indices = cluster_from_edges(
        len(records),
        edges,
        resolution=cluster_cfg.resolution,
        min_cluster_size=cluster_cfg.min_cluster_size,
        seed=cluster_cfg.seed,
        merge_threshold=vocal_cfg.cluster_threshold * 0.85,
    )
    clusters = [[records[i] for i in idxs] for idxs in c_indices]
    unclustered = [records[i] for i in u_indices]
    return clusters, unclustered


def run_incremental_group(
    db_path: str | Path = "recordings_cache.db",
    out_path: str | Path | None = "clusters.json",
    inst_cfg: InstrumentalConfig | None = None,
    vocal_cfg: VocalConfig | None = None,
    cluster_cfg: ClusterConfig | None = None,
    melody_only: bool = False,
) -> dict[str, Any]:
    """Incrementally assign ungrouped recordings to existing or newly created groups."""
    inst_cfg = inst_cfg or InstrumentalConfig()
    vocal_cfg = vocal_cfg or VocalConfig()
    cluster_cfg = cluster_cfg or ClusterConfig()

    with FeatureCache(db_path) as cache:
        groups = cache.list_groups()
        all_records = cache.load_all()
        g_by_id = {g.id: g for g in groups}

        existing_vocal: dict[str, list[RecordingRecord]] = {}
        existing_inst: dict[str, list[RecordingRecord]] = {}
        ungrouped_vocal: list[RecordingRecord] = []
        ungrouped_inst: list[RecordingRecord] = []
        leftover_short: list[RecordingRecord] = []

        for rec in all_records:
            if rec.group_id == ORIGINAL_LOCATION_GROUP_ID:
                continue
            grp_obj = g_by_id.get(rec.group_id) if rec.group_id else None
            in_misc_auto = (
                grp_obj is not None
                and grp_obj.category_id == "misc"
                and rec.assignment_source == "auto"
            )
            if rec.modality == "too_short":
                if grp_obj is None or in_misc_auto:
                    leftover_short.append(rec)
                continue
            if grp_obj is not None and not in_misc_auto:
                if melody_only:
                    existing_inst.setdefault(rec.group_id, []).append(rec)
                elif grp_obj.modality == "vocal":
                    existing_vocal.setdefault(rec.group_id, []).append(rec)
                    if (
                        rec.assignment_source == "manual"
                        and rec.chroma_events.shape[0] > 0
                        and rec.coarse_vec.size == 300
                    ):
                        existing_inst.setdefault(rec.group_id, []).append(rec)
                else:
                    existing_inst.setdefault(rec.group_id, []).append(rec)
                    if rec.assignment_source == "manual" and rec.normalized_lyrics.strip():
                        existing_vocal.setdefault(rec.group_id, []).append(rec)
            else:
                if melody_only or rec.modality == "instrumental":
                    ungrouped_inst.append(rec)
                else:
                    ungrouped_vocal.append(rec)

        # Phase A: match ungrouped recordings against existing persistent groups.
        if not melody_only and ungrouped_vocal:
            v_assign, rem_vocal = _match_vocals_to_existing(
                ungrouped_vocal, existing_vocal, vocal_cfg.cluster_threshold
            )
            for path_s, gid in v_assign.items():
                cache.set_recording_group(path_s, gid, source="auto")
        else:
            rem_vocal = ungrouped_vocal

        if ungrouped_inst:
            i_assign, rem_inst = _match_instrumentals_to_existing(
                ungrouped_inst, existing_inst, inst_cfg
            )
            for path_s, gid in i_assign.items():
                cache.set_recording_group(path_s, gid, source="auto")
        else:
            rem_inst = []

        misc_leftovers: list[str] = [r.path for r in leftover_short]

        # Phase B: cluster remaining unmatched recordings into brand new groups.
        if not melody_only and rem_vocal:
            new_v_clusters, u_vocal = _cluster_vocal_records(rem_vocal, vocal_cfg, cluster_cfg)
            for members in new_v_clusters:
                n_mem = len(members)
                n_speech = sum(1 for m in members if m.speech_type in ("speech", "conversation"))
                if n_mem > 0 and n_speech / n_mem >= 0.6:
                    cat_id = "speech"
                else:
                    cat_id = "vocal"
                grp = cache.create_group("vocal", category_id=cat_id)
                cache.bulk_set_group([m.path for m in members], grp.id, source="auto")

            for rec in u_vocal:
                if rec.speech_type in ("speech", "conversation"):
                    grp = cache.create_group("vocal", category_id="speech")
                    cache.set_recording_group(rec.path, grp.id, source="auto")
                else:
                    misc_leftovers.append(rec.path)

        if rem_inst:
            new_i_clusters, u_inst = _cluster_instrumental_records(
                rem_inst, inst_cfg, cluster_cfg
            )
            for members in new_i_clusters:
                grp = cache.create_group("instrumental")
                cache.bulk_set_group([m.path for m in members], grp.id, source="auto")
            misc_leftovers.extend(r.path for r in u_inst)

        # Route all unmatched singletons and short clips into a real Miscellaneous group.
        if misc_leftovers:
            misc_grp = cache.get_or_create_misc_group()
            cache.bulk_set_group(misc_leftovers, misc_grp.id, source="auto")

    return build_report_from_db(db_path, out_path=out_path)


def recluster_single_group(
    db_path: str | Path,
    group_id: str,
    inst_cfg: InstrumentalConfig | None = None,
    vocal_cfg: VocalConfig | None = None,
    cluster_cfg: ClusterConfig | None = None,
    out_path: str | Path | None = "clusters.json",
) -> dict[str, Any]:
    """Re-cluster only the members of one group, splitting out unrelated items cleanly."""
    inst_cfg = inst_cfg or InstrumentalConfig()
    vocal_cfg = vocal_cfg or VocalConfig()
    cluster_cfg = cluster_cfg or ClusterConfig()

    with FeatureCache(db_path) as cache:
        group = cache.get_group(group_id)
        if group is None:
            raise KeyError(f"Group not found: {group_id}")
        members = cache.load_by_group(group_id)
        if len(members) <= 1:
            return build_report_from_db(db_path, out_path=out_path)

        if group.category_id == "misc" or group_id == ORIGINAL_LOCATION_GROUP_ID:
            v_members = [m for m in members if m.modality == "vocal"]
            i_members = [m for m in members if m.modality == "instrumental"]
            if v_members:
                v_clusters, _ = _cluster_vocal_records(v_members, vocal_cfg, cluster_cfg)
                for vc in v_clusters:
                    new_grp = cache.create_group("vocal", category_id="vocal")
                    cache.bulk_set_group([m.path for m in vc], new_grp.id, source="auto")
            if i_members:
                i_clusters, _ = _cluster_instrumental_records(i_members, inst_cfg, cluster_cfg)
                for ic in i_clusters:
                    new_grp = cache.create_group("instrumental", category_id="instrumental")
                    cache.bulk_set_group([m.path for m in ic], new_grp.id, source="auto")
            if group_id == ORIGINAL_LOCATION_GROUP_ID and not cache.load_by_group(group_id):
                cache.delete_group(group_id)
            return build_report_from_db(db_path, out_path=out_path)

        if group.modality == "vocal":
            sub_clusters, unclustered = _cluster_vocal_records(
                members, vocal_cfg, cluster_cfg
            )
        else:
            sub_clusters, unclustered = _cluster_instrumental_records(
                members, inst_cfg, cluster_cfg
            )

        if sub_clusters:
            # Keep largest sub-cluster under the original group ID/name.
            sub_clusters.sort(key=lambda c: -len(c))
            cache.bulk_set_group([m.path for m in sub_clusters[0]], group_id, source="auto")
            for extra in sub_clusters[1:]:
                new_grp = cache.create_group(group.modality)
                cache.bulk_set_group([m.path for m in extra], new_grp.id, source="auto")
            if unclustered:
                misc_grp = cache.get_or_create_misc_group()
                cache.bulk_set_group([m.path for m in unclustered], misc_grp.id, source="auto")
        else:
            # No two items matched: move all into Miscellaneous and remove empty group.
            misc_grp = cache.get_or_create_misc_group()
            cache.bulk_set_group([m.path for m in members], misc_grp.id, source="auto")
            cache.delete_group(group_id)

    return build_report_from_db(db_path, out_path=out_path)


def retranscribe_group_as_vocal(
    db_path: str | Path,
    group_id: str,
    audio_cfg: AudioConfig | None = None,
    vocal_cfg: VocalConfig | None = None,
    offline: bool = False,
    only_missing: bool = True,
    target_category_id: str | None = None,
    out_path: str | Path | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Force vocal transcription on members of a single group and switch it to vocal."""
    audio_cfg = audio_cfg or AudioConfig()
    vocal_cfg = vocal_cfg or VocalConfig()

    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    transcriber = VocalTranscriber(vocal_cfg)
    transcribed = 0
    skipped = 0
    has_lyrics = False

    try:
        with FeatureCache(db_path) as cache:
            group = cache.get_group(group_id)
            if group is None:
                raise KeyError(f"Group not found: {group_id}")
            members = cache.load_by_group(group_id)
            total = len(members)

            for idx, rec in enumerate(members, start=1):
                p = Path(rec.path)
                if on_progress:
                    on_progress(idx - 1, total, p.name)

                if only_missing and (rec.transcript or "").strip():
                    has_lyrics = True
                    skipped += 1
                    continue
                if not p.is_file():
                    skipped += 1
                    continue

                y = load_audio(p, target_sr=audio_cfg.sample_rate)
                y_active, orig_dur, active_dur = preprocess_audio(
                    y, audio_cfg.sample_rate, audio_cfg
                )
                vocal_res = transcriber.probe_and_transcribe(
                    y_active, audio_cfg.sample_rate, mode="vocal"
                )
                speech_type = str(
                    classify_vocal_content(
                        y_active,
                        audio_cfg.sample_rate,
                        units_per_min=vocal_res.modality_score,
                        normalized_lyrics=vocal_res.normalized_lyrics,
                    ).get("speech_type", "uncertain")
                )
                updated = RecordingRecord(
                    path=rec.path,
                    file_hash=rec.file_hash,
                    size_bytes=rec.size_bytes,
                    mtime=rec.mtime,
                    original_duration=orig_dur,
                    active_duration=active_dur,
                    modality="vocal",
                    modality_score=vocal_res.modality_score,
                    transcript=vocal_res.raw_transcript,
                    normalized_lyrics=vocal_res.normalized_lyrics,
                    chroma_events=rec.chroma_events,
                    coarse_vec=rec.coarse_vec,
                    updated_at=time.time(),
                    group_id=rec.group_id,
                    assignment_source=rec.assignment_source,
                    speech_type=speech_type,
                )
                cache.upsert(updated)
                if (vocal_res.raw_transcript or "").strip():
                    has_lyrics = True
                transcribed += 1
                if on_progress:
                    on_progress(idx, total, p.name)

            if group.modality != "vocal" or target_category_id is not None:
                if target_category_id is not None and cache.get_category(target_category_id) is not None:
                    keep_cat = target_category_id
                else:
                    cur_cat = cache.get_category(group.category_id or group.modality)
                    keep_cat = (
                        cur_cat.id
                        if (cur_cat is not None and cur_cat.strategy == "vocal")
                        else "vocal"
                    )
                cache.set_group_modality(group_id, "vocal", category_id=keep_cat)
    finally:
        if offline:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline

    build_report_from_db(db_path, out_path=out_path)
    return {
        "group_id": group_id,
        "transcribed": transcribed,
        "skipped": skipped,
        "total": total,
        "has_lyrics": has_lyrics,
    }


def classify_vocal_groups_speech(
    db_path: str | Path,
    out_path: str | Path | None = None,
    audio_cfg: AudioConfig | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Fast local acoustic pass classifying existing vocal groups into speech/conversation.

    Runs only librosa + KMeans on up to 3 representative files per group (no Whisper).
    Groups already assigned to speech, conversation, or custom categories are preserved.
    """
    audio_cfg = audio_cfg or AudioConfig()
    checked_groups = 0
    speech_groups = 0
    conversation_groups = 0
    checked_unclustered = 0

    with FeatureCache(db_path) as cache:
        groups = cache.list_groups()
        vocal_groups = [
            g
            for g in groups
            if g.modality == "vocal" and (g.category_id or "vocal") == "vocal"
        ]
        all_records = cache.load_all()
        valid_group_ids = {g.id for g in groups}
        unc_vocal = [
            r
            for r in all_records
            if r.modality == "vocal"
            and (not r.group_id or r.group_id not in valid_group_ids)
            and not r.speech_type
        ]

        total_steps = len(vocal_groups) + len(unc_vocal)
        done = 0

        for grp in vocal_groups:
            members = cache.load_by_group(grp.id)
            existing = [m for m in members if Path(m.path).is_file()]
            if not existing:
                done += 1
                continue
            reps = _select_representatives(existing, max_reps=3)
            labels: list[str] = []
            for rep in reps:
                try:
                    y = load_audio(Path(rep.path), target_sr=audio_cfg.sample_rate)
                    y_active, _orig, _act = preprocess_audio(
                        y, audio_cfg.sample_rate, audio_cfg
                    )
                    res = classify_vocal_content(
                        y_active,
                        audio_cfg.sample_rate,
                        units_per_min=rep.modality_score,
                        normalized_lyrics=rep.normalized_lyrics,
                    )
                    st = str(res.get("speech_type", "uncertain"))
                    labels.append(st)
                    cache.upsert(
                        RecordingRecord(
                            path=rep.path,
                            file_hash=rep.file_hash,
                            size_bytes=rep.size_bytes,
                            mtime=rep.mtime,
                            original_duration=rep.original_duration,
                            active_duration=rep.active_duration,
                            modality=rep.modality,
                            modality_score=rep.modality_score,
                            transcript=rep.transcript,
                            normalized_lyrics=rep.normalized_lyrics,
                            chroma_events=rep.chroma_events,
                            coarse_vec=rep.coarse_vec,
                            updated_at=time.time(),
                            group_id=rep.group_id,
                            assignment_source=rep.assignment_source,
                            speech_type=st,
                        )
                    )
                except Exception:
                    continue

            checked_groups += 1
            if labels:
                n_lbl = len(labels)
                n_speech = sum(1 for x in labels if x in ("speech", "conversation"))
                if n_speech / n_lbl >= 0.6:
                    cache.set_group_category(grp.id, "speech")
                    speech_groups += 1

            done += 1
            if on_progress:
                on_progress(done, total_steps, grp.id)

        for rec in unc_vocal:
            p = Path(rec.path)
            if p.is_file():
                try:
                    y = load_audio(p, target_sr=audio_cfg.sample_rate)
                    y_active, _orig, _act = preprocess_audio(
                        y, audio_cfg.sample_rate, audio_cfg
                    )
                    res = classify_vocal_content(
                        y_active,
                        audio_cfg.sample_rate,
                        units_per_min=rec.modality_score,
                        normalized_lyrics=rec.normalized_lyrics,
                    )
                    st = str(res.get("speech_type", "uncertain"))
                    gid = rec.group_id
                    if st in ("speech", "conversation"):
                        new_grp = cache.create_group("vocal", category_id="speech")
                        gid = new_grp.id
                        speech_groups += 1
                    cache.upsert(
                        RecordingRecord(
                            path=rec.path,
                            file_hash=rec.file_hash,
                            size_bytes=rec.size_bytes,
                            mtime=rec.mtime,
                            original_duration=rec.original_duration,
                            active_duration=rec.active_duration,
                            modality=rec.modality,
                            modality_score=rec.modality_score,
                            transcript=rec.transcript,
                            normalized_lyrics=rec.normalized_lyrics,
                            chroma_events=rec.chroma_events,
                            coarse_vec=rec.coarse_vec,
                            updated_at=time.time(),
                            group_id=gid,
                            assignment_source=rec.assignment_source,
                            speech_type=st,
                        )
                    )
                    checked_unclustered += 1
                except Exception:
                    pass
            done += 1
            if on_progress:
                on_progress(done, total_steps, p.name)

    build_report_from_db(db_path, out_path=out_path)
    return {
        "checked_groups": checked_groups,
        "speech_groups": speech_groups,
        "conversation_groups": conversation_groups,
        "checked_unclustered": checked_unclustered,
    }


def reclassify_group(
    db_path: str | Path,
    group_id: str,
    audio_cfg: AudioConfig | None = None,
    vocal_cfg: VocalConfig | None = None,
    offline: bool = False,
    refresh_id: bool = True,
    out_path: str | Path | None = None,
    on_progress: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Re-run full automatic modality + speech/conversation classification on one group."""
    audio_cfg = audio_cfg or AudioConfig()
    vocal_cfg = vocal_cfg or VocalConfig()

    prev_offline = os.environ.get("HF_HUB_OFFLINE")
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"

    transcriber = VocalTranscriber(vocal_cfg)
    processed = 0
    vocal_count = 0
    inst_count = 0
    speech_counts: dict[str, int] = {}
    scores: list[float] = []
    melodic_scores: list[float] = []
    chroma_margins: list[float] = []

    try:
        with FeatureCache(db_path) as cache:
            group = cache.get_group(group_id)
            if group is None:
                raise KeyError(f"Group not found: {group_id}")
            old_modality = group.modality
            old_category = group.category_id or group.modality
            members = cache.load_by_group(group_id)
            total = len(members)

            for idx, rec in enumerate(members, start=1):
                p = Path(rec.path)
                if on_progress:
                    on_progress(idx - 1, total, p.name)
                if not p.is_file():
                    continue

                y = load_audio(p, target_sr=audio_cfg.sample_rate)
                y_active, orig_dur, active_dur = preprocess_audio(
                    y, audio_cfg.sample_rate, audio_cfg
                )
                vocal_res = transcriber.probe_and_transcribe(
                    y_active, audio_cfg.sample_rate, mode="auto"
                )
                modality = "vocal" if vocal_res.is_vocal else "instrumental"
                scores.append(float(vocal_res.modality_score))
                speech_type = ""
                if modality == "vocal":
                    vocal_count += 1
                    sres = classify_vocal_content(
                        y_active,
                        audio_cfg.sample_rate,
                        units_per_min=vocal_res.modality_score,
                        normalized_lyrics=vocal_res.normalized_lyrics,
                    )
                    speech_type = str(sres.get("speech_type", "uncertain"))
                    speech_counts[speech_type] = speech_counts.get(speech_type, 0) + 1
                    melodic_scores.append(float(sres.get("melodic_score", 0.0)))
                    if "chroma_margin" in sres:
                        chroma_margins.append(float(sres["chroma_margin"]))
                else:
                    inst_count += 1

                cache.upsert(
                    RecordingRecord(
                        path=rec.path,
                        file_hash=rec.file_hash,
                        size_bytes=rec.size_bytes,
                        mtime=rec.mtime,
                        original_duration=orig_dur,
                        active_duration=active_dur,
                        modality=modality,
                        modality_score=vocal_res.modality_score,
                        transcript=vocal_res.raw_transcript,
                        normalized_lyrics=vocal_res.normalized_lyrics,
                        chroma_events=rec.chroma_events,
                        coarse_vec=rec.coarse_vec,
                        updated_at=time.time(),
                        group_id=rec.group_id,
                        assignment_source=rec.assignment_source,
                        speech_type=speech_type,
                    )
                )
                processed += 1
                if on_progress:
                    on_progress(idx, total, p.name)

            final_gid = group_id
            new_modality = old_modality
            new_category = old_category
            if processed > 0 and old_category != "misc":
                if vocal_count >= inst_count and vocal_count > 0:
                    new_modality = "vocal"
                    n_sp = speech_counts.get("speech", 0) + speech_counts.get("conversation", 0)
                    if n_sp / vocal_count >= 0.6:
                        new_category = "speech"
                    else:
                        new_category = "vocal"
                else:
                    new_modality = "instrumental"
                    new_category = "instrumental"
                cache.set_group_modality(group_id, new_modality, category_id=new_category)
                if refresh_id:
                    new_id = cache.next_group_id()
                    cache.rename_group_id(group_id, new_id)
                    final_gid = new_id
    finally:
        if offline:
            if prev_offline is None:
                os.environ.pop("HF_HUB_OFFLINE", None)
            else:
                os.environ["HF_HUB_OFFLINE"] = prev_offline

    build_report_from_db(db_path, out_path=out_path)
    return {
        "old_group_id": group_id,
        "group_id": final_gid,
        "old_modality": old_modality,
        "old_category": old_category,
        "new_modality": new_modality,
        "new_category": new_category,
        "processed": processed,
        "vocal_count": vocal_count,
        "inst_count": inst_count,
        "speech_counts": speech_counts,
        "avg_modality_score": round(sum(scores) / len(scores), 1) if scores else 0.0,
        "avg_melodic_score": (
            round(sum(melodic_scores) / len(melodic_scores), 3) if melodic_scores else 0.0
        ),
        "avg_chroma_margin": (
            round(sum(chroma_margins) / len(chroma_margins), 3) if chroma_margins else 0.0
        ),
    }


def reset_and_recluster(
    db_path: str | Path = "recordings_cache.db",
    out_path: str | Path | None = "clusters.json",
    inst_cfg: InstrumentalConfig | None = None,
    vocal_cfg: VocalConfig | None = None,
    cluster_cfg: ClusterConfig | None = None,
    melody_only: bool = False,
) -> dict[str, Any]:
    """Clear all existing persistent groups and re-cluster all cached recordings."""
    with FeatureCache(db_path) as cache:
        cache.clear_all_groups(reset_counters=True)
    return run_incremental_group(
        db_path=db_path,
        out_path=out_path,
        inst_cfg=inst_cfg,
        vocal_cfg=vocal_cfg,
        cluster_cfg=cluster_cfg,
        melody_only=melody_only,
    )


def run_cluster(
    db_path: str | Path = "recordings_cache.db",
    out_path: str | Path | None = "clusters.json",
    inst_cfg: InstrumentalConfig | None = None,
    vocal_cfg: VocalConfig | None = None,
    cluster_cfg: ClusterConfig | None = None,
    melody_only: bool = False,
    reset: bool = False,
) -> dict[str, Any]:
    """Cluster cached recordings using persistent incremental groups (or reset globally)."""
    if reset:
        return reset_and_recluster(
            db_path=db_path,
            out_path=out_path,
            inst_cfg=inst_cfg,
            vocal_cfg=vocal_cfg,
            cluster_cfg=cluster_cfg,
            melody_only=melody_only,
        )
    return run_incremental_group(
        db_path=db_path,
        out_path=out_path,
        inst_cfg=inst_cfg,
        vocal_cfg=vocal_cfg,
        cluster_cfg=cluster_cfg,
        melody_only=melody_only,
    )


@dataclass(slots=True)
class MergeSuggestion:
    kind: str  # "group" or "file"
    source_id: str  # group_id if kind=="group", else recording path
    source_label: str
    source_size: int
    target_id: str
    target_label: str
    target_size: int
    similarity: float
    median_similarity: float
    max_similarity: float
    source_avg_dur: float
    target_avg_dur: float


def _top_vocal_candidates(
    query_coarse: np.ndarray,
    vocal_rep_coarse: np.ndarray,
    vocal_rep_group_ids: list[str],
    top_k: int,
    transposition_invariant: bool,
) -> list[str]:
    """Return top-K vocal group IDs via vectorized transposition-aware coarse dot products."""
    if query_coarse.size == 0 or vocal_rep_coarse.size == 0:
        return []
    shifts = range(12) if transposition_invariant else (0,)
    best_mat = np.full(
        (query_coarse.shape[0], vocal_rep_coarse.shape[0]), -np.inf, dtype=np.float32
    )
    for s in shifts:
        if s == 0:
            shifted = query_coarse
        else:
            shifted = np.vstack([shift_coarse_descriptor(v, s) for v in query_coarse])
        dots = shifted @ vocal_rep_coarse.T
        best_mat = np.maximum(best_mat, dots)

    rep_scores = best_mat.max(axis=0)
    group_scores: dict[str, float] = {}
    for idx, gid in enumerate(vocal_rep_group_ids):
        sc = float(rep_scores[idx])
        if gid not in group_scores or sc > group_scores[gid]:
            group_scores[gid] = sc

    ranked = sorted(group_scores.items(), key=lambda kv: kv[1], reverse=True)
    return [gid for gid, _ in ranked[: max(1, top_k)]]


def find_cross_modal_suggestions(
    db_path: str | Path = "recordings_cache.db",
    inst_cfg: InstrumentalConfig | None = None,
    threshold: float = 0.35,
    include_unclustered: bool = True,
    max_reps: int = 4,
    top_k_coarse: int = 6,
    on_progress: Callable[[int, int], None] | None = None,
) -> list[MergeSuggestion]:
    """Find instrumental groups/files matching vocal groups via cached melody features.

    Read-only: never mutates the database. Users review suggestions before applying.
    """
    inst_cfg = inst_cfg or InstrumentalConfig()

    with FeatureCache(db_path) as cache:
        groups = cache.list_groups()
        all_records = cache.load_all()

    g_by_id = {g.id: g for g in groups}
    members_by_group: dict[str, list[RecordingRecord]] = {g.id: [] for g in groups}
    unclustered_inst: list[RecordingRecord] = []

    for rec in all_records:
        if rec.modality == "too_short":
            continue
        if rec.group_id and rec.group_id in g_by_id:
            members_by_group[rec.group_id].append(rec)
        elif rec.modality == "instrumental" and rec.chroma_events.shape[0] > 0 and rec.coarse_vec.size == 300:
            unclustered_inst.append(rec)

    vocal_reps: dict[str, list[RecordingRecord]] = {}
    vocal_sizes: dict[str, int] = {}
    vocal_avg_dur: dict[str, float] = {}
    inst_reps: dict[str, list[RecordingRecord]] = {}
    inst_sizes: dict[str, int] = {}
    inst_avg_dur: dict[str, float] = {}

    for gid, g in g_by_id.items():
        members = members_by_group.get(gid, [])
        if not members:
            continue
        valid = [m for m in members if m.chroma_events.shape[0] > 0 and m.coarse_vec.size == 300]
        if not valid:
            continue
        avg_d = sum(m.active_duration for m in members) / len(members)
        if g.category_id == "misc":
            for m in valid:
                if m.modality == "instrumental":
                    unclustered_inst.append(m)
        elif g.modality == "vocal":
            vocal_reps[gid] = _select_representatives(valid, max_reps=max_reps)
            vocal_sizes[gid] = len(members)
            vocal_avg_dur[gid] = avg_d
        elif g.modality == "instrumental":
            inst_reps[gid] = _select_representatives(valid, max_reps=max_reps)
            inst_sizes[gid] = len(members)
            inst_avg_dur[gid] = avg_d

    if not vocal_reps:
        return []

    vocal_rep_group_ids: list[str] = []
    vocal_rep_vecs: list[np.ndarray] = []
    for vid, recs in vocal_reps.items():
        for r in recs:
            vocal_rep_group_ids.append(vid)
            vocal_rep_vecs.append(r.coarse_vec)
    vocal_rep_coarse = np.vstack(vocal_rep_vecs).astype(np.float32)

    file_items = unclustered_inst if include_unclustered else []
    total_work = len(inst_reps) + len(file_items)
    done = 0
    suggestions: list[MergeSuggestion] = []

    def _group_label(gid: str) -> str:
        name = g_by_id[gid].name
        return f"{name} ({gid})" if name else gid

    # 1. Instrumental groups -> vocal groups
    for iid, irecs in inst_reps.items():
        q_coarse = np.vstack([r.coarse_vec for r in irecs]).astype(np.float32)
        cand_vids = _top_vocal_candidates(
            q_coarse,
            vocal_rep_coarse,
            vocal_rep_group_ids,
            top_k=top_k_coarse,
            transposition_invariant=inst_cfg.transposition_invariant,
        )
        best: MergeSuggestion | None = None
        for vid in cand_vids:
            sims = [
                compute_best_pair_similarity(
                    a.chroma_events, a.coarse_vec, b.chroma_events, b.coarse_vec, inst_cfg
                )
                for a in irecs
                for b in vocal_reps[vid]
            ]
            if not sims:
                continue
            sims.sort(reverse=True)
            top_vals = sims[: min(4, len(sims))]
            score = sum(top_vals) / len(top_vals)
            if score >= threshold and (best is None or score > best.similarity):
                best = MergeSuggestion(
                    kind="group",
                    source_id=iid,
                    source_label=_group_label(iid),
                    source_size=inst_sizes[iid],
                    target_id=vid,
                    target_label=_group_label(vid),
                    target_size=vocal_sizes[vid],
                    similarity=round(score, 4),
                    median_similarity=round(float(np.median(sims)), 4),
                    max_similarity=round(float(sims[0]), 4),
                    source_avg_dur=round(inst_avg_dur[iid], 1),
                    target_avg_dur=round(vocal_avg_dur[vid], 1),
                )
        if best is not None:
            suggestions.append(best)
        done += 1
        if on_progress is not None:
            on_progress(done, total_work)

    # 2. Unclustered instrumental files -> vocal groups
    for rec in file_items:
        q_coarse = rec.coarse_vec.reshape(1, -1).astype(np.float32)
        cand_vids = _top_vocal_candidates(
            q_coarse,
            vocal_rep_coarse,
            vocal_rep_group_ids,
            top_k=min(4, len(vocal_reps)),
            transposition_invariant=inst_cfg.transposition_invariant,
        )
        best_file: MergeSuggestion | None = None
        for vid in cand_vids:
            sims = [
                compute_best_pair_similarity(
                    rec.chroma_events, rec.coarse_vec, b.chroma_events, b.coarse_vec, inst_cfg
                )
                for b in vocal_reps[vid]
            ]
            if not sims:
                continue
            sims.sort(reverse=True)
            top_vals = sims[: min(2, len(sims))]
            score = sum(top_vals) / len(top_vals)
            if score >= threshold and (best_file is None or score > best_file.similarity):
                best_file = MergeSuggestion(
                    kind="file",
                    source_id=rec.path,
                    source_label=Path(rec.path).name,
                    source_size=1,
                    target_id=vid,
                    target_label=_group_label(vid),
                    target_size=vocal_sizes[vid],
                    similarity=round(score, 4),
                    median_similarity=round(float(np.median(sims)), 4),
                    max_similarity=round(float(sims[0]), 4),
                    source_avg_dur=round(rec.active_duration, 1),
                    target_avg_dur=round(vocal_avg_dur[vid], 1),
                )
        if best_file is not None:
            suggestions.append(best_file)
        done += 1
        if on_progress is not None:
            on_progress(done, total_work)

    suggestions.sort(key=lambda s: s.similarity, reverse=True)
    return suggestions


def apply_merge_suggestions(
    db_path: str | Path,
    suggestions: list[MergeSuggestion],
    out_path: str | Path | None = None,
) -> dict[str, int]:
    """Apply user-confirmed cross-modal merge suggestions (marked as manual)."""
    merged_groups = 0
    moved_files = 0
    with FeatureCache(db_path) as cache:
        for s in suggestions:
            if s.kind == "group":
                if (
                    cache.get_group(s.source_id) is not None
                    and cache.get_group(s.target_id) is not None
                ):
                    cache.merge_groups(s.source_id, s.target_id)
                    merged_groups += 1
            elif s.kind == "file":
                if cache.get_group(s.target_id) is not None:
                    cache.set_recording_group(s.source_id, s.target_id, source="manual")
                    moved_files += 1

    if out_path is not None:
        build_report_from_db(db_path, out_path=out_path)
    return {"merged_groups": merged_groups, "moved_files": moved_files}
