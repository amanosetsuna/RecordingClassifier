"""Graph-based community clustering, report generation, and safe file export."""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import networkx as nx

from recording_classifier.cache import RecordingRecord

_MANAGED_DIR_RE = re.compile(
    r"^(?:grp_\d{8}_\d{6}_\d+|(?:vocal|instrumental)_\d+)$|^unclustered_(?:vocal|instrumental|too_short)$"
)


def _sample_nodes(community: set[int], max_samples: int = 4) -> list[int]:
    nodes = sorted(community)
    if len(nodes) <= max_samples:
        return nodes
    indices = [
        int(round(k * (len(nodes) - 1) / (max_samples - 1)))
        for k in range(max_samples)
    ]
    return [nodes[idx] for idx in indices]


def _merge_dense_communities(
    graph: nx.Graph,
    communities: list[set[int]],
    merge_threshold: float,
    min_cross_density: float,
    pair_scorer: Callable[[int, int], float] | None = None,
    edge_threshold: float | None = None,
) -> list[set[int]]:
    """Greedily merge pairs of communities with strong average-linkage connectivity.

    Mitigates Louvain over-splitting on dense single-song cliques (and sparse
    top-K graphs when `pair_scorer` is supplied) while resisting spurious
    single-edge bridges between distinct songs.
    """
    comms = [set(c) for c in communities]
    score_cache: dict[tuple[int, int], float] = {}
    eff_edge_thresh = merge_threshold if edge_threshold is None else float(edge_threshold)

    while len(comms) > 1:
        best_pair: tuple[int, int] | None = None
        best_avg_sim = -1.0

        num = len(comms)
        for i in range(num):
            a = comms[i]
            len_a = len(a)
            for j in range(i + 1, num):
                b = comms[j]
                total_pairs = len_a * len(b)
                if total_pairs == 0:
                    continue

                cross_edges = 0
                cross_weight = 0.0
                for u in a:
                    for v in b:
                        data = graph.get_edge_data(u, v)
                        if data is not None:
                            cross_edges += 1
                            cross_weight += float(data.get("weight", 0.0))

                if cross_edges == 0:
                    continue

                cross_density = cross_edges / total_pairs
                avg_cross_sim = cross_weight / total_pairs
                cand_sim: float | None = None

                if avg_cross_sim >= merge_threshold and cross_density >= min_cross_density:
                    cand_sim = avg_cross_sim
                elif pair_scorer is not None and cross_edges < total_pairs:
                    sample_a = _sample_nodes(a, max_samples=4)
                    sample_b = _sample_nodes(b, max_samples=4)
                    scores: list[float] = []
                    for u in sample_a:
                        for v in sample_b:
                            data = graph.get_edge_data(u, v)
                            if data is not None:
                                scores.append(float(data.get("weight", 0.0)))
                            else:
                                key = (u, v) if u < v else (v, u)
                                if key not in score_cache:
                                    score_cache[key] = float(pair_scorer(key[0], key[1]))
                                scores.append(score_cache[key])
                    if scores:
                        sampled_avg = sum(scores) / len(scores)
                        sampled_density = (
                            sum(1 for s in scores if s >= eff_edge_thresh) / len(scores)
                        )
                        if (
                            sampled_avg >= merge_threshold
                            and sampled_density >= min_cross_density
                        ):
                            cand_sim = sampled_avg

                if cand_sim is not None and cand_sim > best_avg_sim:
                    best_avg_sim = cand_sim
                    best_pair = (i, j)

        if best_pair is None:
            break

        i, j = best_pair
        comms[i].update(comms[j])
        del comms[j]

    return comms


def cluster_from_edges(
    n_items: int,
    edges: list[tuple[int, int, float]],
    resolution: float = 1.0,
    min_cluster_size: int = 2,
    seed: int = 42,
    merge_threshold: float | None = None,
    min_cross_density: float = 0.35,
    pair_scorer: Callable[[int, int], float] | None = None,
    edge_threshold: float | None = None,
) -> tuple[list[list[int]], list[int]]:
    """Cluster items from weighted similarity edges using Louvain + average-linkage merge.

    Returns:
        (clusters, unclustered) where clusters are sorted by size descending.
    """
    if n_items <= 0:
        return [], []

    graph = nx.Graph()
    min_edge_weight = float("inf")
    for i, j, weight in edges:
        if 0 <= i < n_items and 0 <= j < n_items and i != j and weight > 0:
            w = float(weight)
            graph.add_edge(i, j, weight=w)
            if w < min_edge_weight:
                min_edge_weight = w

    connected_nodes = set(graph.nodes())
    unclustered = [i for i in range(n_items) if i not in connected_nodes]

    if not connected_nodes:
        return [], sorted(unclustered)

    raw_communities = nx.community.louvain_communities(
        graph,
        weight="weight",
        resolution=resolution,
        seed=seed,
    )

    eff_merge_thresh = (
        0.85 * min_edge_weight if merge_threshold is None else float(merge_threshold)
    )
    if len(raw_communities) > 1 and min_edge_weight < float("inf"):
        communities = _merge_dense_communities(
            graph,
            raw_communities,
            merge_threshold=eff_merge_thresh,
            min_cross_density=min_cross_density,
            pair_scorer=pair_scorer,
            edge_threshold=edge_threshold,
        )
    else:
        communities = raw_communities

    clusters: list[list[int]] = []
    for comm in communities:
        members = sorted(int(node) for node in comm)
        if len(members) >= min_cluster_size:
            clusters.append(members)
        else:
            unclustered.extend(members)

    clusters.sort(key=lambda c: (-len(c), c[0]))
    unclustered.sort()
    return clusters, unclustered


def _format_file_entry(rec: RecordingRecord) -> dict[str, Any]:
    return {
        "path": rec.path,
        "filename": Path(rec.path).name,
        "original_duration_sec": round(rec.original_duration, 2),
        "active_duration_sec": round(rec.active_duration, 2),
        "modality_score": round(rec.modality_score, 2),
    }


def _preview_lyrics(records: list[RecordingRecord], members: list[int], max_chars: int = 80) -> str:
    for idx in members:
        txt = (records[idx].transcript or "").strip()
        if txt:
            return txt[:max_chars] + ("..." if len(txt) > max_chars else "")
    return ""


def build_cluster_report(
    inst_records: list[RecordingRecord],
    inst_clusters: list[list[int]],
    inst_unclustered: list[int],
    vocal_records: list[RecordingRecord],
    vocal_clusters: list[list[int]],
    vocal_unclustered: list[int],
    too_short_records: list[RecordingRecord] | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable clustering report across both modalities."""
    too_short_records = too_short_records or []
    clusters_out: list[dict[str, Any]] = []

    for cluster_idx, members in enumerate(vocal_clusters, start=1):
        durations = [vocal_records[i].active_duration for i in members]
        clusters_out.append(
            {
                "id": f"vocal_{cluster_idx:03d}",
                "modality": "vocal",
                "size": len(members),
                "avg_duration_sec": round(sum(durations) / len(durations), 2),
                "preview_lyrics": _preview_lyrics(vocal_records, members),
                "files": [_format_file_entry(vocal_records[i]) for i in members],
            }
        )

    for cluster_idx, members in enumerate(inst_clusters, start=1):
        durations = [inst_records[i].active_duration for i in members]
        clusters_out.append(
            {
                "id": f"instrumental_{cluster_idx:03d}",
                "modality": "instrumental",
                "size": len(members),
                "avg_duration_sec": round(sum(durations) / len(durations), 2),
                "preview_lyrics": "",
                "files": [_format_file_entry(inst_records[i]) for i in members],
            }
        )

    unclustered_out = {
        "vocal": [_format_file_entry(vocal_records[i]) for i in vocal_unclustered],
        "instrumental": [_format_file_entry(inst_records[i]) for i in inst_unclustered],
        "too_short": [_format_file_entry(rec) for rec in too_short_records],
    }

    total_files = len(inst_records) + len(vocal_records) + len(too_short_records)
    return {
        "summary": {
            "total_recordings": total_files,
            "vocal_recordings": len(vocal_records),
            "vocal_clusters": len(vocal_clusters),
            "vocal_unclustered": len(vocal_unclustered),
            "instrumental_recordings": len(inst_records),
            "instrumental_clusters": len(inst_clusters),
            "instrumental_unclustered": len(inst_unclustered),
            "too_short_recordings": len(too_short_records),
        },
        "clusters": clusters_out,
        "unclustered": unclustered_out,
    }


def _unique_dest_path(dest_dir: Path, filename: str) -> Path:
    candidate = dest_dir / filename
    if not candidate.exists() and not candidate.is_symlink():
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    idx = 2
    while True:
        candidate = dest_dir / f"{stem}_{idx}{suffix}"
        if not candidate.exists() and not candidate.is_symlink():
            return candidate
        idx += 1


def _sanitize_folder_name(name: str, fallback: str) -> str:
    """Convert a user-supplied cluster label into a safe single-segment folder name."""
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", (name or "").strip())
    cleaned = cleaned.replace("..", "_").strip(" .")
    return cleaned or fallback


def _is_safe_single_segment(name: str) -> bool:
    if not name or name in {".", ".."}:
        return False
    if "/" in name or "\\" in name:
        return False
    return True


def _recompute_summary(report: dict[str, Any]) -> dict[str, Any]:
    clusters = report.get("clusters", [])
    unclustered = report.get("unclustered", {})
    vocal_u = len(unclustered.get("vocal", []))
    inst_u = len(unclustered.get("instrumental", []))
    short_u = len(unclustered.get("too_short", []))

    vocal_clusters = [c for c in clusters if c.get("modality") == "vocal"]
    inst_clusters = [c for c in clusters if c.get("modality") == "instrumental"]
    vocal_in_c = sum(len(c.get("files", [])) for c in vocal_clusters)
    inst_in_c = sum(len(c.get("files", [])) for c in inst_clusters)

    for c in clusters:
        files = c.get("files", [])
        c["size"] = len(files)
        if files:
            c["avg_duration_sec"] = round(
                sum(float(f.get("active_duration_sec", 0.0)) for f in files) / len(files),
                2,
            )
        else:
            c["avg_duration_sec"] = 0.0

    report["summary"] = {
        "total_recordings": vocal_in_c + vocal_u + inst_in_c + inst_u + short_u,
        "vocal_recordings": vocal_in_c + vocal_u,
        "vocal_clusters": len(vocal_clusters),
        "vocal_unclustered": vocal_u,
        "instrumental_recordings": inst_in_c + inst_u,
        "instrumental_clusters": len(inst_clusters),
        "instrumental_unclustered": inst_u,
        "too_short_recordings": short_u,
    }
    return report


def rename_cluster(report: dict[str, Any], cluster_id: str, new_name: str) -> dict[str, Any]:
    """Set or clear a custom display/folder name for a cluster."""
    cleaned = (new_name or "").strip()
    for cluster in report.get("clusters", []):
        if cluster.get("id") == cluster_id:
            if cleaned:
                cluster["name"] = cleaned
            else:
                cluster.pop("name", None)
            return report
    raise KeyError(f"Cluster not found: {cluster_id}")


def merge_clusters(report: dict[str, Any], source_id: str, target_id: str) -> dict[str, Any]:
    """Merge all files from `source_id` into `target_id` and update summary."""
    if source_id == target_id:
        raise ValueError("Cannot merge a cluster into itself")
    clusters = report.get("clusters", [])
    source = next((c for c in clusters if c.get("id") == source_id), None)
    target = next((c for c in clusters if c.get("id") == target_id), None)
    if source is None:
        raise KeyError(f"Source cluster not found: {source_id}")
    if target is None:
        raise KeyError(f"Target cluster not found: {target_id}")

    existing_paths = {f.get("path") for f in target.get("files", [])}
    for entry in source.get("files", []):
        if entry.get("path") not in existing_paths:
            target.setdefault("files", []).append(entry)
            existing_paths.add(entry.get("path"))

    if not target.get("preview_lyrics") and source.get("preview_lyrics"):
        target["preview_lyrics"] = source["preview_lyrics"]

    report["clusters"] = [c for c in clusters if c.get("id") != source_id]
    return _recompute_summary(report)


def move_file_to_cluster(
    report: dict[str, Any], file_path: str, target_id: str
) -> dict[str, Any]:
    """Move a file entry between clusters or unclustered buckets."""
    found_entry: dict[str, Any] | None = None
    found_modality: str | None = None

    for cluster in list(report.get("clusters", [])):
        files = cluster.get("files", [])
        for idx, entry in enumerate(files):
            if entry.get("path") == file_path:
                found_entry = files.pop(idx)
                found_modality = cluster.get("modality", "instrumental")
                break
        if found_entry is not None:
            if not files:
                report["clusters"].remove(cluster)
            break

    if found_entry is None:
        unclustered = report.setdefault("unclustered", {})
        for modality in ("vocal", "instrumental", "too_short"):
            bucket = unclustered.setdefault(modality, [])
            for idx, entry in enumerate(bucket):
                if entry.get("path") == file_path:
                    found_entry = bucket.pop(idx)
                    found_modality = modality
                    break
            if found_entry is not None:
                break

    if found_entry is None:
        raise KeyError(f"File not found in report: {file_path}")

    if target_id.startswith("unclustered_"):
        bucket_name = target_id.removeprefix("unclustered_")
        if bucket_name not in {"vocal", "instrumental", "too_short"}:
            bucket_name = found_modality or "instrumental"
        report.setdefault("unclustered", {}).setdefault(bucket_name, []).append(found_entry)
    else:
        target = next(
            (c for c in report.get("clusters", []) if c.get("id") == target_id), None
        )
        if target is None:
            raise KeyError(f"Target cluster not found: {target_id}")
        target.setdefault("files", []).append(found_entry)

    return _recompute_summary(report)


def _read_manifest_groups(manifest_path: Path) -> set[str]:
    groups: set[str] = set()
    if not manifest_path.is_file():
        return groups
    try:
        with manifest_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                grp = (row.get("group") or "").strip()
                if _is_safe_single_segment(grp):
                    groups.add(grp)
    except OSError:
        return groups
    return groups


def _clean_managed_export_dirs(out_root: Path, action: str) -> None:
    """Safely clear previously generated managed cluster folders without touching user files."""
    if not out_root.is_dir():
        return
    manifest_path = out_root / "manifest.csv"
    has_manifest = manifest_path.exists()
    managed_names = _read_manifest_groups(manifest_path)

    for child in list(out_root.iterdir()):
        if not child.is_dir() or child.is_symlink():
            continue
        if not _MANAGED_DIR_RE.match(child.name) and child.name not in managed_names:
            continue
        if action == "symlink":
            for entry in list(child.iterdir()):
                if entry.is_symlink():
                    entry.unlink()
            try:
                child.rmdir()
            except OSError:
                # Non-empty (contains user real files): leave it alone.
                pass
        elif action == "copy" and has_manifest:
            shutil.rmtree(child)


def export_clusters(
    report: dict[str, Any],
    output_dir: Path | str,
    action: str = "symlink",
    clean: bool = True,
) -> dict[str, int]:
    """Export clustered recordings safely via symlink, copy, or manifest only."""
    if action not in {"symlink", "copy", "manifest"}:
        raise ValueError(f"Unsupported export action: {action}")

    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if clean and action in {"symlink", "copy"}:
        _clean_managed_export_dirs(out_root, action)

    # Always write clusters.json and manifest.csv inside output_dir
    json_path = out_root / "clusters.json"
    json_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    csv_path = out_root / "manifest.csv"
    exported_count = 0
    missing_count = 0

    used_folder_names: set[str] = set()
    rows: list[tuple[str, str, str, str]] = []
    for cluster in report.get("clusters", []):
        cid = cluster["id"]
        modality = cluster["modality"]
        base_folder = _sanitize_folder_name(str(cluster.get("name", "")), cid)
        folder = base_folder
        suffix_idx = 2
        while folder in used_folder_names:
            folder = f"{base_folder}_{suffix_idx}"
            suffix_idx += 1
        used_folder_names.add(folder)
        for entry in cluster.get("files", []):
            rows.append((folder, modality, entry["path"], entry["filename"]))

    unclustered = report.get("unclustered", {})
    for modality in ("vocal", "instrumental", "too_short"):
        folder = f"unclustered_{modality}"
        for entry in unclustered.get(modality, []):
            rows.append((folder, modality, entry["path"], entry["filename"]))

    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["group", "modality", "source_path", "filename"])
        for group, modality, src_str, filename in rows:
            writer.writerow([group, modality, src_str, filename])

    if action == "manifest":
        return {"exported": len(rows), "missing": 0}

    for group, _modality, src_str, filename in rows:
        src = Path(src_str)
        if not src.exists():
            missing_count += 1
            continue
        dest_dir = out_root / group
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = _unique_dest_path(dest_dir, filename)
        if action == "symlink":
            os.symlink(src.resolve(), dest)
        else:
            shutil.copy2(src, dest)
        exported_count += 1

    return {"exported": exported_count, "missing": missing_count}
