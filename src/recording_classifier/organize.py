"""Fast batched file organization (in-place or to a target folder) with full undo support."""

from __future__ import annotations

import os
import shutil
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from recording_classifier.cache import FeatureCache, ORIGINAL_LOCATION_GROUP_ID
from recording_classifier.cluster import _sanitize_folder_name


@dataclass(slots=True)
class MovePlanItem:
    src_path: Path
    dst_path: Path
    group_id: str | None
    group_folder: str


def _resolve_group_folders(cache: FeatureCache) -> dict[str, str]:
    groups = cache.list_groups()
    used: set[str] = set()
    mapping: dict[str, str] = {}
    for g in groups:
        base = _sanitize_folder_name(g.name, g.id)
        folder = base
        idx = 2
        while folder in used:
            folder = f"{base}_{idx}"
            idx += 1
        used.add(folder)
        mapping[g.id] = folder
    return mapping


def _unique_planned_path(dest_dir: Path, filename: str, reserved: set[Path]) -> Path:
    candidate = dest_dir / filename
    if not candidate.exists() and not candidate.is_symlink() and candidate not in reserved:
        return candidate
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    idx = 2
    while True:
        candidate = dest_dir / f"{stem}_{idx}{suffix}"
        if (
            not candidate.exists()
            and not candidate.is_symlink()
            and candidate not in reserved
        ):
            return candidate
        idx += 1


def _fast_move(src: Path, dst: Path) -> None:
    """Use atomic os.replace on the same filesystem, falling back to shutil.move across devices."""
    try:
        os.replace(src, dst)
    except OSError:
        shutil.move(str(src), str(dst))


def plan_moves(
    db_path: str | Path,
    source_dir: str | Path,
    target_dir: str | Path | None = None,
    include_unclustered: bool = False,
    use_category_dirs: bool = False,
    include_all_tracked: bool = False,
) -> list[MovePlanItem]:
    """Compute a collision-free move plan for recordings.

    When ``include_all_tracked=False`` (default), considers files inside
    ``source_dir``, ``target_dir``, or any configured category ``target_dir``.
    When ``include_all_tracked=True`` (library relocation), includes all
    existing tracked files in the database regardless of current parent folder.
    Files restored to ``ORIGINAL_LOCATION_GROUP_ID`` are always skipped.
    Original audio filenames are never renamed.
    """
    source_root = (
        Path(source_dir).expanduser().resolve()
        if source_dir is not None and str(source_dir).strip()
        else None
    )
    if not include_all_tracked and (source_root is None or not source_root.is_dir()):
        raise FileNotFoundError(f"Directory does not exist: {source_root}")

    dest_root = (
        Path(target_dir).expanduser().resolve()
        if target_dir is not None and str(target_dir).strip()
        else source_root
    )
    if dest_root is None:
        raise FileNotFoundError("Target directory is required.")

    plan: list[MovePlanItem] = []
    reserved: set[Path] = set()

    with FeatureCache(db_path) as cache:
        folder_map = _resolve_group_folders(cache)
        groups_by_id = {g.id: g for g in cache.list_groups()}
        cats_by_id = {c.id: c for c in cache.list_categories()}
        records = cache.load_all()

        eligible_roots: set[Path] = set()
        if source_root is not None and source_root.is_dir():
            eligible_roots.add(source_root)
        if dest_root.is_dir():
            eligible_roots.add(dest_root)
        for cat in cats_by_id.values():
            if cat.target_dir.strip():
                tdir = Path(cat.target_dir).expanduser().resolve()
                if tdir.is_dir():
                    eligible_roots.add(tdir)

        for rec in records:
            if rec.group_id == ORIGINAL_LOCATION_GROUP_ID:
                continue
            src = Path(rec.path)
            if not src.is_file():
                continue
            src_resolved = src.resolve()
            if not include_all_tracked and not _is_under_any_root(src_resolved, eligible_roots):
                continue

            if rec.group_id and rec.group_id in folder_map:
                grp_folder = folder_map[rec.group_id]
                gid = rec.group_id
                if use_category_dirs:
                    grp = groups_by_id[gid]
                    cat = cats_by_id.get(grp.category_id or grp.modality) or cats_by_id.get(grp.modality)
                    if cat is not None and cat.target_dir.strip():
                        cat_root = Path(cat.target_dir).expanduser().resolve()
                        dest_dir = cat_root / grp_folder
                        label = f"{cat.name}/{grp_folder} → {cat_root}"
                    elif cat is not None:
                        cat_folder = _sanitize_folder_name(cat.name, cat.id)
                        dest_dir = dest_root / cat_folder / grp_folder
                        label = f"{cat_folder}/{grp_folder}"
                    else:
                        dest_dir = dest_root / grp_folder
                        label = grp_folder
                else:
                    dest_dir = dest_root / grp_folder
                    label = grp_folder
            elif include_unclustered:
                unc_folder = f"unclustered_{rec.modality}"
                gid = None
                if use_category_dirs:
                    cat = cats_by_id.get("misc") or cats_by_id.get(rec.modality)
                    if cat is not None and cat.target_dir.strip():
                        cat_root = Path(cat.target_dir).expanduser().resolve()
                        dest_dir = cat_root / unc_folder
                        label = f"{cat.name}/{unc_folder} → {cat_root}"
                    elif cat is not None and cat.id == "misc":
                        cat_folder = _sanitize_folder_name(cat.name, cat.id)
                        dest_dir = dest_root / cat_folder / unc_folder
                        label = f"{cat_folder}/{unc_folder}"
                    else:
                        dest_dir = dest_root / unc_folder
                        label = unc_folder
                else:
                    dest_dir = dest_root / unc_folder
                    label = unc_folder
            else:
                continue

            if src_resolved.parent == dest_dir.resolve():
                continue

            dst = _unique_planned_path(dest_dir, src_resolved.name, reserved)
            reserved.add(dst)
            plan.append(
                MovePlanItem(
                    src_path=src_resolved,
                    dst_path=dst,
                    group_id=gid,
                    group_folder=label,
                )
            )

    return plan


# Backwards-compatible alias
plan_in_place_moves = plan_moves


def _ensure_dir_tracked(
    target_dir: Path, created_global: set[Path], record_list: list[str]
) -> None:
    """Create `target_dir` and record every newly created directory for clean undo."""
    if target_dir.exists():
        return
    missing: list[Path] = []
    cur = target_dir
    while not cur.exists() and cur != cur.parent:
        missing.append(cur)
        cur = cur.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    for d in reversed(missing):
        if d not in created_global:
            created_global.add(d)
            record_list.append(str(d))


def apply_moves(
    db_path: str | Path,
    source_dir: str | Path,
    target_dir: str | Path | None = None,
    include_unclustered: bool = False,
    use_category_dirs: bool = False,
    on_progress: Callable[[int, int, str], None] | None = None,
    cancel_event: threading.Event | None = None,
    commit_batch_size: int = 200,
    include_all_tracked: bool = False,
) -> dict[str, Any]:
    """Move recordings into group subfolders with batched SQLite updates and undo logging."""
    source_root = (
        Path(source_dir).expanduser().resolve()
        if source_dir is not None and str(source_dir).strip()
        else None
    )
    dest_root = (
        Path(target_dir).expanduser().resolve()
        if target_dir is not None and str(target_dir).strip()
        else source_root
    )
    plan = plan_moves(
        db_path,
        source_root if source_root is not None else "",
        target_dir=dest_root,
        include_unclustered=include_unclustered,
        use_category_dirs=use_category_dirs,
        include_all_tracked=include_all_tracked,
    )
    if not plan:
        return {
            "batch_id": None,
            "moved": 0,
            "cancelled": False,
            "root_dir": str(dest_root),
            "disk_moves": [],
            "created_dirs": [],
        }

    total = len(plan)
    stride = 1 if total <= 200 else 10
    logged_items: list[tuple[str, str, list[str]]] = []
    pending_pairs: list[tuple[str, str]] = []
    created_global: set[Path] = set()
    cancelled = False

    with FeatureCache(db_path) as cache:
        for idx, item in enumerate(plan, start=1):
            if cancel_event is not None and cancel_event.is_set():
                cancelled = True
                break
            if not item.src_path.is_file():
                continue

            created_for_item: list[str] = []
            _ensure_dir_tracked(item.dst_path.parent, created_global, created_for_item)

            _fast_move(item.src_path, item.dst_path)
            src_s = str(item.src_path)
            dst_s = str(item.dst_path)
            pending_pairs.append((src_s, dst_s))
            logged_items.append((src_s, dst_s, created_for_item))

            if len(pending_pairs) >= commit_batch_size:
                cache.bulk_update_recording_paths(pending_pairs)
                pending_pairs.clear()

            if on_progress is not None and (idx % stride == 0 or idx == total):
                on_progress(idx, total, item.src_path.name)

        if pending_pairs:
            cache.bulk_update_recording_paths(pending_pairs)
            pending_pairs.clear()

        if not logged_items:
            return {
                "batch_id": None,
                "moved": 0,
                "cancelled": cancelled,
                "root_dir": str(dest_root),
                "disk_moves": [],
                "created_dirs": [],
            }

        batch_id = cache.record_move_batch(str(dest_root), logged_items)
        cache.record_auto_classified_paths(
            [(src, dst) for src, dst, _ in logged_items]
        )

    return {
        "batch_id": batch_id,
        "moved": len(logged_items),
        "cancelled": cancelled,
        "root_dir": str(dest_root),
        "disk_moves": [(src, dst) for src, dst, _ in logged_items],
        "created_dirs": [str(d) for d in created_global],
    }


# Backwards-compatible alias
apply_in_place_moves = apply_moves


def undo_last_move(
    db_path: str | Path,
    on_progress: Callable[[int, int, str], None] | None = None,
    commit_batch_size: int = 200,
) -> dict[str, Any]:
    """Undo the most recent active move batch, restoring paths and cleaning empty folders."""
    restored = 0
    missing = 0
    all_created_dirs: set[str] = set()
    pending_pairs: list[tuple[str, str]] = []

    with FeatureCache(db_path) as cache:
        latest = cache.get_latest_active_move_batch()
        if latest is None:
            return {"batch_id": None, "restored": 0, "missing": 0}

        batch, items = latest
        total = len(items)
        stride = 1 if total <= 200 else 10

        for idx, item in enumerate(reversed(items), start=1):
            for d in item.created_dirs:
                all_created_dirs.add(d)
            dst = Path(item.dst_path)
            src = Path(item.src_path)
            if not dst.is_file():
                missing += 1
                if on_progress is not None and (idx % stride == 0 or idx == total):
                    on_progress(idx, total, dst.name)
                continue
            src.parent.mkdir(parents=True, exist_ok=True)
            _fast_move(dst, src)
            pending_pairs.append((str(dst), str(src)))
            restored += 1

            if len(pending_pairs) >= commit_batch_size:
                cache.bulk_update_recording_paths(pending_pairs)
                pending_pairs.clear()

            if on_progress is not None and (idx % stride == 0 or idx == total):
                on_progress(idx, total, src.name)

        if pending_pairs:
            cache.bulk_update_recording_paths(pending_pairs)
            pending_pairs.clear()

        # Remove newly created folders only if empty (deepest first).
        for dir_str in sorted(all_created_dirs, key=len, reverse=True):
            try:
                Path(dir_str).rmdir()
            except OSError:
                pass

        cache.mark_move_batch_undone(batch.id)

    return {"batch_id": batch.id, "restored": restored, "missing": missing}


def _is_under_any_root(path: Path, roots: set[Path]) -> bool:
    for root in roots:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            continue
    return False


def _cleanup_empty_dirs(dirs: set[Path], protected_roots: set[Path]) -> None:
    for d in sorted(dirs, key=lambda p: len(str(p)), reverse=True):
        if d in protected_roots:
            continue
        if not _is_under_any_root(d, protected_roots):
            continue
        cur = d
        while cur not in protected_roots and _is_under_any_root(cur, protected_roots):
            try:
                cur.rmdir()
                cur = cur.parent
            except OSError:
                break


def sync_groups_on_disk(
    db_path: str | Path,
    group_ids: set[str] | list[str],
    organized_root: str | Path,
    use_category_dirs: bool = True,
    extra_source_roots: list[str | Path] | None = None,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Sync disk folders/files for specific groups inside an already-organized root.

    Moves files belonging to ``group_ids`` that reside inside ``organized_root``,
    any configured category ``target_dir``, or any ``extra_source_roots``.
    Returns ``(disk_moves, created_dirs)`` for Undo/Redo.
    """
    if not group_ids or not str(organized_root or "").strip():
        return [], []
    root = Path(organized_root).expanduser().resolve()
    if not root.is_dir():
        return [], []

    target_gids = {str(gid) for gid in group_ids if gid}
    if not target_gids:
        return [], []

    disk_moves: list[tuple[str, str]] = []
    created_global: set[Path] = set()
    created_list: list[str] = []
    old_parents: set[Path] = set()
    reserved: set[Path] = set()

    with FeatureCache(db_path) as cache:
        folder_map = _resolve_group_folders(cache)
        groups_by_id = {g.id: g for g in cache.list_groups()}
        cats_by_id = {c.id: c for c in cache.list_categories()}

        managed_roots: set[Path] = {root}
        for c in cats_by_id.values():
            if c.target_dir.strip():
                tdir = Path(c.target_dir).expanduser().resolve()
                if tdir.is_dir():
                    managed_roots.add(tdir)

        source_roots: set[Path] = set(managed_roots)
        for extra in extra_source_roots or ():
            if extra and str(extra).strip():
                eroot = Path(extra).expanduser().resolve()
                if eroot.is_dir():
                    source_roots.add(eroot)

        for gid in target_gids:
            if gid == ORIGINAL_LOCATION_GROUP_ID:
                continue
            grp = groups_by_id.get(gid)
            if grp is None or gid not in folder_map:
                continue
            grp_folder = folder_map[gid]
            if use_category_dirs:
                cat = cats_by_id.get(grp.category_id or grp.modality) or cats_by_id.get(grp.modality)
                if cat is not None and cat.target_dir.strip():
                    dest_dir = Path(cat.target_dir).expanduser().resolve() / grp_folder
                elif cat is not None:
                    cat_folder = _sanitize_folder_name(cat.name, cat.id)
                    dest_dir = root / cat_folder / grp_folder
                else:
                    dest_dir = root / grp_folder
            else:
                dest_dir = root / grp_folder

            for rec in cache.load_by_group(gid):
                src = Path(rec.path)
                if not src.is_file():
                    continue
                src_resolved = src.resolve()
                if not _is_under_any_root(src_resolved, source_roots):
                    continue
                if src_resolved.parent == dest_dir.resolve():
                    continue
                _ensure_dir_tracked(dest_dir, created_global, created_list)
                dst = _unique_planned_path(dest_dir, src_resolved.name, reserved)
                reserved.add(dst)
                old_parents.add(src_resolved.parent)
                _fast_move(src_resolved, dst)
                disk_moves.append((str(src_resolved), str(dst)))

        if disk_moves:
            cache.bulk_update_recording_paths(disk_moves)
            cache.record_auto_classified_paths(disk_moves)
            _cleanup_empty_dirs(old_parents, managed_roots)

    return disk_moves, created_list
