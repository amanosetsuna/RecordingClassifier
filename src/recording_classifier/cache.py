"""SQLite-backed incremental feature cache, persistent song groups, and move history."""

from __future__ import annotations

import io
import json
import re
import sqlite3
import time
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _serialize_array(arr: np.ndarray, dtype: np.dtype | type = np.float16) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(arr, dtype=dtype), allow_pickle=False)
    return zlib.compress(buf.getvalue(), level=6)


def _deserialize_array(blob: bytes | None, dtype: np.dtype | type = np.float32) -> np.ndarray:
    if not blob:
        return np.zeros(0, dtype=dtype)
    raw = zlib.decompress(blob)
    buf = io.BytesIO(raw)
    arr = np.load(buf, allow_pickle=False)
    return np.asarray(arr, dtype=dtype)


@dataclass(slots=True)
class RecordingRecord:
    path: str
    file_hash: str
    size_bytes: int
    mtime: float
    original_duration: float
    active_duration: float
    modality: str  # "instrumental", "vocal", or "too_short"
    modality_score: float
    transcript: str
    normalized_lyrics: str
    chroma_events: np.ndarray
    coarse_vec: np.ndarray
    updated_at: float
    group_id: str | None = None
    assignment_source: str = "auto"
    speech_type: str = ""
    original_path: str = ""
    auto_classified_path: str = ""
    auto_group_id: str = ""


ORIGINAL_LOCATION_GROUP_ID = "grp_original_location"


@dataclass(slots=True)
class CategoryRecord:
    id: str
    name: str
    strategy: str  # "vocal" or "instrumental"
    target_dir: str
    is_builtin: bool
    created_at: float
    updated_at: float


@dataclass(slots=True)
class GroupRecord:
    id: str
    modality: str
    name: str
    created_at: float
    updated_at: float
    category_id: str = ""


@dataclass(slots=True)
class MoveBatchRecord:
    id: int
    root_dir: str
    created_at: float
    undone_at: float | None
    item_count: int


@dataclass(slots=True)
class MoveItemRecord:
    id: int
    batch_id: int
    src_path: str
    dst_path: str
    created_dirs: list[str]


class FeatureCache:
    """Persistent SQLite cache storing features, song groups, and move history."""

    def __init__(self, db_path: Path | str = "recordings_cache.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS recordings (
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
                    updated_at REAL NOT NULL,
                    group_id TEXT DEFAULT NULL,
                    assignment_source TEXT NOT NULL DEFAULT 'auto',
                    speech_type TEXT NOT NULL DEFAULT ''
                )
                """
            )
            # Backwards-compatible migration for existing databases.
            cols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(recordings)").fetchall()
            }
            if "group_id" not in cols:
                self._conn.execute(
                    "ALTER TABLE recordings ADD COLUMN group_id TEXT DEFAULT NULL"
                )
            if "assignment_source" not in cols:
                self._conn.execute(
                    "ALTER TABLE recordings ADD COLUMN assignment_source TEXT NOT NULL DEFAULT 'auto'"
                )
            if "speech_type" not in cols:
                self._conn.execute(
                    "ALTER TABLE recordings ADD COLUMN speech_type TEXT NOT NULL DEFAULT ''"
                )
            if "original_path" not in cols:
                self._conn.execute(
                    "ALTER TABLE recordings ADD COLUMN original_path TEXT NOT NULL DEFAULT ''"
                )
            if "auto_classified_path" not in cols:
                self._conn.execute(
                    "ALTER TABLE recordings ADD COLUMN auto_classified_path TEXT NOT NULL DEFAULT ''"
                )
            if "auto_group_id" not in cols:
                self._conn.execute(
                    "ALTER TABLE recordings ADD COLUMN auto_group_id TEXT NOT NULL DEFAULT ''"
                )

            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_recordings_hash ON recordings(file_hash)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_recordings_group ON recordings(group_id)"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS categories (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    strategy TEXT NOT NULL DEFAULT 'instrumental',
                    target_dir TEXT NOT NULL DEFAULT '',
                    is_builtin INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            now = time.time()
            self._conn.execute(
                """
                INSERT OR IGNORE INTO categories (id, name, strategy, target_dir, is_builtin, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("vocal", "Vocal", "vocal", "", 1, now, now),
            )
            self._conn.execute(
                """
                INSERT OR IGNORE INTO categories (id, name, strategy, target_dir, is_builtin, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("instrumental", "Instrumental", "instrumental", "", 1, now, now),
            )
            self._conn.execute(
                """
                INSERT OR IGNORE INTO categories (id, name, strategy, target_dir, is_builtin, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("speech", "Speech", "vocal", "", 1, now, now),
            )
            self._conn.execute(
                "UPDATE categories SET name = 'Speech' WHERE id = 'speech' AND name = 'Speech / Narration'"
            )
            # Remove deprecated built-in conversation category (migrate any groups to speech).
            conv_row = self._conn.execute(
                "SELECT is_builtin FROM categories WHERE id = 'conversation'"
            ).fetchone()
            if conv_row is not None and int(conv_row["is_builtin"]) == 1:
                self._conn.execute(
                    "UPDATE groups SET category_id = 'speech' WHERE category_id = 'conversation'"
                )
                self._conn.execute("DELETE FROM categories WHERE id = 'conversation'")
            self._conn.execute(
                """
                INSERT OR IGNORE INTO categories (id, name, strategy, target_dir, is_builtin, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("misc", "Miscellaneous", "instrumental", "", 1, now, now),
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS groups (
                    id TEXT PRIMARY KEY,
                    modality TEXT NOT NULL,
                    name TEXT NOT NULL DEFAULT '',
                    category_id TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            gcols = {
                row["name"]
                for row in self._conn.execute("PRAGMA table_info(groups)").fetchall()
            }
            if "category_id" not in gcols:
                self._conn.execute(
                    "ALTER TABLE groups ADD COLUMN category_id TEXT NOT NULL DEFAULT ''"
                )
            self._conn.execute(
                "UPDATE groups SET category_id = modality WHERE category_id = ''"
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS group_counters (
                    modality TEXT PRIMARY KEY,
                    next_num INTEGER NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS move_batches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    root_dir TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    undone_at REAL DEFAULT NULL,
                    item_count INTEGER NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS move_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id INTEGER NOT NULL,
                    src_path TEXT NOT NULL,
                    dst_path TEXT NOT NULL,
                    created_dirs TEXT NOT NULL DEFAULT '[]'
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS history_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    current_index INTEGER NOT NULL DEFAULT 0,
                    steps_json TEXT NOT NULL DEFAULT '[]',
                    updated_at REAL NOT NULL DEFAULT 0
                )
                """
            )
            self._backfill_path_history()

    def _backfill_path_history(self) -> None:
        """Idempotently backfill original_path and auto_classified_path for existing rows."""
        missing = self._conn.execute(
            "SELECT path FROM recordings WHERE original_path = ''"
        ).fetchall()
        if not missing:
            return
        move_rows = self._conn.execute(
            "SELECT src_path, dst_path FROM move_items ORDER BY id ASC"
        ).fetchall()
        src_by_dst: dict[str, str] = {}
        for mr in move_rows:
            dst = str(mr["dst_path"])
            src = str(mr["src_path"])
            if dst not in src_by_dst:
                src_by_dst[dst] = src

        def _trace_origin(cur: str) -> str:
            seen: set[str] = set()
            origin = cur
            while origin in src_by_dst and origin not in seen:
                seen.add(origin)
                origin = src_by_dst[origin]
            return origin

        updates: list[tuple[str, str, str]] = []
        for row in missing:
            cur_path = str(row["path"])
            origin = _trace_origin(cur_path)
            auto_path = cur_path if origin != cur_path else ""
            updates.append((origin, auto_path, cur_path))
        self._conn.executemany(
            """
            UPDATE recordings
            SET original_path = ?,
                auto_classified_path = CASE
                    WHEN auto_classified_path != '' THEN auto_classified_path
                    ELSE ?
                END
            WHERE path = ? AND original_path = ''
            """,
            updates,
        )
        self._conn.execute(
            """
            UPDATE recordings
            SET auto_group_id = group_id
            WHERE auto_group_id = '' AND group_id IS NOT NULL AND group_id != ?
            """,
            (ORIGINAL_LOCATION_GROUP_ID,),
        )

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> FeatureCache:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> RecordingRecord:
        events = _deserialize_array(row["chroma_events"], dtype=np.float32)
        if events.size == 0:
            events = np.zeros((0, 12), dtype=np.float32)
        coarse = _deserialize_array(row["coarse_vec"], dtype=np.float32)
        if coarse.size == 0:
            coarse = np.zeros(300, dtype=np.float32)
        keys = row.keys()
        return RecordingRecord(
            path=row["path"],
            file_hash=row["file_hash"],
            size_bytes=int(row["size_bytes"]),
            mtime=float(row["mtime"]),
            original_duration=float(row["original_duration"]),
            active_duration=float(row["active_duration"]),
            modality=row["modality"],
            modality_score=float(row["modality_score"]),
            transcript=row["transcript"],
            normalized_lyrics=row["normalized_lyrics"],
            chroma_events=events,
            coarse_vec=coarse,
            updated_at=float(row["updated_at"]),
            group_id=row["group_id"] if "group_id" in keys else None,
            assignment_source=row["assignment_source"] if "assignment_source" in keys else "auto",
            speech_type=row["speech_type"] if "speech_type" in keys else "",
            original_path=(row["original_path"] if "original_path" in keys else "") or row["path"],
            auto_classified_path=row["auto_classified_path"] if "auto_classified_path" in keys else "",
            auto_group_id=row["auto_group_id"] if "auto_group_id" in keys else "",
        )

    def get(self, path: str | Path) -> RecordingRecord | None:
        row = self._conn.execute(
            "SELECT * FROM recordings WHERE path = ?",
            (str(path),),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def is_up_to_date(self, path: str | Path, file_hash: str) -> bool:
        row = self._conn.execute(
            "SELECT file_hash FROM recordings WHERE path = ?",
            (str(path),),
        ).fetchone()
        return row is not None and row["file_hash"] == file_hash

    def find_by_hash(self, file_hash: str) -> RecordingRecord | None:
        row = self._conn.execute(
            "SELECT * FROM recordings WHERE file_hash = ? ORDER BY updated_at DESC LIMIT 1",
            (file_hash,),
        ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def delete(self, path: str | Path) -> None:
        with self._conn:
            self._conn.execute(
                "DELETE FROM recordings WHERE path = ?",
                (str(path),),
            )

    def upsert(self, record: RecordingRecord) -> None:
        events_blob = (
            _serialize_array(record.chroma_events, dtype=np.float16)
            if record.chroma_events.size > 0
            else None
        )
        coarse_blob = (
            _serialize_array(record.coarse_vec, dtype=np.float32)
            if record.coarse_vec.size > 0
            else None
        )
        now = record.updated_at if record.updated_at > 0 else time.time()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO recordings (
                    path, file_hash, size_bytes, mtime,
                    original_duration, active_duration,
                    modality, modality_score,
                    transcript, normalized_lyrics,
                    chroma_events, coarse_vec, updated_at,
                    group_id, assignment_source, speech_type,
                    original_path, auto_classified_path, auto_group_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    file_hash = excluded.file_hash,
                    size_bytes = excluded.size_bytes,
                    mtime = excluded.mtime,
                    original_duration = excluded.original_duration,
                    active_duration = excluded.active_duration,
                    modality = excluded.modality,
                    modality_score = excluded.modality_score,
                    transcript = excluded.transcript,
                    normalized_lyrics = excluded.normalized_lyrics,
                    chroma_events = excluded.chroma_events,
                    coarse_vec = excluded.coarse_vec,
                    updated_at = excluded.updated_at,
                    group_id = excluded.group_id,
                    assignment_source = excluded.assignment_source,
                    speech_type = excluded.speech_type,
                    original_path = CASE
                        WHEN recordings.original_path != '' THEN recordings.original_path
                        ELSE excluded.original_path
                    END,
                    auto_classified_path = CASE
                        WHEN recordings.auto_classified_path != '' THEN recordings.auto_classified_path
                        ELSE excluded.auto_classified_path
                    END,
                    auto_group_id = CASE
                        WHEN recordings.auto_group_id != '' THEN recordings.auto_group_id
                        ELSE excluded.auto_group_id
                    END
                """,
                (
                    str(record.path),
                    record.file_hash,
                    int(record.size_bytes),
                    float(record.mtime),
                    float(record.original_duration),
                    float(record.active_duration),
                    record.modality,
                    float(record.modality_score),
                    record.transcript,
                    record.normalized_lyrics,
                    events_blob,
                    coarse_blob,
                    float(now),
                    record.group_id,
                    record.assignment_source or "auto",
                    record.speech_type or "",
                    str(record.original_path or record.path),
                    str(record.auto_classified_path or ""),
                    str(record.auto_group_id or ""),
                ),
            )

    def update_recording_path(self, old_path: str | Path, new_path: str | Path) -> None:
        self.bulk_update_recording_paths([(str(old_path), str(new_path))])

    def bulk_update_recording_paths(self, pairs: list[tuple[str, str]]) -> None:
        """Update many recording paths inside a single SQLite transaction."""
        filtered = [(str(old), str(new)) for old, new in pairs if str(old) != str(new)]
        if not filtered:
            return
        now = time.time()
        src_set = {old for old, _ in filtered}
        dst_set = {new for _, new in filtered}
        conflicting_dsts = dst_set - src_set
        overlap = src_set & dst_set

        with self._conn:
            if conflicting_dsts:
                self._conn.executemany(
                    "DELETE FROM recordings WHERE path = ?",
                    [(dst,) for dst in conflicting_dsts],
                )
            if overlap:
                # Two-phase rename prevents UNIQUE collisions on cyclic/swapped moves.
                tmp_pairs = [
                    (old, f"__moving_tmp_{idx}__::{new}")
                    for idx, (old, new) in enumerate(filtered)
                ]
                self._conn.executemany(
                    "UPDATE recordings SET path = ?, updated_at = ? WHERE path = ?",
                    [(tmp, now, old) for old, tmp in tmp_pairs],
                )
                self._conn.executemany(
                    "UPDATE recordings SET path = ?, updated_at = ? WHERE path = ?",
                    [(new, now, tmp) for (_, new), (_, tmp) in zip(filtered, tmp_pairs)],
                )
            else:
                self._conn.executemany(
                    "UPDATE recordings SET path = ?, updated_at = ? WHERE path = ?",
                    [(new, now, old) for old, new in filtered],
                )

    def set_recording_group(
        self, path: str | Path, group_id: str | None, source: str = "manual"
    ) -> None:
        with self._conn:
            if source == "auto" and group_id and group_id != ORIGINAL_LOCATION_GROUP_ID:
                self._conn.execute(
                    """
                    UPDATE recordings
                    SET group_id = ?,
                        assignment_source = ?,
                        auto_group_id = CASE WHEN auto_group_id != '' THEN auto_group_id ELSE ? END
                    WHERE path = ?
                    """,
                    (group_id, source, group_id, str(path)),
                )
            else:
                self._conn.execute(
                    "UPDATE recordings SET group_id = ?, assignment_source = ? WHERE path = ?",
                    (group_id, source, str(path)),
                )

    def bulk_set_group(
        self, paths: list[str], group_id: str | None, source: str = "auto"
    ) -> None:
        if not paths:
            return
        with self._conn:
            if source == "auto" and group_id and group_id != ORIGINAL_LOCATION_GROUP_ID:
                self._conn.executemany(
                    """
                    UPDATE recordings
                    SET group_id = ?,
                        assignment_source = ?,
                        auto_group_id = CASE WHEN auto_group_id != '' THEN auto_group_id ELSE ? END
                    WHERE path = ?
                    """,
                    [(group_id, source, group_id, p) for p in paths],
                )
            else:
                self._conn.executemany(
                    "UPDATE recordings SET group_id = ?, assignment_source = ? WHERE path = ?",
                    [(group_id, source, p) for p in paths],
                )

    def _sync_counter_locked(self, _key: str = "grp") -> int:
        row = self._conn.execute(
            "SELECT next_num FROM group_counters WHERE modality = 'grp'",
        ).fetchone()
        next_num = int(row["next_num"]) if row is not None else 1

        existing = self._conn.execute(
            "SELECT id FROM groups WHERE id LIKE 'grp_%'",
        ).fetchall()
        for r in existing:
            parts = str(r["id"]).split("_")
            if parts and parts[-1].isdigit():
                next_num = max(next_num, int(parts[-1]) + 1)
        return next_num

    def next_group_id(self, modality: str = "", timestamp: float | None = None) -> str:
        ts = time.time() if timestamp is None else float(timestamp)
        stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(ts))
        with self._conn:
            num = self._sync_counter_locked("grp")
            self._conn.execute(
                """
                INSERT INTO group_counters (modality, next_num) VALUES ('grp', ?)
                ON CONFLICT(modality) DO UPDATE SET next_num = excluded.next_num
                """,
                (num + 1,),
            )
            return f"grp_{stamp}_{num:03d}"

    def get_or_create_misc_group(self) -> GroupRecord:
        row = self._conn.execute(
            """
            SELECT * FROM groups
            WHERE category_id = 'misc'
            ORDER BY CASE WHEN name = 'Miscellaneous' THEN 0 ELSE 1 END, created_at ASC
            LIMIT 1
            """
        ).fetchone()
        if row is not None:
            return GroupRecord(
                id=row["id"],
                modality=row["modality"],
                name=row["name"],
                category_id=row["category_id"] or "misc",
                created_at=float(row["created_at"]),
                updated_at=float(row["updated_at"]),
            )
        return self.create_group(
            modality="instrumental",
            name="Miscellaneous",
            category_id="misc",
        )

    def get_or_create_original_location_group(self) -> GroupRecord:
        existing = self.get_group(ORIGINAL_LOCATION_GROUP_ID)
        if existing is not None:
            return existing
        now = time.time()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO groups (id, modality, name, category_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ORIGINAL_LOCATION_GROUP_ID, "instrumental", "Original Location", "misc", now, now),
            )
        return GroupRecord(
            id=ORIGINAL_LOCATION_GROUP_ID,
            modality="instrumental",
            name="Original Location",
            category_id="misc",
            created_at=now,
            updated_at=now,
        )

    def restore_group_if_missing(self, group_id: str, modality: str = "vocal") -> GroupRecord:
        existing = self.get_group(group_id)
        if existing is not None:
            return existing
        now = time.time()
        mod = modality if modality in ("vocal", "instrumental") else "instrumental"
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO groups (id, modality, name, category_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (group_id, mod, "", mod, now, now),
            )
        return GroupRecord(
            id=group_id,
            modality=mod,
            name="",
            category_id=mod,
            created_at=now,
            updated_at=now,
        )

    def consolidate_unclustered_to_misc(self) -> int:
        """Assign all recordings with NULL or dangling group_id to the Miscellaneous group."""
        valid_ids = {
            r["id"] for r in self._conn.execute("SELECT id FROM groups").fetchall()
        }
        rows = self._conn.execute(
            "SELECT path, group_id FROM recordings"
        ).fetchall()
        to_move = [
            r["path"]
            for r in rows
            if not r["group_id"] or r["group_id"] not in valid_ids
        ]
        if not to_move:
            return 0
        misc = self.get_or_create_misc_group()
        with self._conn:
            self._conn.executemany(
                "UPDATE recordings SET group_id = ?, assignment_source = 'auto' WHERE path = ?",
                [(misc.id, p) for p in to_move],
            )
        return len(to_move)

    def migrate_legacy_group_ids(self) -> dict[str, str]:
        """Rename legacy vocal_NNN / instrumental_NNN IDs to neutral grp_YYYYMMDD_HHMMSS_NNN."""
        legacy_re = re.compile(r"^(?:vocal|instrumental)_\d+$")
        rows = self._conn.execute(
            "SELECT id, modality, name, category_id, created_at, updated_at FROM groups ORDER BY created_at ASC, id ASC"
        ).fetchall()
        targets = [r for r in rows if legacy_re.match(str(r["id"]))]
        if not targets:
            return {}

        mapping: dict[str, str] = {}
        with self._conn:
            num = self._sync_counter_locked("grp")
            for r in targets:
                old_id = str(r["id"])
                ts = float(r["created_at"]) if r["created_at"] else time.time()
                stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(ts))
                new_id = f"grp_{stamp}_{num:03d}"
                num += 1
                self._conn.execute(
                    "UPDATE groups SET id = ? WHERE id = ?",
                    (new_id, old_id),
                )
                self._conn.execute(
                    "UPDATE recordings SET group_id = ? WHERE group_id = ?",
                    (new_id, old_id),
                )
                mapping[old_id] = new_id
            self._conn.execute(
                """
                INSERT INTO group_counters (modality, next_num) VALUES ('grp', ?)
                ON CONFLICT(modality) DO UPDATE SET next_num = excluded.next_num
                """,
                (num,),
            )
        return mapping

    def list_categories(self) -> list[CategoryRecord]:
        rows = self._conn.execute(
            "SELECT * FROM categories ORDER BY is_builtin DESC, id ASC"
        ).fetchall()
        return [
            CategoryRecord(
                id=r["id"],
                name=r["name"],
                strategy=r["strategy"],
                target_dir=r["target_dir"],
                is_builtin=bool(r["is_builtin"]),
                created_at=float(r["created_at"]),
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        ]

    def get_category(self, cat_id: str) -> CategoryRecord | None:
        r = self._conn.execute(
            "SELECT * FROM categories WHERE id = ?", (cat_id,)
        ).fetchone()
        if r is None:
            return None
        return CategoryRecord(
            id=r["id"],
            name=r["name"],
            strategy=r["strategy"],
            target_dir=r["target_dir"],
            is_builtin=bool(r["is_builtin"]),
            created_at=float(r["created_at"]),
            updated_at=float(r["updated_at"]),
        )

    def create_category(
        self,
        name: str,
        strategy: str = "instrumental",
        target_dir: str = "",
        cat_id: str | None = None,
    ) -> CategoryRecord:
        cleaned_name = (name or "").strip()
        if not cleaned_name:
            raise ValueError("Category name cannot be empty")
        if strategy not in {"vocal", "instrumental"}:
            raise ValueError(f"Unsupported strategy: {strategy}")
        now = time.time()
        with self._conn:
            if cat_id is None:
                row = self._conn.execute(
                    "SELECT next_num FROM group_counters WHERE modality = 'cat'"
                ).fetchone()
                next_num = int(row["next_num"]) if row is not None else 1
                existing = self._conn.execute(
                    "SELECT id FROM categories WHERE id LIKE 'cat_%'"
                ).fetchall()
                for r in existing:
                    suf = str(r["id"])[4:]
                    if suf.isdigit():
                        next_num = max(next_num, int(suf) + 1)
                cid = f"cat_{next_num:03d}"
                self._conn.execute(
                    """
                    INSERT INTO group_counters (modality, next_num) VALUES ('cat', ?)
                    ON CONFLICT(modality) DO UPDATE SET next_num = excluded.next_num
                    """,
                    (next_num + 1,),
                )
            else:
                cid = cat_id
            cleaned_dir = (target_dir or "").strip()
            self._conn.execute(
                """
                INSERT INTO categories (id, name, strategy, target_dir, is_builtin, created_at, updated_at)
                VALUES (?, ?, ?, ?, 0, ?, ?)
                """,
                (cid, cleaned_name, strategy, cleaned_dir, now, now),
            )
        return CategoryRecord(
            id=cid,
            name=cleaned_name,
            strategy=strategy,
            target_dir=cleaned_dir,
            is_builtin=False,
            created_at=now,
            updated_at=now,
        )

    def update_category(
        self,
        cat_id: str,
        name: str | None = None,
        strategy: str | None = None,
        target_dir: str | None = None,
    ) -> CategoryRecord:
        existing = self.get_category(cat_id)
        if existing is None:
            raise KeyError(f"Category not found: {cat_id}")
        new_name = existing.name if name is None else (name.strip() or existing.name)
        new_strategy = existing.strategy
        if not existing.is_builtin and strategy is not None:
            if strategy not in {"vocal", "instrumental"}:
                raise ValueError(f"Unsupported strategy: {strategy}")
            new_strategy = strategy
        new_dir = existing.target_dir if target_dir is None else target_dir.strip()
        now = time.time()
        with self._conn:
            self._conn.execute(
                """
                UPDATE categories
                SET name = ?, strategy = ?, target_dir = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_name, new_strategy, new_dir, now, cat_id),
            )
        return CategoryRecord(
            id=existing.id,
            name=new_name,
            strategy=new_strategy,
            target_dir=new_dir,
            is_builtin=existing.is_builtin,
            created_at=existing.created_at,
            updated_at=now,
        )

    def delete_category(self, cat_id: str) -> None:
        existing = self.get_category(cat_id)
        if existing is None:
            raise KeyError(f"Category not found: {cat_id}")
        if existing.is_builtin:
            raise ValueError(f"Cannot delete built-in category: {cat_id}")
        now = time.time()
        with self._conn:
            self._conn.execute(
                "UPDATE groups SET category_id = modality, updated_at = ? WHERE category_id = ?",
                (now, cat_id),
            )
            self._conn.execute("DELETE FROM categories WHERE id = ?", (cat_id,))

    def set_group_category(self, group_id: str, category_id: str) -> GroupRecord:
        grp = self.get_group(group_id)
        if grp is None:
            raise KeyError(f"Group not found: {group_id}")
        if self.get_category(category_id) is None:
            raise KeyError(f"Category not found: {category_id}")
        now = time.time()
        with self._conn:
            self._conn.execute(
                "UPDATE groups SET category_id = ?, updated_at = ? WHERE id = ?",
                (category_id, now, group_id),
            )
        return GroupRecord(
            id=grp.id,
            modality=grp.modality,
            name=grp.name,
            category_id=category_id,
            created_at=grp.created_at,
            updated_at=now,
        )

    def set_group_modality(
        self,
        group_id: str,
        modality: str,
        category_id: str | None = None,
    ) -> GroupRecord:
        grp = self.get_group(group_id)
        if grp is None:
            raise KeyError(f"Group not found: {group_id}")
        new_cat = category_id if category_id is not None else grp.category_id or modality
        if self.get_category(new_cat) is None:
            raise KeyError(f"Category not found: {new_cat}")
        now = time.time()
        with self._conn:
            self._conn.execute(
                "UPDATE groups SET modality = ?, category_id = ?, updated_at = ? WHERE id = ?",
                (modality, new_cat, now, group_id),
            )
        return GroupRecord(
            id=grp.id,
            modality=modality,
            name=grp.name,
            category_id=new_cat,
            created_at=grp.created_at,
            updated_at=now,
        )

    def create_group(
        self,
        modality: str,
        name: str = "",
        group_id: str | None = None,
        category_id: str | None = None,
    ) -> GroupRecord:
        gid = group_id or self.next_group_id(modality)
        cat_id = category_id or modality
        now = time.time()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO groups (id, modality, name, category_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    modality = excluded.modality,
                    updated_at = excluded.updated_at
                """,
                (gid, modality, (name or "").strip(), cat_id, now, now),
            )
            # Keep counter strictly ahead of any explicitly inserted ID.
            num = self._sync_counter_locked(modality)
            self._conn.execute(
                """
                INSERT INTO group_counters (modality, next_num) VALUES (?, ?)
                ON CONFLICT(modality) DO UPDATE SET next_num = excluded.next_num
                """,
                (modality, num),
            )
        return GroupRecord(
            id=gid,
            modality=modality,
            name=(name or "").strip(),
            category_id=cat_id,
            created_at=now,
            updated_at=now,
        )

    def list_groups(self) -> list[GroupRecord]:
        rows = self._conn.execute("SELECT * FROM groups ORDER BY id").fetchall()
        return [
            GroupRecord(
                id=r["id"],
                modality=r["modality"],
                name=r["name"],
                category_id=r["category_id"] or r["modality"],
                created_at=float(r["created_at"]),
                updated_at=float(r["updated_at"]),
            )
            for r in rows
        ]

    def get_group(self, group_id: str) -> GroupRecord | None:
        r = self._conn.execute("SELECT * FROM groups WHERE id = ?", (group_id,)).fetchone()
        if r is None:
            return None
        return GroupRecord(
            id=r["id"],
            modality=r["modality"],
            name=r["name"],
            category_id=r["category_id"] or r["modality"],
            created_at=float(r["created_at"]),
            updated_at=float(r["updated_at"]),
        )

    def rename_group(self, group_id: str, new_name: str) -> GroupRecord:
        existing = self.get_group(group_id)
        if existing is None:
            raise KeyError(f"Group not found: {group_id}")
        cleaned = (new_name or "").strip()
        now = time.time()
        with self._conn:
            self._conn.execute(
                "UPDATE groups SET name = ?, updated_at = ? WHERE id = ?",
                (cleaned, now, group_id),
            )
        return GroupRecord(
            id=existing.id,
            modality=existing.modality,
            name=cleaned,
            category_id=existing.category_id,
            created_at=existing.created_at,
            updated_at=now,
        )

    def merge_groups(self, source_id: str, target_id: str) -> None:
        if source_id == target_id:
            raise ValueError("Cannot merge a group into itself")
        if self.get_group(source_id) is None:
            raise KeyError(f"Source group not found: {source_id}")
        if self.get_group(target_id) is None:
            raise KeyError(f"Target group not found: {target_id}")
        now = time.time()
        with self._conn:
            self._conn.execute(
                "UPDATE recordings SET group_id = ?, assignment_source = 'manual' WHERE group_id = ?",
                (target_id, source_id),
            )
            self._conn.execute(
                "UPDATE groups SET updated_at = ? WHERE id = ?",
                (now, target_id),
            )
            self._conn.execute("DELETE FROM groups WHERE id = ?", (source_id,))

    def delete_group(self, group_id: str) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE recordings SET group_id = NULL, assignment_source = 'auto' WHERE group_id = ?",
                (group_id,),
            )
            self._conn.execute("DELETE FROM groups WHERE id = ?", (group_id,))

    def clear_all_groups(self, reset_counters: bool = False) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE recordings SET group_id = NULL, assignment_source = 'auto'"
            )
            self._conn.execute("DELETE FROM groups")
            if reset_counters:
                self._conn.execute("DELETE FROM group_counters")

    def record_move_batch(
        self, root_dir: str | Path, items: list[tuple[str, str, list[str]]]
    ) -> int:
        now = time.time()
        with self._conn:
            cur = self._conn.execute(
                """
                INSERT INTO move_batches (root_dir, created_at, undone_at, item_count)
                VALUES (?, ?, NULL, ?)
                """,
                (str(root_dir), now, len(items)),
            )
            batch_id = int(cur.lastrowid)
            self._conn.executemany(
                """
                INSERT INTO move_items (batch_id, src_path, dst_path, created_dirs)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (batch_id, src, dst, json.dumps(created_dirs, ensure_ascii=False))
                    for src, dst, created_dirs in items
                ],
            )
            return batch_id

    def get_latest_active_move_batch(
        self,
    ) -> tuple[MoveBatchRecord, list[MoveItemRecord]] | None:
        row = self._conn.execute(
            """
            SELECT * FROM move_batches
            WHERE undone_at IS NULL
            ORDER BY id DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return None
        batch = MoveBatchRecord(
            id=int(row["id"]),
            root_dir=row["root_dir"],
            created_at=float(row["created_at"]),
            undone_at=float(row["undone_at"]) if row["undone_at"] is not None else None,
            item_count=int(row["item_count"]),
        )
        item_rows = self._conn.execute(
            "SELECT * FROM move_items WHERE batch_id = ? ORDER BY id ASC",
            (batch.id,),
        ).fetchall()
        items = [
            MoveItemRecord(
                id=int(ir["id"]),
                batch_id=int(ir["batch_id"]),
                src_path=ir["src_path"],
                dst_path=ir["dst_path"],
                created_dirs=json.loads(ir["created_dirs"] or "[]"),
            )
            for ir in item_rows
        ]
        return batch, items

    def count_active_move_batches(self) -> int:
        row = self._conn.execute(
            "SELECT COUNT(*) AS cnt FROM move_batches WHERE undone_at IS NULL"
        ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def mark_move_batch_undone(self, batch_id: int) -> None:
        with self._conn:
            self._conn.execute(
                "UPDATE move_batches SET undone_at = ? WHERE id = ?",
                (time.time(), batch_id),
            )

    def rename_group_id(self, old_id: str, new_id: str) -> GroupRecord:
        grp = self.get_group(old_id)
        if grp is None:
            raise KeyError(f"Group not found: {old_id}")
        if old_id == new_id:
            return grp
        now = time.time()
        with self._conn:
            self._conn.execute(
                "UPDATE groups SET id = ?, updated_at = ? WHERE id = ?",
                (new_id, now, old_id),
            )
            self._conn.execute(
                "UPDATE recordings SET group_id = ? WHERE group_id = ?",
                (new_id, old_id),
            )
        return GroupRecord(
            id=new_id,
            modality=grp.modality,
            name=grp.name,
            category_id=grp.category_id,
            created_at=grp.created_at,
            updated_at=now,
        )

    def snapshot_state(
        self,
    ) -> tuple[list[dict[str, Any]], dict[str, tuple[str | None, str]]]:
        """Snapshot groups table and recording group assignments for multi-step undo/redo."""
        g_rows = [
            dict(r)
            for r in self._conn.execute(
                "SELECT id, modality, name, category_id, created_at, updated_at FROM groups"
            ).fetchall()
        ]
        r_rows = self._conn.execute(
            "SELECT path, group_id, assignment_source FROM recordings"
        ).fetchall()
        assignments = {
            str(r["path"]): (r["group_id"], str(r["assignment_source"] or "auto"))
            for r in r_rows
        }
        return g_rows, assignments

    def restore_state(
        self,
        groups_rows: list[dict[str, Any]],
        assignments: dict[str, tuple[str | None, str]],
    ) -> None:
        """Restore groups table and recording group assignments from a snapshot."""
        with self._conn:
            self._conn.execute("DELETE FROM groups")
            self._conn.executemany(
                """
                INSERT INTO groups (id, modality, name, category_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        str(g["id"]),
                        str(g["modality"]),
                        str(g.get("name") or ""),
                        str(g.get("category_id") or g["modality"]),
                        float(g["created_at"]),
                        float(g["updated_at"]),
                    )
                    for g in groups_rows
                ],
            )
            self._conn.executemany(
                "UPDATE recordings SET group_id = ?, assignment_source = ? WHERE path = ?",
                [(gid, src, path_s) for path_s, (gid, src) in assignments.items()],
            )

    def record_auto_classified_paths(self, pairs: list[tuple[str, str]]) -> None:
        """Preserve original_path and first auto_classified_path after moving files."""
        if not pairs:
            return
        with self._conn:
            self._conn.executemany(
                """
                UPDATE recordings
                SET original_path = CASE
                        WHEN original_path != '' THEN original_path
                        ELSE ?
                    END,
                    auto_classified_path = CASE
                        WHEN auto_classified_path != '' THEN auto_classified_path
                        ELSE ?
                    END
                WHERE path = ?
                """,
                [(str(src), str(dst), str(dst)) for src, dst in pairs],
            )

    def save_history_state(
        self, current_index: int, steps: list[dict[str, Any]]
    ) -> None:
        """Persist serialized operation history timeline in SQLite."""
        payload = json.dumps(steps, ensure_ascii=False)
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO history_state (id, current_index, steps_json, updated_at)
                VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    current_index = excluded.current_index,
                    steps_json = excluded.steps_json,
                    updated_at = excluded.updated_at
                """,
                (int(current_index), payload, time.time()),
            )

    def load_history_state(self) -> tuple[int, list[dict[str, Any]]]:
        """Load persisted operation history timeline from SQLite."""
        row = self._conn.execute(
            "SELECT current_index, steps_json FROM history_state WHERE id = 1"
        ).fetchone()
        if row is None:
            return 0, []
        try:
            raw = json.loads(str(row["steps_json"] or "[]"))
            steps = raw if isinstance(raw, list) else []
        except Exception:
            steps = []
        return int(row["current_index"]), steps

    def load_all(self) -> list[RecordingRecord]:
        rows = self._conn.execute("SELECT * FROM recordings ORDER BY path").fetchall()
        return [self._row_to_record(row) for row in rows]

    def load_by_modality(self, modality: str) -> list[RecordingRecord]:
        rows = self._conn.execute(
            "SELECT * FROM recordings WHERE modality = ? ORDER BY path",
            (modality,),
        ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def load_by_group(self, group_id: str) -> list[RecordingRecord]:
        rows = self._conn.execute(
            "SELECT * FROM recordings WHERE group_id = ? ORDER BY path",
            (group_id,),
        ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def stats(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT modality, COUNT(*) AS cnt FROM recordings GROUP BY modality"
        ).fetchall()
        counts = {row["modality"]: int(row["cnt"]) for row in rows}
        counts["total"] = sum(counts.values())
        return counts
