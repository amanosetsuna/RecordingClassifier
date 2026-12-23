"""Unified multi-step Undo/Redo history covering both SQLite group state and disk moves."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from recording_classifier.cache import FeatureCache
from recording_classifier.organize import _fast_move


@dataclass(slots=True)
class HistoryStep:
    label: str
    before_groups: list[dict[str, Any]]
    after_groups: list[dict[str, Any]]
    before_assignments: dict[str, tuple[str | None, str]]
    after_assignments: dict[str, tuple[str | None, str]]
    disk_moves: list[tuple[str, str]] = field(default_factory=list)
    created_dirs: list[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M:%S"))


def _step_to_dict(step: HistoryStep) -> dict[str, Any]:
    return {
        "label": step.label,
        "timestamp": step.timestamp,
        "before_groups": step.before_groups,
        "after_groups": step.after_groups,
        "before_assignments": {
            k: [v[0], v[1]] for k, v in step.before_assignments.items()
        },
        "after_assignments": {
            k: [v[0], v[1]] for k, v in step.after_assignments.items()
        },
        "disk_moves": [[a, b] for a, b in step.disk_moves],
        "created_dirs": list(step.created_dirs),
    }


def _step_from_dict(data: dict[str, Any]) -> HistoryStep:
    before_a = {
        str(k): (v[0] if v[0] is None else str(v[0]), str(v[1]))
        for k, v in (data.get("before_assignments") or {}).items()
        if isinstance(v, (list, tuple)) and len(v) >= 2
    }
    after_a = {
        str(k): (v[0] if v[0] is None else str(v[0]), str(v[1]))
        for k, v in (data.get("after_assignments") or {}).items()
        if isinstance(v, (list, tuple)) and len(v) >= 2
    }
    disk_moves = [
        (str(pair[0]), str(pair[1]))
        for pair in (data.get("disk_moves") or [])
        if isinstance(pair, (list, tuple)) and len(pair) >= 2
    ]
    return HistoryStep(
        label=str(data.get("label") or ""),
        timestamp=str(data.get("timestamp") or ""),
        before_groups=list(data.get("before_groups") or []),
        after_groups=list(data.get("after_groups") or []),
        before_assignments=before_a,
        after_assignments=after_a,
        disk_moves=disk_moves,
        created_dirs=[str(d) for d in (data.get("created_dirs") or [])],
    )


class UndoManager:
    """Multi-step Undo/Redo timeline keeping DB assignments and disk files in sync.

    When ``db_path`` is provided, the full undo/redo timeline is persisted in
    the SQLite ``history_state`` table so snapshots survive restarts or power loss.
    """

    def __init__(
        self,
        max_steps: int = 50,
        db_path: str | Path | None = None,
    ) -> None:
        self.max_steps = max(1, int(max_steps))
        self._undo_stack: list[HistoryStep] = []
        self._redo_stack: list[HistoryStep] = []
        self._db_path: Path | None = Path(db_path) if db_path is not None else None
        if self._db_path is not None and self._db_path.exists():
            self.load(self._db_path)

    def set_db_path(
        self, db_path: str | Path | None, load_existing: bool = True
    ) -> None:
        self._db_path = Path(db_path) if db_path is not None else None
        if load_existing and self._db_path is not None and self._db_path.exists():
            self.load(self._db_path)
        else:
            self._undo_stack.clear()
            self._redo_stack.clear()

    def save(self, db_path: str | Path | None = None) -> None:
        target = Path(db_path) if db_path is not None else self._db_path
        if target is None:
            return
        # Store chronologically: undo_stack followed by reversed redo_stack.
        ordered = list(self._undo_stack) + list(reversed(self._redo_stack))
        payload = [_step_to_dict(s) for s in ordered]
        try:
            with FeatureCache(target) as cache:
                cache.save_history_state(len(self._undo_stack), payload)
        except Exception:
            pass

    def load(self, db_path: str | Path | None = None) -> None:
        target = Path(db_path) if db_path is not None else self._db_path
        self._undo_stack.clear()
        self._redo_stack.clear()
        if target is None or not target.exists():
            return
        try:
            with FeatureCache(target) as cache:
                cur_idx, raw_steps = cache.load_history_state()
        except Exception:
            return
        steps = [_step_from_dict(d) for d in raw_steps if isinstance(d, dict)]
        cur = max(0, min(len(steps), int(cur_idx)))
        self._undo_stack = steps[:cur]
        self._redo_stack = list(reversed(steps[cur:]))
        while len(self._undo_stack) > self.max_steps:
            self._undo_stack.pop(0)

    def push(self, step: HistoryStep) -> None:
        self._undo_stack.append(step)
        if len(self._undo_stack) > self.max_steps:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self.save()

    def can_undo(self) -> bool:
        return bool(self._undo_stack)

    def can_redo(self) -> bool:
        return bool(self._redo_stack)

    def undo_label(self) -> str:
        return self._undo_stack[-1].label if self._undo_stack else ""

    def redo_label(self) -> str:
        return self._redo_stack[-1].label if self._redo_stack else ""

    def clear(self) -> None:
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.save()

    def set_max_steps(self, max_steps: int) -> None:
        self.max_steps = max(1, int(max_steps))
        trimmed = False
        while len(self._undo_stack) > self.max_steps:
            self._undo_stack.pop(0)
            trimmed = True
        if trimmed:
            self.save()

    def current_index(self) -> int:
        return len(self._undo_stack)

    def timeline(self) -> tuple[list[dict[str, Any]], int]:
        """Return ordered history entries (0 = initial state) and the current index."""
        entries: list[dict[str, Any]] = [
            {
                "index": 0,
                "label": "",
                "timestamp": "",
                "is_initial": True,
                "is_future": False,
            }
        ]
        idx = 1
        for step in self._undo_stack:
            entries.append(
                {
                    "index": idx,
                    "label": step.label,
                    "timestamp": step.timestamp,
                    "is_initial": False,
                    "is_future": False,
                }
            )
            idx += 1
        for step in reversed(self._redo_stack):
            entries.append(
                {
                    "index": idx,
                    "label": step.label,
                    "timestamp": step.timestamp,
                    "is_initial": False,
                    "is_future": True,
                }
            )
            idx += 1
        return entries, len(self._undo_stack)

    def _undo_one(self, db_path: str | Path) -> str:
        if not self._undo_stack:
            return ""
        step = self._undo_stack.pop()
        rev_pairs: list[tuple[str, str]] = []
        for src_s, dst_s in reversed(step.disk_moves):
            dst = Path(dst_s)
            src = Path(src_s)
            if dst.is_file():
                src.parent.mkdir(parents=True, exist_ok=True)
                _fast_move(dst, src)
                rev_pairs.append((dst_s, src_s))

        # Remove newly created folders if empty (deepest first).
        for dir_str in sorted(step.created_dirs, key=len, reverse=True):
            try:
                Path(dir_str).rmdir()
            except OSError:
                pass

        with FeatureCache(db_path) as cache:
            if rev_pairs:
                cache.bulk_update_recording_paths(rev_pairs)
            cache.restore_state(step.before_groups, step.before_assignments)

        self._redo_stack.append(step)
        return step.label

    def _redo_one(self, db_path: str | Path) -> str:
        if not self._redo_stack:
            return ""
        step = self._redo_stack.pop()
        fwd_pairs: list[tuple[str, str]] = []
        old_parents: set[Path] = set()
        for src_s, dst_s in step.disk_moves:
            src = Path(src_s)
            dst = Path(dst_s)
            if src.is_file():
                dst.parent.mkdir(parents=True, exist_ok=True)
                old_parents.add(src.parent)
                _fast_move(src, dst)
                fwd_pairs.append((src_s, dst_s))

        for parent in sorted(old_parents, key=lambda p: len(str(p)), reverse=True):
            try:
                parent.rmdir()
            except OSError:
                pass

        with FeatureCache(db_path) as cache:
            if fwd_pairs:
                cache.bulk_update_recording_paths(fwd_pairs)
            cache.restore_state(step.after_groups, step.after_assignments)

        self._undo_stack.append(step)
        return step.label

    def undo(self, db_path: str | Path) -> str:
        label = self._undo_one(db_path)
        if label:
            self.save()
        return label

    def redo(self, db_path: str | Path) -> str:
        label = self._redo_one(db_path)
        if label:
            self.save()
        return label

    def jump_to(self, target_index: int, db_path: str | Path) -> str:
        """Sequentially undo or redo to reach target_index safely (preserving disk sync)."""
        total = len(self._undo_stack) + len(self._redo_stack)
        target = max(0, min(total, int(target_index)))
        changed = False
        while len(self._undo_stack) > target:
            self._undo_one(db_path)
            changed = True
        while len(self._undo_stack) < target:
            self._redo_one(db_path)
            changed = True
        if changed:
            self.save()
        return self._undo_stack[-1].label if self._undo_stack else ""
