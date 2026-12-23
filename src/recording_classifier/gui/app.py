"""Native desktop window GUI (PySide6 / Qt6) for RecordingClassifier."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path
from typing import Any

from PySide6.QtCore import QObject, Qt, QThread, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from recording_classifier.cache import (
    ORIGINAL_LOCATION_GROUP_ID,
    CategoryRecord,
    FeatureCache,
)
from recording_classifier.cluster import export_clusters
from recording_classifier.config import (
    AudioConfig,
    ClusterConfig,
    InstrumentalConfig,
    VocalConfig,
)
from recording_classifier.gui.i18n import (
    SUPPORTED_LANG_CODES,
    SUPPORTED_LANGUAGES,
    detect_system_language,
    tr,
)
from recording_classifier.history import HistoryStep, UndoManager
from recording_classifier.lookup import (
    AI_API_PROVIDERS,
    WEB_AI_PROVIDERS,
    LookupCandidate,
    build_ai_identification_prompt,
    build_web_ai_url,
    fetch_ai_models,
    format_identified_name,
    identify_group_via_ai_api,
    prepare_group_lookup,
    search_lyrics_via_ai_api,
)
from recording_classifier.melody_synth import synth_melody_for_group
from recording_classifier.organize import (
    _fast_move,
    _unique_planned_path,
    apply_moves,
    plan_moves,
    sync_groups_on_disk,
)
from recording_classifier.pipeline import (
    ScanProgress,
    apply_merge_suggestions,
    build_report_from_db,
    find_cross_modal_suggestions,
    reclassify_group,
    recluster_single_group,
    retranscribe_group_as_vocal,
    run_incremental_group,
    run_scan,
)

_GUI_STATE_FILE = Path(".cache/gui_state.json")
_APP_ICON_PATH = Path(__file__).resolve().parent / "assets" / "app_icon.png"


def _app_icon() -> QIcon:
    """Return the bundled application QIcon (empty QIcon if asset is missing)."""
    if _APP_ICON_PATH.is_file():
        return QIcon(str(_APP_ICON_PATH))
    return QIcon()


def _configure_wayland_ime() -> None:
    """Use Qt6 Wayland native text-input-v3 when QT_IM_MODULE plugin is missing."""
    if not os.environ.get("WAYLAND_DISPLAY"):
        return
    im = os.environ.get("QT_IM_MODULE", "").strip()
    if not im or im.lower() == "wayland":
        return
    try:
        import PySide6

        plugin_dir = Path(PySide6.__file__).parent / "Qt" / "plugins" / "platforminputcontexts"
        if plugin_dir.is_dir():
            needle = im.lower()
            has_plugin = any(
                p.is_file() and ".so" in p.name and needle in p.name.lower()
                for p in plugin_dir.iterdir()
            )
            if has_plugin:
                return
    except Exception:
        pass
    os.environ.pop("QT_IM_MODULE", None)


def _fmt_ms(ms: int) -> str:
    sec = max(0, int(ms // 1000))
    return f"{sec // 60:02d}:{sec % 60:02d}"


class ReclassifyGroupWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(bool, str, str, str)

    def __init__(
        self,
        db_path: str,
        report_path: str,
        group_id: str,
        whisper_model: str = "small",
        lang: str = "zh",
    ) -> None:
        super().__init__()
        self.db_path = db_path
        self.report_path = report_path
        self.group_id = group_id
        self.whisper_model = whisper_model
        self.lang = lang

    def run(self) -> None:
        try:
            res = reclassify_group(
                db_path=self.db_path,
                group_id=self.group_id,
                vocal_cfg=VocalConfig(whisper_model=self.whisper_model),
                offline=False,
                refresh_id=True,
                out_path=self.report_path,
                on_progress=lambda done, total, name: self.progress.emit(done, total, name),
            )
            msg = (
                f"重判 {res['old_group_id']} → {res['group_id']}：{res['old_category']} → {res['new_category']}"
                f"（人声 {res['vocal_count']}/{res['processed']}，"
                f"均分 {res['avg_modality_score']} 词/分，"
                f"旋律分 {res['avg_melodic_score']}，"
                f"色度差 {res.get('avg_chroma_margin', 0.0)}）"
                if self.lang == "zh"
                else f"Re-classified {res['old_group_id']} → {res['group_id']}: "
                f"{res['old_category']} → {res['new_category']} "
                f"(vocal {res['vocal_count']}/{res['processed']}, "
                f"avg {res['avg_modality_score']} wpm, melody={res['avg_melodic_score']}, "
                f"mrg={res.get('avg_chroma_margin', 0.0)})"
            )
            self.finished.emit(True, msg, str(res["old_group_id"]), str(res["group_id"]))
        except Exception as exc:
            self.finished.emit(False, str(exc), self.group_id, self.group_id)


class RetranscribeGroupWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(bool, str)

    def __init__(
        self,
        db_path: str,
        report_path: str,
        group_id: str,
        whisper_model: str = "small",
        only_missing: bool = True,
        target_category_id: str | None = None,
        lang: str = "zh",
    ) -> None:
        super().__init__()
        self.db_path = db_path
        self.report_path = report_path
        self.group_id = group_id
        self.whisper_model = whisper_model
        self.only_missing = only_missing
        self.target_category_id = target_category_id
        self.lang = lang

    def run(self) -> None:
        try:
            res = retranscribe_group_as_vocal(
                db_path=self.db_path,
                group_id=self.group_id,
                vocal_cfg=VocalConfig(whisper_model=self.whisper_model),
                offline=False,
                only_missing=self.only_missing,
                target_category_id=self.target_category_id,
                out_path=self.report_path,
                on_progress=lambda done, total, name: self.progress.emit(done, total, name),
            )
            msg = (
                f"已提取文本：{res['group_id']}（新转写 {res['transcribed']} 条，跳过 {res['skipped']} 条）"
                if self.lang == "zh"
                else f"Transcribed {res['group_id']}: {res['transcribed']} updated, {res['skipped']} skipped."
            )
            self.finished.emit(True, msg)
        except Exception as exc:
            self.finished.emit(False, str(exc))


class ScanWorker(QObject):
    progress = Signal(object)
    status_text = Signal(str)
    finished = Signal(bool, str)

    def __init__(
        self,
        input_dir: str,
        settings: dict[str, Any],
        do_scan: bool = True,
        do_reset: bool = False,
    ) -> None:
        super().__init__()
        self.input_dir = input_dir
        self.settings = dict(settings)
        self.do_scan = do_scan
        self.do_reset = do_reset
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            s = self.settings
            inst_cfg = InstrumentalConfig()
            vocal_cfg = VocalConfig(whisper_model=str(s.get("whisper_model", "small")))
            cluster_cfg = ClusterConfig()

            if self.do_scan:
                self.status_text.emit("Scanning...")
                summary = run_scan(
                    input_dir=self.input_dir,
                    db_path=s["db_path"],
                    mode=str(s["mode"]),
                    audio_cfg=AudioConfig(),
                    inst_cfg=inst_cfg,
                    vocal_cfg=vocal_cfg,
                    rescan=False,
                    offline=False,
                    on_progress=lambda p: self.progress.emit(p),
                    cancel_event=self.cancel_event,
                )
                if (
                    summary.failed > 0
                    and summary.processed == 0
                    and summary.skipped == 0
                    and summary.reused_by_hash == 0
                ):
                    msg = f"Scan failed for all files ({summary.failed} errors)."
                    if summary.errors:
                        msg += f"\n{summary.errors[0][1]}"
                    self.finished.emit(False, msg)
                    return
                if summary.cancelled:
                    self.finished.emit(True, "Cancelled.")
                    return

            self.status_text.emit("Grouping...")
            if self.do_reset:
                with FeatureCache(s["db_path"]) as cache:
                    cache.clear_all_groups(reset_counters=True)
            run_incremental_group(
                db_path=s["db_path"],
                out_path=s["report_path"],
                inst_cfg=inst_cfg,
                vocal_cfg=vocal_cfg,
                cluster_cfg=cluster_cfg,
                melody_only=False,
            )

            merged_note = ""
            if bool(s.get("auto_cross_modal_merge", True)):
                self.status_text.emit("Checking cross-modal merges...")
                sugs = find_cross_modal_suggestions(
                    s["db_path"], inst_cfg=inst_cfg, threshold=0.42
                )
                if sugs:
                    mres = apply_merge_suggestions(
                        s["db_path"], sugs, out_path=s["report_path"]
                    )
                    if mres.get("merged_groups", 0) or mres.get("moved_files", 0):
                        merged_note = (
                            f" (cross-modal merged {mres['merged_groups']} group(s), "
                            f"{mres['moved_files']} file(s))"
                        )

            named_note = ""
            if (
                str(s.get("lookup_mode", "web")) == "api"
                and bool(s.get("ai_auto_name_after_scan", True))
                and str(s.get("ai_api_base", "")).strip()
                and str(s.get("ai_api_model", "")).strip()
            ):
                api_base = str(s.get("ai_api_base", "")).strip()
                api_key = str(s.get("ai_api_key", "")).strip()
                api_model = str(s.get("ai_api_model", "")).strip()
                allow_synth = str(s.get("ai_input_mode", "lyrics_only")) == "lyrics_or_synth"
                naming_style = "title_artist" if bool(s.get("include_artist", True)) else "title_only"
                lang = str(s.get("lang", "zh"))
                with FeatureCache(s["db_path"]) as cache:
                    unnamed = [
                        g
                        for g in cache.list_groups()
                        if not g.name.strip() and g.category_id != "misc"
                    ]
                named_count = 0
                for idx, grp in enumerate(unnamed, start=1):
                    if self.cancel_event.is_set():
                        break
                    self.status_text.emit(f"AI auto-naming {idx}/{len(unnamed)}...")
                    try:
                        cands, _mode_used = identify_group_via_ai_api(
                            s["db_path"],
                            grp.id,
                            api_base=api_base,
                            api_key=api_key,
                            model=api_model,
                            privacy_mode="desensitized",
                            allow_synth_audio=allow_synth,
                            lang=lang,
                        )
                        if cands:
                            suggested = format_identified_name(cands[0], naming_style=naming_style)
                            if suggested:
                                with FeatureCache(s["db_path"]) as cache:
                                    cache.rename_group(grp.id, suggested)
                                named_count += 1
                    except Exception:
                        continue
                if named_count > 0:
                    build_report_from_db(s["db_path"], out_path=s["report_path"])
                    named_note = f" (AI named {named_count} group(s))"

            self.finished.emit(True, f"Done.{merged_note}{named_note}")
        except Exception as exc:
            self.finished.emit(False, str(exc))


class FetchModelsWorker(QObject):
    finished = Signal(bool, object, str)

    def __init__(self, api_base: str, api_key: str) -> None:
        super().__init__()
        self.api_base = api_base
        self.api_key = api_key

    def run(self) -> None:
        try:
            models = fetch_ai_models(self.api_base, self.api_key)
            self.finished.emit(True, models, "")
        except Exception as exc:
            self.finished.emit(False, [], str(exc))


class ExportWorker(QObject):
    finished = Signal(bool, str)

    def __init__(self, db_path: str, target_dir: str, action: str) -> None:
        super().__init__()
        self.db_path = db_path
        self.target_dir = target_dir
        self.action = action

    def run(self) -> None:
        try:
            report = build_report_from_db(self.db_path)
            res = export_clusters(report, Path(self.target_dir), action=self.action, clean=True)
            self.finished.emit(True, f"Exported {res['exported']} files ({self.action}) → {self.target_dir}")
        except Exception as exc:
            self.finished.emit(False, str(exc))


class SingleGroupAIWorker(QObject):
    finished = Signal(bool, str, str)

    def __init__(
        self,
        db_path: str,
        group_id: str,
        api_base: str,
        api_key: str,
        model: str,
        allow_synth_audio: bool,
        include_artist: bool,
        lang: str = "zh",
    ) -> None:
        super().__init__()
        self.db_path = db_path
        self.group_id = group_id
        self.api_base = api_base
        self.api_key = api_key
        self.model = model
        self.allow_synth_audio = allow_synth_audio
        self.include_artist = include_artist
        self.lang = lang

    def run(self) -> None:
        try:
            cands, mode_used = identify_group_via_ai_api(
                self.db_path,
                self.group_id,
                api_base=self.api_base,
                api_key=self.api_key,
                model=self.model,
                privacy_mode="desensitized",
                allow_synth_audio=self.allow_synth_audio,
                lang=self.lang,
            )
            if not cands:
                self.finished.emit(True, "", mode_used)
                return
            naming_style = "title_artist" if self.include_artist else "title_only"
            name = format_identified_name(cands[0], naming_style=naming_style)
            self.finished.emit(True, name, mode_used)
        except Exception as exc:
            self.finished.emit(False, "", str(exc))


class MoveWorker(QObject):
    progress = Signal(int, int, str)
    finished = Signal(bool, str, object)

    def __init__(
        self,
        db_path: str,
        source_dir: str,
        target_dir: str | None,
        include_unclustered: bool,
        use_category_dirs: bool = True,
        include_all_tracked: bool = False,
    ) -> None:
        super().__init__()
        self.db_path = db_path
        self.source_dir = source_dir
        self.target_dir = target_dir
        self.include_unclustered = include_unclustered
        self.use_category_dirs = use_category_dirs
        self.include_all_tracked = include_all_tracked
        self.cancel_event = threading.Event()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:
        try:
            res = apply_moves(
                self.db_path,
                self.source_dir,
                target_dir=self.target_dir,
                include_unclustered=self.include_unclustered,
                use_category_dirs=self.use_category_dirs,
                on_progress=lambda done, total, name: self.progress.emit(done, total, name),
                cancel_event=self.cancel_event,
                include_all_tracked=self.include_all_tracked,
            )
            if res["batch_id"] is None:
                self.finished.emit(True, "No files moved.", res)
                return
            suffix = " (cancelled)" if res.get("cancelled") else ""
            self.finished.emit(
                True,
                f"Moved {res['moved']} files → {res['root_dir']}{suffix}",
                res,
            )
        except Exception as exc:
            self.finished.emit(False, str(exc), {})


class CategoryEditDialog(QDialog):
    def __init__(
        self,
        cat: CategoryRecord | None = None,
        lang: str = "zh",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        is_zh = lang == "zh"
        self.setWindowTitle(
            ("编辑大类" if cat else "新建大类") if is_zh else ("Edit Category" if cat else "New Category")
        )
        self.setMinimumWidth(440)
        layout = QFormLayout(self)

        self.name_edit = QLineEdit(cat.name if cat else "")
        self.strategy_combo = QComboBox()
        self.strategy_combo.addItem("歌词（人声策略）" if is_zh else "Lyrics (vocal)", "vocal")
        self.strategy_combo.addItem("旋律（器乐策略）" if is_zh else "Melody (instrumental)", "instrumental")
        if cat:
            idx = max(0, self.strategy_combo.findData(cat.strategy))
            self.strategy_combo.setCurrentIndex(idx)
            if cat.is_builtin:
                self.strategy_combo.setEnabled(False)

        dir_row = QHBoxLayout()
        self.dir_edit = QLineEdit(cat.target_dir if cat else "")
        self.dir_edit.setPlaceholderText(
            "留空则使用统一目标目录下的同名子文件夹" if is_zh else "Empty = <target_root>/<category_name>"
        )
        browse_btn = QPushButton("浏览..." if is_zh else "Browse...")
        browse_btn.clicked.connect(self._pick_dir)
        clear_btn = QPushButton("清空" if is_zh else "Clear")
        clear_btn.clicked.connect(lambda: self.dir_edit.setText(""))
        dir_row.addWidget(self.dir_edit, 1)
        dir_row.addWidget(browse_btn)
        dir_row.addWidget(clear_btn)

        layout.addRow("名称：" if is_zh else "Name:", self.name_edit)
        layout.addRow("查询策略：" if is_zh else "Lookup strategy:", self.strategy_combo)
        layout.addRow("独立目标目录：" if is_zh else "Custom target dir:", dir_row)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def _pick_dir(self) -> None:
        start = self.dir_edit.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, "Select Folder", start)
        if chosen:
            self.dir_edit.setText(chosen)

    def values(self) -> tuple[str, str, str]:
        return (
            self.name_edit.text().strip(),
            str(self.strategy_combo.currentData()),
            self.dir_edit.text().strip(),
        )


class CategoryManagerDialog(QDialog):
    def __init__(
        self, db_path: str, lang: str = "zh", parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self.db_path = db_path
        self.lang = lang
        is_zh = lang == "zh"
        self._cats: list[CategoryRecord] = []

        self.setWindowTitle("大类管理" if is_zh else "Manage Categories")
        self.setMinimumSize(620, 340)
        layout = QVBoxLayout(self)

        self.table = QTableWidget(0, 4)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setHorizontalHeaderLabels(
            ["名称", "策略", "目标目录", "类型"]
            if is_zh
            else ["Name", "Strategy", "Target Folder", "Type"]
        )
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table, 1)

        btns = QHBoxLayout()
        add_btn = QPushButton("新建大类" if is_zh else "New Category")
        add_btn.clicked.connect(self._add_cat)
        edit_btn = QPushButton("编辑" if is_zh else "Edit")
        edit_btn.clicked.connect(self._edit_cat)
        del_btn = QPushButton("删除" if is_zh else "Delete")
        del_btn.clicked.connect(self._delete_cat)
        close_btn = QPushButton("关闭" if is_zh else "Close")
        close_btn.clicked.connect(self.accept)
        btns.addWidget(add_btn)
        btns.addWidget(edit_btn)
        btns.addWidget(del_btn)
        btns.addStretch(1)
        btns.addWidget(close_btn)
        layout.addLayout(btns)

        self._reload()

    def _reload(self) -> None:
        with FeatureCache(self.db_path) as cache:
            self._cats = cache.list_categories()
        self.table.setRowCount(0)
        is_zh = self.lang == "zh"
        for cat in self._cats:
            row = self.table.rowCount()
            self.table.insertRow(row)
            self.table.setItem(row, 0, QTableWidgetItem(cat.name))
            self.table.setItem(row, 1, QTableWidgetItem(cat.strategy))
            default_txt = "(默认子目录)" if is_zh else "(default subfolder)"
            self.table.setItem(row, 2, QTableWidgetItem(cat.target_dir or default_txt))
            kind_txt = ("内置" if cat.is_builtin else "自定义") if is_zh else ("Built-in" if cat.is_builtin else "Custom")
            self.table.setItem(row, 3, QTableWidgetItem(kind_txt))

    def _selected_cat(self) -> CategoryRecord | None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self._cats):
            return None
        return self._cats[row]

    def _add_cat(self) -> None:
        dlg = CategoryEditDialog(None, lang=self.lang, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, strategy, target_dir = dlg.values()
        if not name:
            return
        with FeatureCache(self.db_path) as cache:
            cache.create_category(name=name, strategy=strategy, target_dir=target_dir)
        self._reload()

    def _edit_cat(self) -> None:
        cat = self._selected_cat()
        if cat is None:
            return
        dlg = CategoryEditDialog(cat, lang=self.lang, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        name, strategy, target_dir = dlg.values()
        with FeatureCache(self.db_path) as cache:
            cache.update_category(cat.id, name=name, strategy=strategy, target_dir=target_dir)
        self._reload()

    def _delete_cat(self) -> None:
        cat = self._selected_cat()
        if cat is None or cat.is_builtin:
            return
        is_zh = self.lang == "zh"
        reply = QMessageBox.question(
            self,
            "删除大类" if is_zh else "Delete Category",
            (
                f"确定删除「{cat.name}」？其下的分组将移回默认内置大类。"
                if is_zh
                else f"Delete '{cat.name}'? Its groups will return to their built-in category."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        with FeatureCache(self.db_path) as cache:
            cache.delete_category(cat.id)
        self._reload()


class SynthFullWorker(QObject):
    finished = Signal(bool, str, object, str)

    def __init__(
        self,
        db_path: str,
        group_id: str,
        out_dir: str,
        source_path: str | None,
        duration_sec: float | None,
        start_sec: float | None,
        snap_semitones: bool,
        normalize_dynamics: bool,
    ) -> None:
        super().__init__()
        self.db_path = db_path
        self.group_id = group_id
        self.out_dir = out_dir
        self.source_path = source_path
        self.duration_sec = duration_sec
        self.start_sec = start_sec
        self.snap_semitones = snap_semitones
        self.normalize_dynamics = normalize_dynamics

    def run(self) -> None:
        try:
            wav_path, meta = synth_melody_for_group(
                self.db_path,
                self.group_id,
                self.out_dir,
                duration_sec=self.duration_sec,
                start_sec=self.start_sec,
                snap_semitones=self.snap_semitones,
                normalize_dynamics=self.normalize_dynamics,
                source_path=self.source_path,
            )
            self.finished.emit(True, str(wav_path), meta, "")
        except Exception as exc:
            self.finished.emit(False, "", {}, str(exc))


class SynthMelodyDialog(QDialog):
    def __init__(
        self,
        db_path: str,
        group_id: str,
        group_label: str,
        files: list[str],
        initial_file_path: str | None = None,
        lang: str = "zh",
        on_before_play: Any = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.db_path = db_path
        self.group_id = group_id
        self.lang = lang
        self._on_before_play = on_before_play
        self._wav_path: str = ""
        self._thread: QThread | None = None
        self._worker: SynthFullWorker | None = None
        self._player = None
        self._audio_out = None
        self._init_player()

        is_zh = lang == "zh"
        self.setWindowTitle(
            f"合成脱敏旋律 - {group_label}" if is_zh else f"Desensitized Melody Synth - {group_label}"
        )
        self.setMinimumSize(600, 360)
        layout = QVBoxLayout(self)

        note = QLabel(tr(lang, "synth_note"))
        note.setWordWrap(True)
        note.setStyleSheet("color: #94a3b8; font-size: 12px;")
        layout.addWidget(note)

        form = QFormLayout()
        self.file_combo = QComboBox()
        existing_files = [p for p in files if Path(p).is_file()]
        for p in existing_files:
            self.file_combo.addItem(Path(p).name, p)
        if initial_file_path:
            idx = self.file_combo.findData(initial_file_path)
            if idx >= 0:
                self.file_combo.setCurrentIndex(idx)
        form.addRow("选择录音：" if is_zh else "Recording:", self.file_combo)
        layout.addLayout(form)

        self.full_track_chk = QCheckBox(
            "合成整首（推荐，可自由拖动挑选最清楚的段落）"
            if is_zh
            else "Full track (recommended — scrub to clearest passage)"
        )
        self.full_track_chk.setChecked(True)
        layout.addWidget(self.full_track_chk)

        slice_row = QHBoxLayout()
        slice_row.addWidget(QLabel("起始(s)：" if is_zh else "Start (s):"))
        self.start_spin = QDoubleSpinBox()
        self.start_spin.setRange(0.0, 3600.0)
        self.start_spin.setValue(0.0)
        slice_row.addWidget(self.start_spin)
        slice_row.addWidget(QLabel("时长(s)：" if is_zh else "Duration (s):"))
        self.dur_spin = QDoubleSpinBox()
        self.dur_spin.setRange(5.0, 600.0)
        self.dur_spin.setValue(30.0)
        slice_row.addWidget(self.dur_spin)
        slice_row.addStretch(1)
        layout.addLayout(slice_row)

        def _toggle_slice() -> None:
            enabled = not self.full_track_chk.isChecked()
            self.start_spin.setEnabled(enabled)
            self.dur_spin.setEnabled(enabled)

        self.full_track_chk.stateChanged.connect(_toggle_slice)
        _toggle_slice()

        act_row = QHBoxLayout()
        self.synth_btn = QPushButton("生成脱敏合成音" if is_zh else "Synthesize")
        self.synth_btn.setEnabled(bool(existing_files))
        self.synth_btn.clicked.connect(self._start_synth)
        self.save_btn = QPushButton("另存为 .wav..." if is_zh else "Save WAV As...")
        self.save_btn.setEnabled(False)
        self.save_btn.clicked.connect(self._save_as)
        act_row.addWidget(self.synth_btn)
        act_row.addWidget(self.save_btn)
        act_row.addStretch(1)
        layout.addLayout(act_row)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        self.status_lbl = QLabel("")
        self.status_lbl.setWordWrap(True)
        layout.addWidget(self.progress)
        layout.addWidget(self.status_lbl)

        # Inline playback bar for scrubbing to the clearest section
        play_row = QHBoxLayout()
        self.play_btn = QPushButton("播放" if is_zh else "Play")
        self.play_btn.setEnabled(False)
        self.play_btn.clicked.connect(self._toggle_play)
        self.stop_btn = QPushButton("停止" if is_zh else "Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self._stop)
        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.sliderMoved.connect(self._seek)
        self.time_lbl = QLabel("00:00 / 00:00")
        play_row.addWidget(self.play_btn)
        play_row.addWidget(self.stop_btn)
        play_row.addWidget(self.seek_slider, 1)
        play_row.addWidget(self.time_lbl)
        layout.addLayout(play_row)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("关闭" if is_zh else "Close")
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        layout.addLayout(close_row)

    def _init_player(self) -> None:
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

            self._audio_out = QAudioOutput(self)
            self._player = QMediaPlayer(self)
            self._player.setAudioOutput(self._audio_out)
            self._player.positionChanged.connect(self._on_pos)
            self._player.durationChanged.connect(self._on_dur)
            self._player.playbackStateChanged.connect(self._on_state)
        except Exception:
            self._player = None

    def _start_synth(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        self._stop()
        self.synth_btn.setEnabled(False)
        self.save_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.status_lbl.setText(
            "正在本地合成，整首通常需要几秒到十几秒..." if self.lang == "zh" else "Synthesizing locally..."
        )
        src_path = self.file_combo.currentData()
        full = self.full_track_chk.isChecked()
        dur = None if full else float(self.dur_spin.value())
        start = None if full else float(self.start_spin.value())
        out_dir = str(Path(".cache/synth_preview").resolve())

        self._thread = QThread(self)
        self._worker = SynthFullWorker(
            self.db_path,
            self.group_id,
            out_dir,
            source_path=str(src_path) if src_path else None,
            duration_sec=dur,
            start_sec=start,
            snap_semitones=True,
            normalize_dynamics=True,
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_synth_done)
        self._worker.finished.connect(self._thread.quit)
        self._thread.start()

    def _on_synth_done(self, ok: bool, wav_path: str, meta: dict[str, Any], err: str) -> None:
        self.synth_btn.setEnabled(True)
        self.progress.setVisible(False)
        if not ok:
            self.status_lbl.setText(err)
            return
        self._wav_path = wav_path
        self.save_btn.setEnabled(True)
        self.play_btn.setEnabled(self._player is not None)
        self.stop_btn.setEnabled(self._player is not None)
        self.status_lbl.setText(
            f"完成：{wav_path}（时长 {meta.get('duration_sec', 0)}s，有效音高占比 {meta.get('voiced_ratio', 0)}）"
            if self.lang == "zh"
            else f"Ready: {wav_path} ({meta.get('duration_sec', 0)}s, voiced={meta.get('voiced_ratio', 0)})"
        )
        if self._player is not None and Path(wav_path).is_file():
            self._player.setSource(QUrl.fromLocalFile(wav_path))

    def _save_as(self) -> None:
        if not self._wav_path or not Path(self._wav_path).is_file():
            return
        dest, _ = QFileDialog.getSaveFileName(
            self,
            "另存为 WAV" if self.lang == "zh" else "Save WAV",
            f"{self.group_id}_synth.wav",
            "WAV Audio (*.wav)",
        )
        if dest:
            shutil.copy2(self._wav_path, dest)
            self.status_lbl.setText(
                f"已保存到：{dest}" if self.lang == "zh" else f"Saved to: {dest}"
            )

    def _toggle_play(self) -> None:
        if self._player is None:
            return
        from PySide6.QtMultimedia import QMediaPlayer

        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
        else:
            if callable(self._on_before_play):
                self._on_before_play()
            self._player.play()

    def _stop(self) -> None:
        if self._player is not None:
            self._player.stop()

    def _seek(self, pos_ms: int) -> None:
        if self._player is not None:
            self._player.setPosition(int(pos_ms))

    def _on_pos(self, pos_ms: int) -> None:
        if not self.seek_slider.isSliderDown():
            self.seek_slider.setValue(int(pos_ms))
        self.time_lbl.setText(f"{_fmt_ms(pos_ms)} / {_fmt_ms(self.seek_slider.maximum())}")

    def _on_dur(self, dur_ms: int) -> None:
        self.seek_slider.setRange(0, max(0, int(dur_ms)))
        self.time_lbl.setText(f"00:00 / {_fmt_ms(dur_ms)}")

    def _on_state(self, state) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

        playing = state == QMediaPlayer.PlaybackState.PlayingState
        is_zh = self.lang == "zh"
        self.play_btn.setText(("暂停" if playing else "播放") if is_zh else ("Pause" if playing else "Play"))

    def _cleanup(self) -> None:
        self._stop()
        if self._player is not None and hasattr(self._player, "setSource"):
            try:
                self._player.setSource(QUrl())
            except Exception:
                pass
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(1000)

    def done(self, result: int) -> None:
        self._cleanup()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._cleanup()
        super().closeEvent(event)


_PRIVATE_BROWSER_CANDIDATES: tuple[tuple[str, str], ...] = (
    ("firefox", "--private-window"),
    ("firefox-esr", "--private-window"),
    ("librewolf", "--private-window"),
    ("zen-browser", "--private-window"),
    ("floorp", "--private-window"),
    ("waterfox", "--private-window"),
    ("brave-browser", "--incognito"),
    ("brave", "--incognito"),
    ("chromium", "--incognito"),
    ("chromium-browser", "--incognito"),
    ("google-chrome", "--incognito"),
    ("google-chrome-stable", "--incognito"),
    ("vivaldi", "--incognito"),
    ("vivaldi-stable", "--incognito"),
    ("microsoft-edge", "--incognito"),
    ("opera", "--incognito"),
)

_BROWSER_FAMILY_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("librewolf", ("librewolf",)),
    ("firefox", ("firefox", "firefox-esr")),
    ("zen", ("zen-browser",)),
    ("floorp", ("floorp",)),
    ("waterfox", ("waterfox",)),
    ("brave", ("brave-browser", "brave")),
    ("chromium", ("chromium", "chromium-browser")),
    ("chrome", ("google-chrome", "google-chrome-stable")),
    ("vivaldi", ("vivaldi", "vivaldi-stable")),
    ("edge", ("microsoft-edge",)),
    ("opera", ("opera",)),
)


def _open_url_in_private_window(url: str) -> tuple[bool, str]:
    """Launch url in a detected browser's private/incognito mode.

    Returns (True, browser_name) if launched, or (False, "") if no supported
    browser was found or launching failed.
    """
    if not url:
        return False, ""

    flag_by_bin = dict(_PRIVATE_BROWSER_CANDIDATES)
    preferred_bins: list[str] = []
    try:
        proc = subprocess.run(
            ["xdg-settings", "get", "default-web-browser"],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        desktop = (proc.stdout or "").strip().lower()
        for keyword, bins in _BROWSER_FAMILY_KEYWORDS:
            if keyword in desktop:
                preferred_bins.extend(bins)
                break
    except Exception:
        pass

    ordered_bins: list[str] = []
    for name in preferred_bins:
        if name in flag_by_bin and name not in ordered_bins:
            ordered_bins.append(name)
    for name, _flag in _PRIVATE_BROWSER_CANDIDATES:
        if name not in ordered_bins:
            ordered_bins.append(name)

    for name in ordered_bins:
        exe = shutil.which(name)
        if not exe:
            continue
        flag = flag_by_bin[name]
        try:
            subprocess.Popen(
                [exe, flag, url],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return True, Path(exe).name
        except Exception:
            continue
    return False, ""


def _resolve_web_ai_open_mode(settings: dict[str, Any]) -> str:
    """Resolve mutually exclusive Web AI open mode with legacy boolean migration."""
    mode = str(settings.get("web_ai_open_mode") or "").strip().lower()
    if mode in ("private", "temp_chat", "normal"):
        return mode
    if "web_ai_private_window" in settings or "web_ai_temp_chat" in settings:
        if bool(settings.get("web_ai_private_window", False)):
            return "private"
        if bool(settings.get("web_ai_temp_chat", False)):
            return "temp_chat"
        return "normal"
    return "private"


def _launch_web_ai(
    lyrics: str,
    settings: dict[str, Any],
    lang: str = "zh",
    provider_override: str | None = None,
    open_mode_override: str | None = None,
) -> tuple[bool, str]:
    """Copy a desensitized lyric prompt to clipboard and open the chosen Web AI."""
    is_zh = lang == "zh"
    cleaned = (lyrics or "").strip()
    if not cleaned:
        return (
            False,
            "当前分组没有可用的文本。" if is_zh else "No usable text for this group.",
        )

    valid_ids = {p["id"] for p in WEB_AI_PROVIDERS}
    provider = str(provider_override or settings.get("web_ai_provider") or "chatgpt").strip().lower()
    if provider not in valid_ids:
        provider = "chatgpt"

    open_mode = (
        str(open_mode_override).strip().lower()
        if open_mode_override is not None
        else _resolve_web_ai_open_mode(settings)
    )
    if open_mode not in ("private", "temp_chat", "normal"):
        open_mode = "private"
    use_private = open_mode == "private"
    use_temp_chat = open_mode == "temp_chat"
    custom_url = str(settings.get("web_ai_custom_url", ""))

    prompt = build_ai_identification_prompt(cleaned, lang=lang)
    clipboard = QApplication.clipboard()
    if clipboard is not None:
        clipboard.setText(prompt)

    url = build_web_ai_url(
        provider,
        prompt,
        raw_lyrics=cleaned,
        temporary_chat=use_temp_chat,
        custom_url=custom_url,
    )
    if not url:
        if provider == "custom":
            return (
                False,
                "请先在「设置」中填写自定义网页端 AI 链接。"
                if is_zh
                else "Please configure a custom Web AI URL in Settings first.",
            )
        return False, "无法生成目标链接。" if is_zh else "Failed to build target URL."

    opened_private = False
    browser_name = ""
    fallback_used = False
    if use_private:
        opened_private, browser_name = _open_url_in_private_window(url)
        if not opened_private:
            QDesktopServices.openUrl(QUrl(url))
            fallback_used = True
    else:
        QDesktopServices.openUrl(QUrl(url))

    if opened_private:
        suffix = (
            f"（已在 {browser_name} 隐私窗口打开）"
            if is_zh
            else f" (opened in {browser_name} private window)"
        )
    elif fallback_used:
        suffix = (
            "（未检测到支持的浏览器隐私参数，已回退默认浏览器）"
            if is_zh
            else " (no supported private browser flag found; opened in default browser)"
        )
    else:
        suffix = ""

    if provider in ("chatgpt", "perplexity"):
        return (
            True,
            f"已复制脱敏提示词并打开网页{suffix}（若未自动填入请直接粘贴）。"
            if is_zh
            else f"Prompt copied and page opened{suffix} (paste if not auto-filled).",
        )
    if provider == "google":
        return (
            True,
            f"已复制脱敏提示词并打开 Google 搜索{suffix}。"
            if is_zh
            else f"Prompt copied and Google Search opened{suffix}.",
        )
    return (
        True,
        f"已复制脱敏提示词到剪贴板，请在打开的网页中粘贴发送{suffix}。"
        if is_zh
        else f"Desensitized prompt copied to clipboard. Paste it into the opened page{suffix}.",
    )


class AILookupWorker(QObject):
    finished = Signal(bool, object, str)

    def __init__(
        self,
        lyrics_text: str,
        api_base: str,
        api_key: str,
        model: str,
        lang: str = "zh",
    ) -> None:
        super().__init__()
        self.lyrics_text = lyrics_text
        self.api_base = api_base
        self.api_key = api_key
        self.model = model
        self.lang = lang

    def run(self) -> None:
        try:
            cands = search_lyrics_via_ai_api(
                self.lyrics_text,
                api_base=self.api_base,
                api_key=self.api_key,
                model=self.model,
                lang=self.lang,
            )
            self.finished.emit(True, cands, "")
        except Exception as exc:
            self.finished.emit(False, [], str(exc))


class LookupDialog(QDialog):
    """Streamlined dialog for editing desensitized consensus text and applying a group name."""

    def __init__(
        self,
        db_path: str,
        group_id: str,
        lang: str = "zh",
        settings: dict[str, Any] | None = None,
        on_save_settings: Any = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.db_path = db_path
        self.group_id = group_id
        self.lang = lang
        self.settings: dict[str, Any] = settings if settings is not None else {}
        self._on_save_settings = on_save_settings
        self.selected_title: str = ""
        self._candidates: list[LookupCandidate] = []
        self._thread: QThread | None = None
        self._worker: AILookupWorker | None = None

        is_zh = lang == "zh"
        self.query = prepare_group_lookup(db_path, group_id)

        self.setWindowTitle("编辑文本 / 查原名" if is_zh else "Edit Text / Lookup Title")
        self.setMinimumSize(580, 400 if self._lookup_mode() == "web" else 480)
        layout = QVBoxLayout(self)

        privacy_note = QLabel(
            "隐私说明：不会上传原始音频或声纹。下方是从多条录音中提取的共识文本，可自由删改后再发送（模式与命名格式请在「设置」中调整）。"
            if is_zh
            else "Privacy: No raw audio or voiceprint is uploaded. Edit the consensus text below before sending (mode and naming format are configured in Settings)."
        )
        privacy_note.setWordWrap(True)
        privacy_note.setStyleSheet("color: #94a3b8; font-size: 12px;")
        layout.addWidget(privacy_note)

        lyrics_lbl = QLabel("共识文本（可编辑，多行）：" if is_zh else "Consensus text (editable, multi-line):")
        layout.addWidget(lyrics_lbl)

        self.query_edit = QPlainTextEdit(self.query.query_text)
        self.query_edit.setFixedHeight(120)
        layout.addWidget(self.query_edit)

        detail_lbl = QLabel(self.query.detail)
        detail_lbl.setWordWrap(True)
        detail_lbl.setStyleSheet("font-size: 12px; color: #94a3b8;")
        layout.addWidget(detail_lbl)

        act_row = QHBoxLayout()
        is_api = self._lookup_mode() == "api"
        self.ask_ai_btn = QPushButton(
            ("用此文本请求 AI 接口" if is_zh else "Ask AI API with Text")
            if is_api
            else ("用此文本问网页 AI" if is_zh else "Ask Web AI with Text")
        )
        self.ask_ai_btn.clicked.connect(self._on_ask_ai)
        self.copy_prompt_btn = QPushButton("仅复制提示词" if is_zh else "Copy Prompt Only")
        self.copy_prompt_btn.clicked.connect(self._copy_prompt_only)
        act_row.addWidget(self.ask_ai_btn)
        act_row.addWidget(self.copy_prompt_btn)
        act_row.addStretch(1)
        layout.addLayout(act_row)

        self.status_lbl = QLabel("")
        self.status_lbl.setWordWrap(True)
        layout.addWidget(self.status_lbl)

        self.results_list = QListWidget()
        self.results_list.currentRowChanged.connect(
            lambda _row: self._sync_candidate_to_title_edit()
        )
        self.results_list.itemDoubleClicked.connect(self._on_candidate_double_clicked)
        self.results_list.setVisible(is_api)
        layout.addWidget(self.results_list, 1)

        title_row = QHBoxLayout()
        title_lbl = QLabel("采用名称：" if is_zh else "Title to apply:")
        self.custom_title_edit = QLineEdit()
        self.custom_title_edit.setPlaceholderText(
            "可直接粘贴 AI 返回的名称，或点选候选自动填入"
            if is_zh
            else "Paste result here, or click a candidate above"
        )
        self.custom_title_edit.returnPressed.connect(self._apply_selected)
        self.paste_title_btn = QPushButton("粘贴" if is_zh else "Paste")
        self.paste_title_btn.clicked.connect(self._paste_title_from_clipboard)
        title_row.addWidget(title_lbl)
        title_row.addWidget(self.custom_title_edit, 1)
        title_row.addWidget(self.paste_title_btn)
        layout.addLayout(title_row)

        btns = QHBoxLayout()
        apply_btn = QPushButton("采用此名称" if is_zh else "Apply")
        apply_btn.clicked.connect(self._apply_selected)
        cancel_btn = QPushButton("取消" if is_zh else "Cancel")
        cancel_btn.clicked.connect(self.reject)
        btns.addStretch(1)
        btns.addWidget(apply_btn)
        btns.addWidget(cancel_btn)
        layout.addLayout(btns)

    def _lookup_mode(self) -> str:
        mode = str(self.settings.get("lookup_mode") or "web").strip().lower()
        return "api" if mode == "api" else "web"

    def _include_artist(self) -> bool:
        return bool(self.settings.get("include_artist", True))

    def _set_busy(self, busy: bool) -> None:
        self.ask_ai_btn.setEnabled(not busy)

    def _copy_prompt_only(self) -> None:
        text = self.query_edit.toPlainText().strip()
        if not text:
            return
        prompt = build_ai_identification_prompt(text, lang=self.lang)
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(prompt)
        self.status_lbl.setText(
            "已仅复制脱敏提示词到剪贴板（未打开网页）。"
            if self.lang == "zh"
            else "Desensitized prompt copied to clipboard (no browser opened)."
        )

    def _on_ask_ai(self) -> None:
        if self._lookup_mode() == "api":
            self._start_ai_lookup()
        else:
            text = self.query_edit.toPlainText().strip()
            _ok, msg = _launch_web_ai(text, self.settings, lang=self.lang)
            self.status_lbl.setText(msg)

    def _paste_title_from_clipboard(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is None:
            return
        raw = clipboard.text() or ""
        first_line = next((ln.strip() for ln in raw.splitlines() if ln.strip()), "")
        if first_line:
            self.custom_title_edit.setText(first_line)
            self.custom_title_edit.setFocus()
            self.custom_title_edit.selectAll()

    def _sync_candidate_to_title_edit(self) -> None:
        row = self.results_list.currentRow()
        if row < 0 or row >= len(self._candidates):
            return
        c = self._candidates[row]
        if self._include_artist() and c.artist:
            self.custom_title_edit.setText(f"{c.title} - {c.artist}")
        else:
            self.custom_title_edit.setText(c.title)

    def _on_candidate_double_clicked(self, _item) -> None:
        self._sync_candidate_to_title_edit()
        self._apply_selected()

    def _start_ai_lookup(self) -> None:
        text = self.query_edit.toPlainText().strip()
        if not text:
            return
        api_base = str(self.settings.get("ai_api_base", "")).strip()
        model = str(self.settings.get("ai_api_model", "")).strip()
        api_key = str(self.settings.get("ai_api_key", "")).strip()
        if not api_base or not model:
            self.status_lbl.setText(
                "请先在「设置」中配置 AI 接口地址与模型。"
                if self.lang == "zh"
                else "Please configure AI API Base URL and Model in Settings first."
            )
            return

        self._set_busy(True)
        self.status_lbl.setText("正在请求 AI 接口..." if self.lang == "zh" else "Querying AI API...")
        self.results_list.clear()
        self._candidates = []

        self._thread = QThread(self)
        self._worker = AILookupWorker(text, api_base, api_key, model, lang=self.lang)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_lookup_finished)
        self._worker.finished.connect(self._thread.quit)
        self._thread.start()

    def _on_lookup_finished(
        self, ok: bool, candidates: list[LookupCandidate], err: str
    ) -> None:
        self._set_busy(False)
        if not ok:
            self.status_lbl.setText(err)
            return
        self._candidates = candidates
        if not candidates:
            self.status_lbl.setText(
                "未找到匹配候选，可编辑文本后重试或手动输入名称。"
                if self.lang == "zh"
                else "No matches found. Edit the text and retry, or enter a name manually."
            )
            return
        self.status_lbl.setText(
            f"找到 {len(candidates)} 个候选" if self.lang == "zh" else f"Found {len(candidates)} match(es)"
        )
        for c in candidates:
            label = f"{c.title} - {c.artist}" if c.artist else c.title
            self.results_list.addItem(f"[{c.source}] {label}")
        self.results_list.setCurrentRow(0)

    def _apply_selected(self) -> None:
        typed = self.custom_title_edit.text().strip()
        if typed:
            self.selected_title = typed
            self.accept()
            return
        row = self.results_list.currentRow()
        if row < 0 or row >= len(self._candidates):
            return
        c = self._candidates[row]
        if self._include_artist() and c.artist:
            self.selected_title = f"{c.title} - {c.artist}"
        else:
            self.selected_title = c.title
        self.accept()

    def _cleanup_thread(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(1000)

    def done(self, result: int) -> None:
        self._cleanup_thread()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._cleanup_thread()
        super().closeEvent(event)


class OrganizeDialog(QDialog):
    def __init__(
        self,
        db_path: str,
        source_dir: str,
        default_target_dir: str,
        lang: str = "zh",
        default_action: str = "symlink",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.db_path = db_path
        self.source_dir = source_dir
        self.lang = lang
        is_zh = lang == "zh"

        self.setWindowTitle(tr(lang, "org_title"))
        self.setMinimumWidth(560)
        layout = QVBoxLayout(self)

        form = QFormLayout()
        self.action_combo = QComboBox()
        self.action_combo.addItem(tr(lang, "org_mode_symlink"), "symlink")
        self.action_combo.addItem(tr(lang, "org_mode_move"), "move")
        self.action_combo.addItem(tr(lang, "org_mode_copy"), "copy")
        a_idx = self.action_combo.findData(default_action)
        self.action_combo.setCurrentIndex(a_idx if a_idx >= 0 else 0)
        form.addRow(tr(lang, "org_mode"), self.action_combo)

        src_lbl = QLabel(source_dir or "-")
        src_lbl.setWordWrap(True)
        form.addRow(tr(lang, "org_source"), src_lbl)

        tgt_row = QHBoxLayout()
        self.target_edit = QLineEdit(default_target_dir or source_dir)
        browse_btn = QPushButton(tr(lang, "browse"))
        browse_btn.clicked.connect(self._pick_target)
        reset_btn = QPushButton(tr(lang, "org_use_source"))
        reset_btn.clicked.connect(lambda: self.target_edit.setText(self.source_dir))
        tgt_row.addWidget(self.target_edit, 1)
        tgt_row.addWidget(browse_btn)
        tgt_row.addWidget(reset_btn)
        form.addRow(tr(lang, "org_target"), tgt_row)
        layout.addLayout(form)

        self.preview_label = QLabel()
        self.preview_label.setWordWrap(True)
        self.preview_label.setStyleSheet("padding: 6px; border: 1px solid #475569; border-radius: 6px;")
        layout.addWidget(self.preview_label)

        self.note_lbl = QLabel("")
        self.note_lbl.setWordWrap(True)
        self.note_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        layout.addWidget(self.note_lbl)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

        self.action_combo.currentIndexChanged.connect(self._on_action_changed)
        self.target_edit.textChanged.connect(self._refresh_preview)
        self._on_action_changed()

    def _action(self) -> str:
        return str(self.action_combo.currentData() or "symlink")

    def _on_action_changed(self) -> None:
        is_move = self._action() == "move"
        self.note_lbl.setText(
            tr(self.lang, "org_note_move" if is_move else "org_note_export")
        )
        self._refresh_preview()

    def _pick_target(self) -> None:
        start = self.target_edit.text().strip() or self.source_dir or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(
            self, tr(self.lang, "org_target"), start
        )
        if chosen:
            self.target_edit.setText(chosen)

    def _refresh_preview(self) -> None:
        action = self._action()
        tgt = self.target_edit.text().strip() or (self.source_dir if action == "move" else "")
        ok_btn = self.buttons.button(QDialogButtonBox.StandardButton.Ok)

        if action != "move":
            if not tgt:
                self.preview_label.setText(tr(self.lang, "org_need_target"))
                ok_btn.setEnabled(False)
                return
            try:
                report = build_report_from_db(self.db_path)
            except Exception as exc:
                self.preview_label.setText(str(exc))
                ok_btn.setEnabled(False)
                return
            clusters = report.get("clusters", [])
            file_count = sum(len(c.get("files", [])) for c in clusters)
            if not clusters or file_count == 0:
                self.preview_label.setText(tr(self.lang, "org_no_groups"))
                ok_btn.setEnabled(False)
                return
            msg = tr(
                self.lang,
                "org_preview_export",
                groups=len(clusters),
                files=file_count,
                action=action,
                target=tgt,
            )
            if self.source_dir:
                try:
                    if Path(tgt).expanduser().resolve() == Path(self.source_dir).expanduser().resolve():
                        msg += "\n" + tr(self.lang, "org_warn_same_dir")
                except Exception:
                    pass
            self.preview_label.setText(msg)
            ok_btn.setEnabled(True)
            return

        if not self.source_dir or not Path(self.source_dir).is_dir():
            self.preview_label.setText(tr(self.lang, "org_need_source"))
            ok_btn.setEnabled(False)
            return
        try:
            plan = plan_moves(
                self.db_path,
                self.source_dir,
                target_dir=tgt,
                include_unclustered=True,
                use_category_dirs=True,
            )
        except Exception as exc:
            self.preview_label.setText(str(exc))
            ok_btn.setEnabled(False)
            return

        if not plan:
            self.preview_label.setText(tr(self.lang, "org_no_files"))
            ok_btn.setEnabled(False)
            return

        counts = Counter(item.group_folder for item in plan)
        lines = [f"  • {folder}: {cnt}" for folder, cnt in sorted(counts.items())[:12]]
        extra = f"\n  ... (+{len(counts) - 12} folders)" if len(counts) > 12 else ""
        header = tr(self.lang, "org_preview_move", count=len(plan))
        self.preview_label.setText(header + "\n" + "\n".join(lines) + extra)
        ok_btn.setEnabled(True)

    def values(self) -> tuple[str, bool, bool, str]:
        action = self._action()
        tgt = self.target_edit.text().strip() or (self.source_dir if action == "move" else "")
        return (tgt, True, True, action)


class AdvancedSettingsDialog(QDialog):
    def __init__(
        self,
        settings: dict[str, Any],
        parent: QWidget | None = None,
        lang: str = "zh",
    ) -> None:
        super().__init__(parent)
        self.lang = lang
        is_zh = lang == "zh"
        self._thread: QThread | None = None
        self._worker: FetchModelsWorker | None = None
        self._last_fetched_sig: tuple[str, str] | None = None

        self.setWindowTitle(tr(lang, "settings_title"))
        self.setMinimumWidth(560)
        root = QVBoxLayout(self)

        base_form = QFormLayout()
        self.db_edit = QLineEdit(str(settings.get("db_path", "recordings_cache.db")))
        self.whisper_combo = QComboBox()
        self.whisper_combo.addItems(["tiny", "base", "small", "medium", "large-v3-turbo"])
        self.whisper_combo.setCurrentText(str(settings.get("whisper_model", "small")))
        self.history_max_spin = QSpinBox()
        self.history_max_spin.setRange(5, 500)
        self.history_max_spin.setValue(int(settings.get("history_max_steps", 50)))
        self.organize_mode_combo = QComboBox()
        self.organize_mode_combo.addItem(tr(lang, "org_mode_symlink"), "symlink")
        self.organize_mode_combo.addItem(tr(lang, "org_mode_move"), "move")
        self.organize_mode_combo.addItem(tr(lang, "org_mode_copy"), "copy")
        saved_org_mode = str(settings.get("organize_action") or "symlink").strip().lower()
        om_i = self.organize_mode_combo.findData(saved_org_mode)
        self.organize_mode_combo.setCurrentIndex(om_i if om_i >= 0 else 0)
        base_form.addRow(tr(lang, "settings_db"), self.db_edit)
        base_form.addRow(tr(lang, "settings_whisper"), self.whisper_combo)
        base_form.addRow(tr(lang, "settings_history_max"), self.history_max_spin)
        base_form.addRow(tr(lang, "settings_organize_mode"), self.organize_mode_combo)

        self.lookup_mode_combo = QComboBox()
        self.lookup_mode_combo.addItem(tr(lang, "settings_lookup_web"), "web")
        self.lookup_mode_combo.addItem(tr(lang, "settings_lookup_api"), "api")
        saved_lookup_mode = str(settings.get("lookup_mode") or "web").strip().lower()
        lm_idx = self.lookup_mode_combo.findData(saved_lookup_mode)
        self.lookup_mode_combo.setCurrentIndex(lm_idx if lm_idx >= 0 else 0)
        base_form.addRow(tr(lang, "settings_lookup_mode"), self.lookup_mode_combo)
        root.addLayout(base_form)

        mode_hint = QLabel(tr(lang, "settings_lookup_hint"))
        mode_hint.setWordWrap(True)
        mode_hint.setStyleSheet("color: #94a3b8; font-size: 12px;")
        root.addWidget(mode_hint)

        # Web AI section
        self.web_ai_box = QWidget()
        web_form = QFormLayout(self.web_ai_box)
        web_form.setContentsMargins(12, 4, 0, 4)

        self.web_ai_combo = QComboBox()
        for entry in WEB_AI_PROVIDERS:
            label = entry["label_zh"] if is_zh else entry["label_en"]
            self.web_ai_combo.addItem(label, entry["id"])
        saved_provider = str(settings.get("web_ai_provider", "chatgpt"))
        p_idx = self.web_ai_combo.findData(saved_provider)
        if p_idx >= 0:
            self.web_ai_combo.setCurrentIndex(p_idx)

        self.web_ai_custom_edit = QLineEdit(str(settings.get("web_ai_custom_url", "")))
        self.web_ai_custom_edit.setPlaceholderText("https://example.com/?q={q}")

        self.web_ai_open_mode_combo = QComboBox()
        self.web_ai_open_mode_combo.addItem(tr(lang, "settings_web_private"), "private")
        self.web_ai_open_mode_combo.addItem(tr(lang, "settings_web_temp_chat"), "temp_chat")
        self.web_ai_open_mode_combo.addItem(tr(lang, "settings_web_normal"), "normal")
        saved_open_mode = _resolve_web_ai_open_mode(settings)
        om_idx = self.web_ai_open_mode_combo.findData(saved_open_mode)
        self.web_ai_open_mode_combo.setCurrentIndex(om_idx if om_idx >= 0 else 0)

        web_form.addRow(tr(lang, "settings_web_provider"), self.web_ai_combo)
        web_form.addRow(tr(lang, "settings_web_open_mode"), self.web_ai_open_mode_combo)
        web_form.addRow(tr(lang, "settings_web_custom_url"), self.web_ai_custom_edit)
        root.addWidget(self.web_ai_box)

        # AI API section
        self.ai_api_box = QWidget()
        api_form = QFormLayout(self.ai_api_box)
        api_form.setContentsMargins(12, 4, 0, 4)

        self.ai_api_provider_combo = QComboBox()
        for entry in AI_API_PROVIDERS:
            label = entry["label_zh"] if is_zh else entry["label_en"]
            self.ai_api_provider_combo.addItem(label, entry["id"])
        saved_api_provider = str(settings.get("ai_api_provider", "openai"))
        ap_idx = self.ai_api_provider_combo.findData(saved_api_provider)
        self.ai_api_provider_combo.setCurrentIndex(ap_idx if ap_idx >= 0 else 0)

        self.ai_base_edit = QLineEdit(str(settings.get("ai_api_base", "")))
        if not self.ai_base_edit.text().strip():
            default_base = next(
                (p["base_url"] for p in AI_API_PROVIDERS if p["id"] == saved_api_provider),
                "https://api.openai.com/v1",
            )
            self.ai_base_edit.setText(default_base)
        self.ai_base_edit.setPlaceholderText("https://api.openai.com/v1")

        self.ai_key_edit = QLineEdit(str(settings.get("ai_api_key", "")))
        self.ai_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.ai_key_edit.setPlaceholderText(tr(lang, "settings_api_key_ph"))

        model_row = QHBoxLayout()
        self.ai_model_combo = QComboBox()
        self.ai_model_combo.setEditable(True)
        saved_model = str(settings.get("ai_api_model", "")).strip()
        if saved_model:
            self.ai_model_combo.addItem(saved_model)
            self.ai_model_combo.setCurrentText(saved_model)
        self.ai_model_combo.setPlaceholderText("gpt-4o-mini / gemini-2.5-flash")
        self.fetch_models_btn = QPushButton(tr(lang, "settings_fetch_models"))
        self.fetch_models_btn.clicked.connect(self._fetch_models)
        model_row.addWidget(self.ai_model_combo, 1)
        model_row.addWidget(self.fetch_models_btn)

        self.ai_models_status_lbl = QLabel("")
        self.ai_models_status_lbl.setWordWrap(True)
        self.ai_models_status_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")

        self.ai_input_mode_combo = QComboBox()
        self.ai_input_mode_combo.addItem(tr(lang, "settings_payload_lyrics"), "lyrics_only")
        self.ai_input_mode_combo.addItem(tr(lang, "settings_payload_synth"), "lyrics_or_synth")
        saved_input_mode = str(settings.get("ai_input_mode", "lyrics_only"))
        im_idx = self.ai_input_mode_combo.findData(saved_input_mode)
        self.ai_input_mode_combo.setCurrentIndex(im_idx if im_idx >= 0 else 0)

        self.ai_auto_name_chk = QCheckBox(tr(lang, "settings_auto_name"))
        self.ai_auto_name_chk.setChecked(bool(settings.get("ai_auto_name_after_scan", True)))

        api_form.addRow(tr(lang, "settings_api_provider"), self.ai_api_provider_combo)
        api_form.addRow(tr(lang, "settings_api_base"), self.ai_base_edit)
        api_form.addRow(tr(lang, "settings_api_key"), self.ai_key_edit)
        api_form.addRow(tr(lang, "settings_api_model"), model_row)
        api_form.addRow("", self.ai_models_status_lbl)
        api_form.addRow(tr(lang, "settings_api_payload"), self.ai_input_mode_combo)
        api_form.addRow(self.ai_auto_name_chk)
        root.addWidget(self.ai_api_box)

        # Common naming & general options
        common_form = QFormLayout()
        self.include_artist_chk = QCheckBox(tr(lang, "settings_include_artist"))
        self.include_artist_chk.setChecked(bool(settings.get("include_artist", True)))

        self.auto_cm_chk = QCheckBox(tr(lang, "settings_auto_cm"))
        self.auto_cm_chk.setChecked(bool(settings.get("auto_cross_modal_merge", True)))

        self.debug_chk = QCheckBox(tr(lang, "settings_debug"))
        self.debug_chk.setChecked(bool(settings.get("debug_mode", False)))

        common_form.addRow(self.include_artist_chk)
        common_form.addRow(self.auto_cm_chk)
        common_form.addRow(self.debug_chk)
        root.addLayout(common_form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.lookup_mode_combo.currentIndexChanged.connect(self._sync_mode_visibility)
        self.ai_api_provider_combo.currentIndexChanged.connect(self._on_api_provider_changed)
        self.ai_key_edit.editingFinished.connect(self._maybe_auto_fetch_models)
        self._sync_mode_visibility()

    def _sync_mode_visibility(self) -> None:
        is_api = str(self.lookup_mode_combo.currentData()) == "api"
        self.web_ai_box.setVisible(not is_api)
        self.ai_api_box.setVisible(is_api)

    def _on_api_provider_changed(self) -> None:
        pid = str(self.ai_api_provider_combo.currentData() or "custom")
        base_url = next((p["base_url"] for p in AI_API_PROVIDERS if p["id"] == pid), "")
        if base_url:
            self.ai_base_edit.setText(base_url)
        if base_url and (self.ai_key_edit.text().strip() or pid == "ollama"):
            self._fetch_models()

    def _maybe_auto_fetch_models(self) -> None:
        base = self.ai_base_edit.text().strip()
        key = self.ai_key_edit.text().strip()
        if not base or not key:
            return
        sig = (base, key)
        if sig == self._last_fetched_sig:
            return
        self._fetch_models()

    def _fetch_models(self) -> None:
        is_zh = self.lang == "zh"
        base = self.ai_base_edit.text().strip()
        key = self.ai_key_edit.text().strip()
        if not base:
            self.ai_models_status_lbl.setText(
                "请先填写 API 接口地址。" if is_zh else "Enter API Base URL first."
            )
            return
        if self._thread is not None and self._thread.isRunning():
            return
        self._last_fetched_sig = (base, key)
        self.fetch_models_btn.setEnabled(False)
        self.ai_models_status_lbl.setText(
            "正在获取模型列表..." if is_zh else "Fetching models..."
        )
        self._thread = QThread(self)
        self._worker = FetchModelsWorker(base, key)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_models_fetched)
        self._worker.finished.connect(self._thread.quit)
        self._thread.start()

    def _on_models_fetched(self, ok: bool, models: list[str], err: str) -> None:
        is_zh = self.lang == "zh"
        self.fetch_models_btn.setEnabled(True)
        if not ok:
            self.ai_models_status_lbl.setText(err)
            return
        current = self.ai_model_combo.currentText().strip()
        self.ai_model_combo.blockSignals(True)
        self.ai_model_combo.clear()
        self.ai_model_combo.addItems(models)
        if current and current in models:
            self.ai_model_combo.setCurrentText(current)
        elif current:
            self.ai_model_combo.setEditText(current)
        elif models:
            self.ai_model_combo.setCurrentIndex(0)
        self.ai_model_combo.blockSignals(False)
        self.ai_models_status_lbl.setText(
            f"已获取 {len(models)} 个模型。" if is_zh else f"Loaded {len(models)} model(s)."
        )

    def _cleanup_thread(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(1000)

    def done(self, result: int) -> None:
        self._cleanup_thread()
        super().done(result)

    def closeEvent(self, event) -> None:  # noqa: N802
        self._cleanup_thread()
        super().closeEvent(event)

    def values(self) -> dict[str, Any]:
        return {
            "db_path": self.db_edit.text().strip() or "recordings_cache.db",
            "whisper_model": self.whisper_combo.currentText(),
            "history_max_steps": int(self.history_max_spin.value()),
            "organize_action": str(self.organize_mode_combo.currentData() or "symlink"),
            "lookup_mode": str(self.lookup_mode_combo.currentData() or "web"),
            "web_ai_provider": str(self.web_ai_combo.currentData() or "chatgpt"),
            "web_ai_custom_url": self.web_ai_custom_edit.text().strip(),
            "web_ai_open_mode": str(self.web_ai_open_mode_combo.currentData() or "private"),
            "ai_api_provider": str(self.ai_api_provider_combo.currentData() or "openai"),
            "ai_api_base": self.ai_base_edit.text().strip(),
            "ai_api_model": self.ai_model_combo.currentText().strip(),
            "ai_api_key": self.ai_key_edit.text().strip(),
            "ai_input_mode": str(self.ai_input_mode_combo.currentData() or "lyrics_only"),
            "ai_auto_name_after_scan": self.ai_auto_name_chk.isChecked(),
            "include_artist": self.include_artist_chk.isChecked(),
            "auto_cross_modal_merge": self.auto_cm_chk.isChecked(),
            "debug_mode": self.debug_chk.isChecked(),
        }


class MainWindow(QMainWindow):
    def __init__(
        self,
        db_path: str | Path = "recordings_cache.db",
        report_path: str | Path = "clusters.json",
        state_file: str | Path = _GUI_STATE_FILE,
    ) -> None:
        super().__init__()
        self.state_file = Path(state_file)
        self.lang = detect_system_language()
        self.settings: dict[str, Any] = {
            "lang": self.lang,
            "input_dir": "",
            "target_dir": "",
            "organized_root": "",
            "organized_by_category": True,
            "organize_action": "symlink",
            "db_path": str(Path(db_path).resolve()),
            "report_path": str(Path(report_path).resolve()),
            "mode": "auto",
            "whisper_model": "small",
            "history_max_steps": 50,
            "lookup_mode": "web",
            "ai_api_provider": "openai",
            "ai_api_base": "",
            "ai_api_model": "",
            "ai_api_key": "",
            "ai_input_mode": "lyrics_only",
            "ai_auto_name_after_scan": True,
            "include_artist": True,
            "web_ai_provider": "chatgpt",
            "web_ai_custom_url": "",
            "web_ai_open_mode": "private",
            "auto_cross_modal_merge": True,
            "debug_mode": False,
        }
        self._load_settings()
        saved_lang = str(self.settings.get("lang") or "").strip().lower()
        if saved_lang in SUPPORTED_LANG_CODES:
            self.lang = saved_lang

        self._history = UndoManager(
            max_steps=int(self.settings.get("history_max_steps", 50)),
            db_path=self.settings["db_path"],
        )
        self._pending_organize_before: tuple[list[dict[str, Any]], dict[str, tuple[str | None, str]]] | None = None
        self._pending_ai_group_id: str | None = None
        self._worker_thread: QThread | None = None
        self._worker: (
            ScanWorker
            | MoveWorker
            | ExportWorker
            | SingleGroupAIWorker
            | ReclassifyGroupWorker
            | RetranscribeGroupWorker
            | None
        ) = None
        self._report: dict[str, Any] | None = None
        self._selected_bucket_id: str | None = None
        self._current_file_paths: list[str] = []

        self._player = None
        self._audio_out = None
        self._init_audio_player()

        self.resize(1200, 740)
        icon = _app_icon()
        if not icon.isNull():
            self.setWindowIcon(icon)
        self._build_ui()
        self._apply_lang()
        self.refresh_data()

    def _init_audio_player(self) -> None:
        try:
            from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer

            self._audio_out = QAudioOutput(self)
            self._player = QMediaPlayer(self)
            self._player.setAudioOutput(self._audio_out)
            self._player.positionChanged.connect(self._on_audio_position)
            self._player.durationChanged.connect(self._on_audio_duration)
            self._player.playbackStateChanged.connect(self._on_audio_state)
        except Exception:
            self._player = None
            self._audio_out = None

    def _tr(self, key: str, **kwargs: object) -> str:
        return tr(self.lang, key, **kwargs)

    def _load_settings(self) -> None:
        if not self.state_file.is_file():
            return
        try:
            saved = json.loads(self.state_file.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                for key in self.settings:
                    if key in saved:
                        self.settings[key] = saved[key]
                # Migrate legacy boolean Web AI flags to mutually exclusive open mode
                if "web_ai_open_mode" not in saved:
                    self.settings["web_ai_open_mode"] = _resolve_web_ai_open_mode(saved)
                valid_providers = {p["id"] for p in WEB_AI_PROVIDERS}
                if self.settings.get("web_ai_provider") not in valid_providers:
                    self.settings["web_ai_provider"] = "chatgpt"
                valid_open_modes = {"private", "temp_chat", "normal"}
                if self.settings.get("web_ai_open_mode") not in valid_open_modes:
                    self.settings["web_ai_open_mode"] = "private"
                if self.settings.get("lookup_mode") not in {"web", "api"}:
                    self.settings["lookup_mode"] = "web"
        except Exception:
            pass

    def _save_settings(self) -> None:
        try:
            self.settings["lang"] = self.lang
            self.settings["input_dir"] = self.dir_edit.text().strip()
            self.settings["mode"] = self.mode_combo.currentData()
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            self.state_file.write_text(
                json.dumps(self.settings, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _build_ui(self) -> None:
        central = QWidget(self)
        self.setCentralWidget(central)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(12, 12, 12, 10)
        root_layout.setSpacing(8)

        # Row 1: directory selector + language selector
        row1 = QHBoxLayout()
        self.dir_label = QLabel()
        self.dir_edit = QLineEdit(str(self.settings.get("input_dir", "")))
        self.dir_edit.setPlaceholderText("/path/to/recordings")
        self.browse_btn = QPushButton()
        self.browse_btn.clicked.connect(self._pick_dir)
        self.lang_combo = QComboBox()
        for code, label in SUPPORTED_LANGUAGES:
            self.lang_combo.addItem(label, code)
        self.lang_combo.setCurrentIndex(max(0, self.lang_combo.findData(self.lang)))
        self.lang_combo.currentIndexChanged.connect(self._on_lang_combo_changed)
        row1.addWidget(self.dir_label)
        row1.addWidget(self.dir_edit, 1)
        row1.addWidget(self.browse_btn)
        row1.addWidget(self.lang_combo)
        root_layout.addLayout(row1)

        # Row 2: mode, categories, settings, undo/redo, primary actions
        row2 = QHBoxLayout()
        self.mode_combo = QComboBox()
        self.mode_combo.addItem("", "auto")
        self.mode_combo.addItem("", "instrumental")
        self.mode_combo.addItem("", "vocal")
        self.mode_combo.setCurrentIndex(
            max(0, self.mode_combo.findData(self.settings.get("mode", "auto")))
        )

        self.cat_btn = QPushButton()
        self.cat_btn.clicked.connect(self._open_categories)
        self.adv_btn = QPushButton()
        self.adv_btn.clicked.connect(self._open_advanced_settings)
        self.undo_btn = QPushButton()
        self.undo_btn.clicked.connect(self._on_undo)
        self.redo_btn = QPushButton()
        self.redo_btn.clicked.connect(self._on_redo)
        self.history_btn = QPushButton()
        self.history_btn.setCheckable(True)
        self.history_btn.toggled.connect(self._toggle_history_panel)

        self.scan_btn = QPushButton()
        self.scan_btn.setDefault(True)
        self.scan_btn.clicked.connect(lambda: self._start_scan_worker(do_scan=True, do_reset=False))
        self.organize_btn = QPushButton()
        self.organize_btn.clicked.connect(self._on_organize_clicked)
        self.relocate_btn = QPushButton()
        self.relocate_btn.clicked.connect(self._on_relocate_clicked)

        self.cancel_btn = QPushButton()
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._on_cancel_worker)

        row2.addWidget(self.mode_combo)
        row2.addWidget(self.cat_btn)
        row2.addWidget(self.adv_btn)
        row2.addWidget(self.undo_btn)
        row2.addWidget(self.redo_btn)
        row2.addWidget(self.history_btn)
        row2.addStretch(1)
        row2.addWidget(self.scan_btn)
        row2.addWidget(self.organize_btn)
        row2.addWidget(self.relocate_btn)
        row2.addWidget(self.cancel_btn)
        root_layout.addLayout(row2)

        QShortcut(QKeySequence.StandardKey.Undo, self).activated.connect(self._on_undo)
        QShortcut(QKeySequence.StandardKey.Redo, self).activated.connect(self._on_redo)

        # Progress row
        prog_row = QHBoxLayout()
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        self.status_label = QLabel()
        prog_row.addWidget(self.progress_bar, 1)
        prog_row.addWidget(self.status_label)
        root_layout.addLayout(prog_row)

        splitter = QSplitter(Qt.Orientation.Horizontal)

        # Left pane: categories filter + persistent groups
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.filter_combo = QComboBox()
        self.filter_combo.currentIndexChanged.connect(self._populate_group_list)
        left_layout.addWidget(self.filter_combo)

        self.group_list = QListWidget()
        self.group_list.currentItemChanged.connect(self._on_group_selected)
        left_layout.addWidget(self.group_list, 1)

        f2 = QShortcut(QKeySequence("F2"), self.group_list)
        f2.activated.connect(self._focus_inline_rename)

        grp_btns = QHBoxLayout()
        self.rename_btn = QPushButton()
        self.rename_btn.clicked.connect(self._focus_inline_rename)
        self.merge_btn = QPushButton()
        self.merge_btn.clicked.connect(self._on_merge_group)
        self.recluster_one_btn = QPushButton()
        self.recluster_one_btn.clicked.connect(self._on_recluster_single_group)
        self.reclassify_btn = QPushButton()
        self.reclassify_btn.clicked.connect(self._on_reclassify_group)
        self.reclassify_btn.setVisible(bool(self.settings.get("debug_mode", False)))
        self.reset_groups_btn = QPushButton()
        self.reset_groups_btn.clicked.connect(self._on_reset_groups)
        self.reset_groups_btn.setVisible(bool(self.settings.get("debug_mode", False)))
        grp_btns.addWidget(self.rename_btn)
        grp_btns.addWidget(self.merge_btn)
        grp_btns.addWidget(self.recluster_one_btn)
        grp_btns.addWidget(self.reclassify_btn)
        grp_btns.addWidget(self.reset_groups_btn)
        left_layout.addLayout(grp_btns)

        # Right pane: inline group editor + files + audio player
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(0, 0, 0, 0)

        editor_row = QHBoxLayout()
        self.inline_name_lbl = QLabel()
        self.inline_name_edit = QLineEdit()
        self.inline_name_edit.returnPressed.connect(self._save_inline_rename)
        self.inline_save_btn = QPushButton()
        self.inline_save_btn.clicked.connect(self._save_inline_rename)
        self.inline_cat_lbl = QLabel()
        self.inline_cat_combo = QComboBox()
        self.inline_cat_combo.currentIndexChanged.connect(self._on_group_category_changed)
        self.inline_lookup_btn = QPushButton()
        self.inline_lookup_btn.clicked.connect(self._on_lookup_title)
        self.inline_quick_ai_btn = QPushButton()
        self.inline_quick_ai_btn.clicked.connect(self._on_quick_web_ai)
        self.inline_synth_btn = QPushButton()
        self.inline_synth_btn.clicked.connect(self._on_synth_melody)
        editor_row.addWidget(self.inline_name_lbl)
        editor_row.addWidget(self.inline_name_edit, 1)
        editor_row.addWidget(self.inline_save_btn)
        editor_row.addWidget(self.inline_cat_lbl)
        editor_row.addWidget(self.inline_cat_combo)
        editor_row.addWidget(self.inline_lookup_btn)
        editor_row.addWidget(self.inline_quick_ai_btn)
        editor_row.addWidget(self.inline_synth_btn)
        right_layout.addLayout(editor_row)

        right_top = QHBoxLayout()
        self.group_header = QLabel("")
        self.group_header.setWordWrap(True)
        self.only_root_chk = QCheckBox()
        self.only_root_chk.stateChanged.connect(self._populate_file_table)
        right_top.addWidget(self.group_header, 1)
        right_top.addWidget(self.only_root_chk)
        right_layout.addLayout(right_top)

        self.file_table = QTableWidget(0, 5)
        self.file_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.file_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.file_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.file_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.file_table.customContextMenuRequested.connect(self._on_file_context_menu)
        file_header = self.file_table.horizontalHeader()
        for col in range(5):
            file_header.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
        file_header.setStretchLastSection(True)
        self.file_table.setColumnWidth(0, 210)
        self.file_table.setColumnWidth(1, 66)
        self.file_table.setColumnWidth(2, 80)
        self.file_table.setColumnWidth(3, 180)
        self.file_table.itemDoubleClicked.connect(lambda _item: self._play_selected())
        right_layout.addWidget(self.file_table, 1)

        file_btns = QHBoxLayout()
        self.move_file_btn = QPushButton()
        self.move_file_btn.clicked.connect(self._on_move_file)
        self.unassign_btn = QPushButton()
        self.unassign_btn.clicked.connect(self._on_unassign_file)
        file_btns.addWidget(self.move_file_btn)
        file_btns.addWidget(self.unassign_btn)
        file_btns.addStretch(1)
        right_layout.addLayout(file_btns)

        player_row = QHBoxLayout()
        self.play_btn = QPushButton()
        self.play_btn.clicked.connect(self._toggle_play_pause)
        self.stop_btn = QPushButton()
        self.stop_btn.clicked.connect(self._stop_audio)
        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 0)
        self.seek_slider.sliderMoved.connect(self._on_seek)
        self.time_label = QLabel("00:00 / 00:00")
        player_row.addWidget(self.play_btn)
        player_row.addWidget(self.stop_btn)
        player_row.addWidget(self.seek_slider, 1)
        player_row.addWidget(self.time_label)
        right_layout.addLayout(player_row)

        # Collapsible Adobe-style history snapshot panel
        self.history_panel = QWidget()
        hist_layout = QVBoxLayout(self.history_panel)
        hist_layout.setContentsMargins(6, 0, 0, 0)
        self.history_title_lbl = QLabel()
        self.history_title_lbl.setStyleSheet("font-weight: bold;")
        self.history_list = QListWidget()
        self.history_list.setMinimumWidth(210)
        self.history_list.currentRowChanged.connect(self._on_history_jump)
        self.history_hint_lbl = QLabel()
        self.history_hint_lbl.setWordWrap(True)
        self.history_hint_lbl.setStyleSheet("color: #94a3b8; font-size: 11px;")
        hist_layout.addWidget(self.history_title_lbl)
        hist_layout.addWidget(self.history_list, 1)
        hist_layout.addWidget(self.history_hint_lbl)
        self.history_panel.setVisible(False)

        splitter.addWidget(left)
        splitter.addWidget(right)
        splitter.addWidget(self.history_panel)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        splitter.setStretchFactor(2, 0)
        root_layout.addWidget(splitter, 1)

    def _apply_lang(self) -> None:
        self.setWindowTitle(self._tr("title"))
        self.dir_label.setText(self._tr("dir_label"))
        self.dir_edit.setPlaceholderText(self._tr("dir_placeholder"))
        self.browse_btn.setText(self._tr("browse"))
        self.lang_combo.blockSignals(True)
        l_idx = self.lang_combo.findData(self.lang)
        if l_idx >= 0:
            self.lang_combo.setCurrentIndex(l_idx)
        self.lang_combo.blockSignals(False)
        self.mode_combo.setItemText(0, self._tr("mode_auto"))
        self.mode_combo.setItemText(1, self._tr("mode_inst"))
        self.mode_combo.setItemText(2, self._tr("mode_vocal"))
        self.cat_btn.setText(self._tr("categories"))
        self.adv_btn.setText(self._tr("advanced"))
        self.undo_btn.setText(self._tr("btn_undo"))
        self.redo_btn.setText(self._tr("btn_redo"))
        self.history_btn.setText(self._tr("btn_history"))
        self.history_title_lbl.setText(self._tr("history_title"))
        self.history_hint_lbl.setText(self._tr("history_hint"))
        self.scan_btn.setText(self._tr("btn_scan"))
        self.organize_btn.setText(self._tr("btn_organize"))
        self.relocate_btn.setText(self._tr("btn_relocate"))
        self.cancel_btn.setText(self._tr("btn_cancel"))
        self.rename_btn.setText(self._tr("btn_rename"))
        self.merge_btn.setText(self._tr("btn_merge"))
        self.recluster_one_btn.setText(self._tr("btn_recluster_one"))
        self.reclassify_btn.setText(self._tr("btn_reclassify"))
        self.reclassify_btn.setToolTip(self._tr("btn_reclassify_tip"))
        self.reset_groups_btn.setText(self._tr("btn_reset_groups"))
        self.reset_groups_btn.setToolTip(self._tr("btn_reset_groups_tip"))
        is_debug = bool(self.settings.get("debug_mode", False))
        self.reclassify_btn.setVisible(is_debug)
        self.reset_groups_btn.setVisible(is_debug)
        self.inline_name_lbl.setText(self._tr("inline_name"))
        self.inline_save_btn.setText(self._tr("inline_save"))
        self.inline_cat_lbl.setText(self._tr("inline_cat"))
        self.inline_lookup_btn.setText(self._tr("inline_lookup"))
        self.inline_quick_ai_btn.setText(self._tr("inline_quick_ai"))
        self.inline_quick_ai_btn.setToolTip(self._tr("inline_quick_ai_tip"))
        self.inline_synth_btn.setText(self._tr("inline_synth"))
        self.only_root_chk.setText(self._tr("only_in_root"))
        self._apply_file_table_headers()
        self.move_file_btn.setText(self._tr("btn_move_file"))
        self.unassign_btn.setText(self._tr("btn_unassign"))
        self.play_btn.setText(self._tr("btn_play"))
        self.stop_btn.setText(self._tr("btn_stop"))
        self.status_label.setText(self._tr("ready"))
        self._update_undo_button()
        self._populate_category_combos()
        self._populate_group_list()

    def _on_lang_combo_changed(self) -> None:
        code = str(self.lang_combo.currentData() or "en").strip().lower()
        if code in SUPPORTED_LANG_CODES and code != self.lang:
            self.lang = code
            self._save_settings()
            self._apply_lang()

    def _toggle_lang(self) -> None:
        self.lang = "en" if self.lang == "zh" else "zh"
        self._save_settings()
        self._apply_lang()

    def _toggle_history_panel(self, visible: bool) -> None:
        self.history_panel.setVisible(bool(visible))
        if visible:
            self._refresh_history_panel()

    def _refresh_history_panel(self) -> None:
        entries, current_idx = self._history.timeline()
        self.history_list.blockSignals(True)
        self.history_list.clear()
        for entry in entries:
            if entry["is_initial"]:
                text = self._tr("history_initial")
            else:
                ts = entry["timestamp"]
                lbl = entry["label"]
                text = f"{ts} · {lbl}" if ts else lbl
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, entry["index"])
            if entry["index"] == current_idx:
                font = item.font()
                font.setBold(True)
                item.setFont(font)
                item.setBackground(QColor(56, 189, 248, 45))
            elif entry["is_future"]:
                font = item.font()
                font.setItalic(True)
                item.setFont(font)
                item.setForeground(QColor("#94a3b8"))
            self.history_list.addItem(item)
        if 0 <= current_idx < self.history_list.count():
            self.history_list.setCurrentRow(current_idx)
        self.history_list.blockSignals(False)

    def _on_history_jump(self, row: int) -> None:
        if row < 0:
            return
        if self._worker_thread is not None and self._worker_thread.isRunning():
            self._refresh_history_panel()
            return
        item = self.history_list.item(row)
        if item is None:
            return
        target_idx = int(item.data(Qt.ItemDataRole.UserRole))
        if target_idx == self._history.current_index():
            return
        landed_label = self._history.jump_to(target_idx, self.settings["db_path"])
        build_report_from_db(self.settings["db_path"], out_path=self.settings["report_path"])
        self.refresh_data()
        display = landed_label or self._tr("history_initial")
        self.status_label.setText(self._tr("history_jumped", label=display))

    def _pick_dir(self) -> None:
        start = self.dir_edit.text().strip() or str(Path.home())
        chosen = QFileDialog.getExistingDirectory(self, self._tr("dir_label"), start)
        if chosen:
            self.dir_edit.setText(chosen)
            self._save_settings()
            self._populate_file_table()

    def _open_categories(self) -> None:
        dlg = CategoryManagerDialog(self.settings["db_path"], lang=self.lang, parent=self)
        dlg.exec()
        dlg.deleteLater()
        db = Path(self.settings["db_path"])
        if db.exists():
            build_report_from_db(db, out_path=self.settings["report_path"])
        self.refresh_data()

    def _resolve_organized_root(self) -> str:
        org_root = str(self.settings.get("organized_root") or "").strip()
        if org_root:
            return org_root
        db = Path(self.settings["db_path"])
        if not db.exists():
            return ""
        try:
            with FeatureCache(db) as cache:
                latest = cache.get_latest_active_move_batch()
            if latest is not None:
                batch, _items = latest
                if batch.root_dir and str(batch.root_dir).strip():
                    self.settings["organized_root"] = str(batch.root_dir).strip()
                    self._save_settings()
                    return self.settings["organized_root"]
        except Exception:
            pass
        return ""

    def _is_move_mode(self) -> bool:
        return str(self.settings.get("organize_action", "symlink")).strip().lower() == "move"

    def _apply_file_table_headers(self) -> None:
        if self._is_move_mode():
            headers = [
                self._tr("col_file"),
                self._tr("col_dur"),
                self._tr("col_status"),
                self._tr("col_auto_group"),
                self._tr("col_orig_path"),
            ]
        else:
            headers = [
                self._tr("col_file"),
                self._tr("col_dur"),
                self._tr("col_status"),
                self._tr("col_cur_path"),
                self._tr("col_auto_group"),
            ]
        self.file_table.setHorizontalHeaderLabels(headers)

    def _open_advanced_settings(self) -> None:
        old_db = str(self.settings.get("db_path", ""))
        dlg = AdvancedSettingsDialog(self.settings, self, lang=self.lang)
        if dlg.exec() == QDialog.DialogCode.Accepted:
            self.settings.update(dlg.values())
            self._history.set_max_steps(int(self.settings.get("history_max_steps", 50)))
            if str(self.settings.get("db_path", "")) != old_db:
                self._history.set_db_path(self.settings["db_path"], load_existing=True)
            self._save_settings()
            is_debug = bool(self.settings.get("debug_mode", False))
            self.reclassify_btn.setVisible(is_debug)
            self.reset_groups_btn.setVisible(is_debug)
            self._apply_file_table_headers()
            self.refresh_data()
        dlg.deleteLater()

    def _update_undo_button(self) -> None:
        can_u = self._history.can_undo()
        can_r = self._history.can_redo()
        self.undo_btn.setEnabled(can_u)
        self.redo_btn.setEnabled(can_r)
        self.undo_btn.setToolTip(
            f"{self._tr('btn_undo')}: {self._history.undo_label()} (Ctrl+Z)"
            if can_u
            else f"{self._tr('btn_undo')} (Ctrl+Z)"
        )
        self.redo_btn.setToolTip(
            f"{self._tr('btn_redo')}: {self._history.redo_label()} (Ctrl+Y)"
            if can_r
            else f"{self._tr('btn_redo')} (Ctrl+Y)"
        )
        self._refresh_history_panel()

    def _run_undoable_edit(
        self,
        label: str,
        mutate_fn: Any,
        sync_group_ids: list[str] | set[str] | None = None,
    ) -> Any:
        db = self.settings["db_path"]
        with FeatureCache(db) as cache:
            before_g, before_a = cache.snapshot_state()
        result = mutate_fn()
        disk_moves: list[tuple[str, str]] = []
        created_dirs: list[str] = []
        org_root = self._resolve_organized_root()
        if org_root and sync_group_ids:
            extra_roots = [self.dir_edit.text().strip()] if self.dir_edit.text().strip() else None
            disk_moves, created_dirs = sync_groups_on_disk(
                db,
                sync_group_ids,
                org_root,
                use_category_dirs=bool(self.settings.get("organized_by_category", True)),
                extra_source_roots=extra_roots,
            )
        with FeatureCache(db) as cache:
            after_g, after_a = cache.snapshot_state()
        self._history.push(
            HistoryStep(
                label=label,
                before_groups=before_g,
                after_groups=after_g,
                before_assignments=before_a,
                after_assignments=after_a,
                disk_moves=disk_moves,
                created_dirs=created_dirs,
            )
        )
        build_report_from_db(db, out_path=self.settings["report_path"])
        self.refresh_data()
        return result

    def _on_undo(self) -> None:
        if not self._history.can_undo():
            return
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return
        label = self._history.undo(self.settings["db_path"])
        build_report_from_db(self.settings["db_path"], out_path=self.settings["report_path"])
        self.refresh_data()
        self.status_label.setText(self._tr("undone", label=label))

    def _on_redo(self) -> None:
        if not self._history.can_redo():
            return
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return
        label = self._history.redo(self.settings["db_path"])
        build_report_from_db(self.settings["db_path"], out_path=self.settings["report_path"])
        self.refresh_data()
        self.status_label.setText(self._tr("redone", label=label))

    def _populate_category_combos(self) -> None:
        cats = (self._report or {}).get("categories", [])
        prev_flt = self.filter_combo.currentData() or "all"
        self.filter_combo.blockSignals(True)
        self.filter_combo.clear()
        self.filter_combo.addItem(self._tr("filter_all"), "all")
        for c in cats:
            self.filter_combo.addItem(c["name"], f"cat:{c['id']}")
        unc_total = 0
        if self._report is not None:
            unc_dict = self._report.get("unclustered") or {}
            unc_total = sum(len(v) for v in unc_dict.values())
        if unc_total > 0:
            self.filter_combo.addItem(self._tr("filter_unclustered"), "unclustered")
        idx = self.filter_combo.findData(prev_flt)
        self.filter_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.filter_combo.blockSignals(False)

        self.inline_cat_combo.blockSignals(True)
        self.inline_cat_combo.clear()
        for c in cats:
            self.inline_cat_combo.addItem(c["name"], c["id"])
        self.inline_cat_combo.blockSignals(False)

    def refresh_data(self) -> None:
        db = Path(self.settings["db_path"])
        if db.exists():
            self._report = build_report_from_db(db)
        else:
            self._report = None
        self._update_undo_button()
        self._populate_category_combos()
        self._populate_group_list()

    def _populate_group_list(self) -> None:
        prev_id = self._selected_bucket_id
        self.group_list.blockSignals(True)
        self.group_list.clear()

        if self._report is not None:
            flt = str(self.filter_combo.currentData() or "all")
            clusters = self._report.get("clusters", [])
            if flt == "all" or flt.startswith("cat:"):
                cat_filter = flt.removeprefix("cat:") if flt.startswith("cat:") else None
                for c in clusters:
                    if cat_filter is not None and c.get("category_id", c["modality"]) != cat_filter:
                        continue
                    cat_lbl = c.get("category_name") or c["modality"]
                    if c["id"] == ORIGINAL_LOCATION_GROUP_ID:
                        name = self._tr("group_original_location")
                        id_suffix = ""
                    else:
                        name = c.get("name") or c["id"]
                        id_suffix = f" ({c['id']})" if c.get("name") else ""
                    label = f"[{cat_lbl}] {name}{id_suffix} · {c['size']} · {c['avg_duration_sec']:.1f}s"
                    item = QListWidgetItem(label)
                    item.setData(Qt.ItemDataRole.UserRole, c["id"])
                    self.group_list.addItem(item)

            if flt in ("all", "unclustered"):
                unc = self._report.get("unclustered", {})
                for mod, key in (
                    ("vocal", "unclustered_vocal"),
                    ("instrumental", "unclustered_inst"),
                    ("too_short", "unclustered_short"),
                ):
                    files = unc.get(mod, [])
                    if not files:
                        continue
                    item = QListWidgetItem(f"{self._tr(key)} · {len(files)}")
                    item.setData(Qt.ItemDataRole.UserRole, f"unclustered_{mod}")
                    self.group_list.addItem(item)

        self.group_list.blockSignals(False)

        if self.group_list.count() > 0:
            target_row = 0
            if prev_id:
                for row in range(self.group_list.count()):
                    if self.group_list.item(row).data(Qt.ItemDataRole.UserRole) == prev_id:
                        target_row = row
                        break
            self.group_list.setCurrentRow(target_row)
            self._selected_bucket_id = self.group_list.item(target_row).data(
                Qt.ItemDataRole.UserRole
            )
        else:
            self._selected_bucket_id = None
        self._sync_inline_editor()
        self._populate_file_table()

    def _on_group_selected(self, current: QListWidgetItem | None, _prev) -> None:
        self._selected_bucket_id = (
            current.data(Qt.ItemDataRole.UserRole) if current is not None else None
        )
        self._sync_inline_editor()
        self._populate_file_table()

    def _get_selected_cluster(self) -> dict[str, Any] | None:
        if not self._report or not self._selected_bucket_id:
            return None
        if self._selected_bucket_id.startswith("unclustered_"):
            return None
        for c in self._report.get("clusters", []):
            if c["id"] == self._selected_bucket_id:
                return c
        return None

    def _sync_inline_editor(self) -> None:
        cluster = self._get_selected_cluster()
        enabled = cluster is not None
        self.inline_name_edit.setEnabled(enabled)
        self.inline_save_btn.setEnabled(enabled)
        self.inline_cat_combo.setEnabled(enabled)
        self.inline_synth_btn.setEnabled(enabled)
        self.reclassify_btn.setEnabled(enabled)
        has_lyrics = bool(cluster.get("preview_lyrics")) if cluster is not None else False
        allow_synth_api = (
            str(self.settings.get("lookup_mode", "web")) == "api"
            and str(self.settings.get("ai_input_mode", "lyrics_only")) == "lyrics_or_synth"
        )
        self.inline_lookup_btn.setEnabled(has_lyrics)
        self.inline_quick_ai_btn.setEnabled(enabled and (has_lyrics or allow_synth_api))

        self.inline_cat_combo.blockSignals(True)
        if cluster is not None:
            self.inline_name_edit.setText(cluster.get("name", ""))
            self.inline_name_edit.setPlaceholderText(cluster["id"])
            idx = self.inline_cat_combo.findData(cluster.get("category_id", cluster["modality"]))
            if idx >= 0:
                self.inline_cat_combo.setCurrentIndex(idx)
        else:
            self.inline_name_edit.setText("")
            self.inline_name_edit.setPlaceholderText("")
        self.inline_cat_combo.blockSignals(False)

    def _focus_inline_rename(self) -> None:
        if self._get_selected_cluster() is None:
            return
        self.inline_name_edit.setFocus()
        self.inline_name_edit.selectAll()

    def _save_inline_rename(self) -> None:
        cluster = self._get_selected_cluster()
        if cluster is None:
            return
        new_name = self.inline_name_edit.text().strip()
        gid = cluster["id"]
        label = f"重命名 {gid} → {new_name or gid}" if self.lang == "zh" else f"Rename {gid}"

        def _do() -> None:
            with FeatureCache(self.settings["db_path"]) as cache:
                cache.rename_group(gid, new_name)

        self._run_undoable_edit(label, _do, sync_group_ids=[gid])
        self.status_label.setText(f"Renamed {gid} → {new_name or gid}")

    def _on_group_category_changed(self) -> None:
        cluster = self._get_selected_cluster()
        if cluster is None:
            return
        new_cat_id = self.inline_cat_combo.currentData()
        if not new_cat_id or new_cat_id == cluster.get("category_id"):
            return
        gid = cluster["id"]
        target_cat_id = str(new_cat_id)
        label = f"切换大类 {gid} → {target_cat_id}" if self.lang == "zh" else f"Change category {gid}"

        def _do() -> None:
            with FeatureCache(self.settings["db_path"]) as cache:
                cache.set_group_category(gid, target_cat_id)

        self._run_undoable_edit(label, _do, sync_group_ids=[gid])

        cats = {c["id"]: c for c in (self._report or {}).get("categories", [])}
        cat = cats.get(target_cat_id)
        if (
            cat
            and cat.get("strategy") == "vocal"
            and not cluster.get("preview_lyrics")
            and not (self._worker_thread is not None and self._worker_thread.isRunning())
        ):
            self._set_busy(True)
            self.cancel_btn.setVisible(False)
            self.progress_bar.setValue(0)
            self.status_label.setText(
                f"已切换大类，正在为 {gid} 后台提取文本以支持查歌名..."
                if self.lang == "zh"
                else f"Category updated. Transcribing {gid} in background..."
            )
            self._worker_thread = QThread(self)
            self._worker = RetranscribeGroupWorker(
                db_path=self.settings["db_path"],
                report_path=self.settings["report_path"],
                group_id=gid,
                whisper_model=str(self.settings.get("whisper_model", "small")),
                only_missing=True,
                target_category_id=target_cat_id,
                lang=self.lang,
            )
            self._worker.moveToThread(self._worker_thread)
            self._worker_thread.started.connect(self._worker.run)
            self._worker.progress.connect(self._on_file_op_progress)
            self._worker.finished.connect(self._on_file_op_finished)
            self._worker.finished.connect(self._worker_thread.quit)
            self._worker_thread.start()

    def _on_lookup_title(self) -> None:
        cluster = self._get_selected_cluster()
        if cluster is None:
            QMessageBox.information(self, self._tr("title"), self._tr("no_group"))
            return
        dlg = LookupDialog(
            self.settings["db_path"],
            cluster["id"],
            lang=self.lang,
            settings=self.settings,
            on_save_settings=self._save_settings,
            parent=self,
        )
        if dlg.exec() == QDialog.DialogCode.Accepted and dlg.selected_title:
            gid = cluster["id"]
            new_title = dlg.selected_title
            label = f"重命名 {gid} → {new_title}" if self.lang == "zh" else f"Rename {gid}"

            def _do() -> None:
                with FeatureCache(self.settings["db_path"]) as cache:
                    cache.rename_group(gid, new_title)

            self._run_undoable_edit(label, _do, sync_group_ids=[gid])
            self.status_label.setText(f"Renamed {gid} → {new_title}")

    def _on_quick_web_ai(self) -> None:
        cluster = self._get_selected_cluster()
        if cluster is None:
            QMessageBox.information(self, self._tr("title"), self._tr("no_group"))
            return

        if str(self.settings.get("lookup_mode", "web")) == "api":
            api_base = str(self.settings.get("ai_api_base", "")).strip()
            api_model = str(self.settings.get("ai_api_model", "")).strip()
            api_key = str(self.settings.get("ai_api_key", "")).strip()
            if not api_base or not api_model:
                QMessageBox.information(
                    self,
                    self._tr("title"),
                    "请先在「设置」中填写 AI 接口地址与模型。"
                    if self.lang == "zh"
                    else "Please configure AI API Base URL and Model in Settings first.",
                )
                return
            if self._worker_thread is not None and self._worker_thread.isRunning():
                return
            gid = cluster["id"]
            self._pending_ai_group_id = gid
            self._set_busy(True)
            self.cancel_btn.setVisible(False)
            self.progress_bar.setRange(0, 0)
            self.status_label.setText(
                f"正在通过 AI 接口识别 {gid}..." if self.lang == "zh" else f"Identifying {gid} via AI API..."
            )
            self._worker_thread = QThread(self)
            self._worker = SingleGroupAIWorker(
                db_path=self.settings["db_path"],
                group_id=gid,
                api_base=api_base,
                api_key=api_key,
                model=api_model,
                allow_synth_audio=str(self.settings.get("ai_input_mode", "lyrics_only")) == "lyrics_or_synth",
                include_artist=bool(self.settings.get("include_artist", True)),
                lang=self.lang,
            )
            self._worker.moveToThread(self._worker_thread)
            self._worker_thread.started.connect(self._worker.run)
            self._worker.finished.connect(self._on_single_ai_finished)
            self._worker.finished.connect(self._worker_thread.quit)
            self._worker_thread.start()
            return

        query = prepare_group_lookup(self.settings["db_path"], cluster["id"])
        if query.kind != "lyrics" or not query.query_text.strip():
            self.status_label.setText(
                "当前分组没有可用的共识文本。" if self.lang == "zh" else "No usable consensus text for this group."
            )
            return
        ok, msg = _launch_web_ai(query.query_text, self.settings, lang=self.lang)
        self.status_label.setText(msg)
        if ok:
            self.inline_name_edit.setFocus()
            self.inline_name_edit.selectAll()

    def _on_single_ai_finished(self, ok: bool, name: str, detail: str) -> None:
        self.progress_bar.setRange(0, 100)
        self._set_busy(False)
        gid = self._pending_ai_group_id
        self._pending_ai_group_id = None
        if not ok:
            self.status_label.setText(detail)
            QMessageBox.warning(self, self._tr("title"), detail)
            return
        if not name or not gid:
            self.status_label.setText(
                "AI 接口未返回匹配名称。" if self.lang == "zh" else "AI API returned no match."
            )
            return
        label = f"AI 命名 {gid} → {name}" if self.lang == "zh" else f"AI name {gid} → {name}"

        def _do() -> None:
            with FeatureCache(self.settings["db_path"]) as cache:
                cache.rename_group(gid, name)

        self._run_undoable_edit(label, _do, sync_group_ids=[gid])
        self.status_label.setText(
            f"已自动命名：{gid} → {name}（{detail}）"
            if self.lang == "zh"
            else f"Auto-named: {gid} → {name} ({detail})"
        )

    def _on_synth_melody(self) -> None:
        cluster = self._get_selected_cluster()
        if cluster is None:
            QMessageBox.information(self, self._tr("title"), self._tr("no_group"))
            return
        files = [f["path"] for f in cluster.get("files", [])]
        label = cluster.get("name") or cluster["id"]
        dlg = SynthMelodyDialog(
            db_path=self.settings["db_path"],
            group_id=cluster["id"],
            group_label=label,
            files=files,
            initial_file_path=self._selected_file_path(),
            lang=self.lang,
            on_before_play=self._stop_audio,
            parent=self,
        )
        dlg.exec()
        dlg.deleteLater()

    def _populate_file_table(self) -> None:
        self.file_table.setRowCount(0)
        self._current_file_paths = []
        if not self._report or not self._selected_bucket_id:
            self.group_header.setText("")
            return

        bid = self._selected_bucket_id
        if bid.startswith("unclustered_"):
            mod = bid.removeprefix("unclustered_")
            files = self._report.get("unclustered", {}).get(mod, [])
            self.group_header.setText(f"{bid} ({len(files)})")
        else:
            cluster = self._get_selected_cluster()
            if cluster is None:
                self.group_header.setText("")
                return
            files = cluster.get("files", [])
            title = cluster.get("name") or cluster["id"]
            preview = f" — {cluster['preview_lyrics']}" if cluster.get("preview_lyrics") else ""
            self.group_header.setText(f"{title} ({cluster['size']}){preview}")

        self._apply_file_table_headers()
        is_move = self._is_move_mode()
        root_str = self.dir_edit.text().strip()
        root_path = Path(root_str).expanduser().resolve() if root_str else None
        only_root = self.only_root_chk.isChecked()
        self._current_file_entries: list[dict[str, Any]] = []

        for f in files:
            p = Path(f["path"])
            exists = p.is_file()
            in_root = False
            rel_text = str(p.parent)
            if root_path is not None and exists:
                try:
                    rel_text = str(p.resolve().relative_to(root_path))
                    in_root = True
                except ValueError:
                    in_root = False
            if only_root and root_path is not None and not in_root:
                continue

            status_text = (
                self._tr("status_missing")
                if not exists
                else (self._tr("status_here") if in_root else self._tr("status_external"))
            )
            orig_p = str(f.get("original_path") or "").strip()
            auto_p = str(f.get("auto_classified_path") or "").strip()
            auto_grp_lbl = str(f.get("auto_group_label") or f.get("auto_group_id") or "").strip()
            orig_display = orig_p
            if root_path is not None and orig_p:
                try:
                    orig_display = str(Path(orig_p).resolve().relative_to(root_path))
                except ValueError:
                    orig_display = str(Path(orig_p).parent)

            if is_move:
                col3 = auto_grp_lbl or auto_p or "-"
                col4 = orig_display or "-"
            else:
                col3 = rel_text
                col4 = auto_grp_lbl or "-"

            row = self.file_table.rowCount()
            self.file_table.insertRow(row)
            tip_lines = [f"{self._tr('tip_current_path')}: {f['path']}"]
            if auto_grp_lbl:
                tip_lines.append(f"{self._tr('col_auto_group')}: {auto_grp_lbl}")
            if orig_p and orig_p != f["path"]:
                tip_lines.append(f"{self._tr('tip_original_path')}: {orig_p}")
            if auto_p and auto_p != f["path"]:
                tip_lines.append(f"{self._tr('tip_auto_path')}: {auto_p}")
            tooltip_text = "\n".join(tip_lines)
            for col, text in enumerate(
                (f["filename"], f"{f['active_duration_sec']:.1f}s", status_text, col3, col4)
            ):
                cell = QTableWidgetItem(text)
                cell.setToolTip(tooltip_text)
                self.file_table.setItem(row, col, cell)
            self._current_file_paths.append(f["path"])
            self._current_file_entries.append(f)

    def _set_busy(self, busy: bool) -> None:
        self.scan_btn.setEnabled(not busy)
        self.organize_btn.setEnabled(not busy)
        self.relocate_btn.setEnabled(not busy)
        self.undo_btn.setEnabled(not busy and self._history.can_undo())
        self.redo_btn.setEnabled(not busy and self._history.can_redo())
        self.reclassify_btn.setEnabled(not busy and self._get_selected_cluster() is not None)
        self.reset_groups_btn.setEnabled(not busy)
        self.inline_quick_ai_btn.setEnabled(not busy and self._get_selected_cluster() is not None)
        self.cancel_btn.setVisible(busy)
        self.progress_bar.setVisible(busy)
        if not busy:
            self._update_undo_button()
            self._sync_inline_editor()

    def _start_scan_worker(self, do_scan: bool, do_reset: bool) -> None:
        self._save_settings()
        input_dir = self.dir_edit.text().strip()
        if do_scan and not input_dir:
            QMessageBox.warning(self, self._tr("title"), self._tr("no_dir"))
            return
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return

        worker_settings = dict(self.settings)
        worker_settings["lang"] = self.lang
        self._set_busy(True)
        self.progress_bar.setValue(0)
        self._worker_thread = QThread(self)
        self._worker = ScanWorker(input_dir, worker_settings, do_scan=do_scan, do_reset=do_reset)
        self._worker.moveToThread(self._worker_thread)

        self._worker_thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_worker_progress)
        self._worker.status_text.connect(self.status_label.setText)
        self._worker.finished.connect(self._on_worker_finished)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker_thread.start()

    def _on_worker_progress(self, p: ScanProgress) -> None:
        pct = int(round((p.done / p.total) * 100)) if p.total > 0 else 0
        self.progress_bar.setValue(min(100, max(0, pct)))
        dev = f" · {p.device_used}" if p.device_used else ""
        self.status_label.setText(
            f"{p.done}/{p.total} (new={p.processed}, skip={p.skipped}, hash={p.reused_by_hash}){dev}"
        )

    def _on_worker_finished(self, ok: bool, message: str) -> None:
        self._set_busy(False)
        self.status_label.setText(message)
        self.refresh_data()
        if not ok:
            QMessageBox.critical(self, self._tr("title"), message)

    def _on_reclassify_group(self) -> None:
        cluster = self._get_selected_cluster()
        if cluster is None:
            QMessageBox.information(self, self._tr("title"), self._tr("no_group"))
            return
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return
        with FeatureCache(self.settings["db_path"]) as cache:
            self._pending_reclass_before = cache.snapshot_state()
        self._set_busy(True)
        self.cancel_btn.setVisible(False)
        self.progress_bar.setValue(0)
        self.status_label.setText(
            f"正在重新判定 {cluster['id']} 的归类..."
            if self.lang == "zh"
            else f"Re-classifying {cluster['id']}..."
        )
        self._worker_thread = QThread(self)
        self._worker = ReclassifyGroupWorker(
            db_path=self.settings["db_path"],
            report_path=self.settings["report_path"],
            group_id=cluster["id"],
            whisper_model=str(self.settings.get("whisper_model", "small")),
            lang=self.lang,
        )
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_file_op_progress)
        self._worker.finished.connect(self._on_reclassify_finished)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker_thread.start()

    def _on_reclassify_finished(
        self, ok: bool, message: str, old_gid: str, new_gid: str
    ) -> None:
        self._set_busy(False)
        if ok:
            disk_moves: list[tuple[str, str]] = []
            created_dirs: list[str] = []
            org_root = self._resolve_organized_root()
            if org_root:
                extra_roots = [self.dir_edit.text().strip()] if self.dir_edit.text().strip() else None
                disk_moves, created_dirs = sync_groups_on_disk(
                    self.settings["db_path"],
                    [new_gid],
                    org_root,
                    use_category_dirs=bool(self.settings.get("organized_by_category", True)),
                    extra_source_roots=extra_roots,
                )
            before_state = getattr(self, "_pending_reclass_before", None)
            if before_state is not None:
                with FeatureCache(self.settings["db_path"]) as cache:
                    after_g, after_a = cache.snapshot_state()
                self._history.push(
                    HistoryStep(
                        label=f"重判 {old_gid} → {new_gid}" if self.lang == "zh" else f"Re-classify {old_gid}",
                        before_groups=before_state[0],
                        after_groups=after_g,
                        before_assignments=before_state[1],
                        after_assignments=after_a,
                        disk_moves=disk_moves,
                        created_dirs=created_dirs,
                    )
                )
                self._pending_reclass_before = None
            self._selected_bucket_id = new_gid
        build_report_from_db(self.settings["db_path"], out_path=self.settings["report_path"])
        self.refresh_data()
        self.status_label.setText(message)
        if not ok:
            QMessageBox.critical(self, self._tr("title"), message)

    def _on_cancel_worker(self) -> None:
        if self._worker is not None and hasattr(self._worker, "cancel"):
            self._worker.cancel()

    def _on_merge_group(self) -> None:
        cluster = self._get_selected_cluster()
        if cluster is None or not self._report:
            QMessageBox.information(self, self._tr("title"), self._tr("no_group"))
            return
        others = [c for c in self._report.get("clusters", []) if c["id"] != cluster["id"]]
        if not others:
            return
        labels = [
            f"{c['name']} ({c['id']})" if c.get("name") else c["id"]
            for c in others
        ]
        choice, ok = QInputDialog.getItem(
            self, self._tr("btn_merge"), cluster["id"], labels, 0, False
        )
        if not ok:
            return
        target_id = others[labels.index(choice)]["id"]
        src_id = cluster["id"]
        label = f"合并 {src_id} → {target_id}" if self.lang == "zh" else f"Merge {src_id} → {target_id}"

        def _do() -> None:
            with FeatureCache(self.settings["db_path"]) as cache:
                cache.merge_groups(src_id, target_id)

        self._selected_bucket_id = target_id
        self._run_undoable_edit(label, _do, sync_group_ids=[target_id])

    def _on_recluster_single_group(self) -> None:
        cluster = self._get_selected_cluster()
        if cluster is None:
            QMessageBox.information(self, self._tr("title"), self._tr("no_group"))
            return
        gid = cluster["id"]
        label = f"仅重算此组 {gid}" if self.lang == "zh" else f"Re-cluster {gid}"

        def _do() -> None:
            recluster_single_group(
                db_path=self.settings["db_path"],
                group_id=gid,
                inst_cfg=InstrumentalConfig(),
                vocal_cfg=VocalConfig(),
                out_path=self.settings["report_path"],
            )

        with FeatureCache(self.settings["db_path"]) as cache:
            before_g, before_a = cache.snapshot_state()
        _do()
        with FeatureCache(self.settings["db_path"]) as cache:
            after_g, after_a = cache.snapshot_state()
            all_ids = [g.id for g in cache.list_groups()]
        before_ids = {str(g["id"]) for g in before_g}
        touched = [x for x in all_ids if x == gid or x not in before_ids]
        org_root = self._resolve_organized_root()
        disk_moves: list[tuple[str, str]] = []
        created_dirs: list[str] = []
        if org_root and touched:
            extra_roots = [self.dir_edit.text().strip()] if self.dir_edit.text().strip() else None
            disk_moves, created_dirs = sync_groups_on_disk(
                self.settings["db_path"],
                touched,
                org_root,
                use_category_dirs=bool(self.settings.get("organized_by_category", True)),
                extra_source_roots=extra_roots,
            )
            with FeatureCache(self.settings["db_path"]) as cache:
                after_g, after_a = cache.snapshot_state()
        self._history.push(
            HistoryStep(
                label=label,
                before_groups=before_g,
                after_groups=after_g,
                before_assignments=before_a,
                after_assignments=after_a,
                disk_moves=disk_moves,
                created_dirs=created_dirs,
            )
        )
        build_report_from_db(self.settings["db_path"], out_path=self.settings["report_path"])
        self.refresh_data()

    def _selected_file_path(self) -> str | None:
        row = self.file_table.currentRow()
        if row < 0 or row >= len(self._current_file_paths):
            return None
        return self._current_file_paths[row]

    def _selected_file_entry(self) -> dict[str, Any] | None:
        row = self.file_table.currentRow()
        entries = getattr(self, "_current_file_entries", [])
        if row < 0 or row >= len(entries):
            return None
        return entries[row]

    def _on_file_context_menu(self, pos) -> None:
        item = self.file_table.itemAt(pos)
        if item is None:
            return
        self.file_table.selectRow(item.row())
        entry = self._selected_file_entry()
        if entry is None:
            return
        menu = QMenu(self)
        act_move = menu.addAction(self._tr("btn_move_file"))
        act_misc = menu.addAction(self._tr("btn_unassign"))
        menu.addSeparator()
        act_restore_auto = menu.addAction(self._tr("ctx_restore_auto"))
        act_restore_auto.setEnabled(bool(str(entry.get("auto_group_id") or "").strip()))
        act_restore_orig = menu.addAction(self._tr("ctx_restore_orig"))
        orig_p = str(entry.get("original_path") or "").strip()
        act_restore_orig.setEnabled(bool(orig_p) and orig_p != entry.get("path"))
        chosen = menu.exec(self.file_table.viewport().mapToGlobal(pos))
        if chosen is act_move:
            self._on_move_file()
        elif chosen is act_misc:
            self._on_unassign_file()
        elif chosen is act_restore_auto:
            self._on_restore_file_auto_group()
        elif chosen is act_restore_orig:
            self._on_restore_file_original_path()

    def _on_restore_file_auto_group(self) -> None:
        entry = self._selected_file_entry()
        if entry is None:
            return
        file_path = str(entry["path"])
        auto_gid = str(entry.get("auto_group_id") or "").strip()
        if not auto_gid:
            return
        fname = Path(file_path).name
        label = f"{self._tr('ctx_restore_auto')}: {fname}"

        def _do() -> None:
            with FeatureCache(self.settings["db_path"]) as cache:
                rec = cache.get(file_path)
                mod = rec.modality if rec is not None else "instrumental"
                cache.restore_group_if_missing(auto_gid, modality=mod)
                cache.set_recording_group(file_path, auto_gid, source="auto")

        self._run_undoable_edit(label, _do, sync_group_ids=[auto_gid])

    def _on_restore_file_original_path(self) -> None:
        entry = self._selected_file_entry()
        if entry is None:
            return
        file_path = str(entry["path"])
        orig_path_str = str(entry.get("original_path") or "").strip()
        if not orig_path_str or orig_path_str == file_path:
            return
        db = self.settings["db_path"]
        fname = Path(file_path).name
        label = f"{self._tr('ctx_restore_orig')}: {fname}"

        with FeatureCache(db) as cache:
            before_g, before_a = cache.snapshot_state()
            orig_grp = cache.get_or_create_original_location_group()

        disk_moves: list[tuple[str, str]] = []
        created_dirs: list[str] = []
        cur_p = Path(file_path)
        dst_p = Path(orig_path_str)
        target_path_str = file_path
        if cur_p.is_file() and cur_p.resolve() != dst_p.resolve():
            if not dst_p.parent.exists():
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                created_dirs.append(str(dst_p.parent))
            final_dst = _unique_planned_path(dst_p.parent, dst_p.name, set())
            _fast_move(cur_p, final_dst)
            target_path_str = str(final_dst)
            disk_moves.append((str(cur_p.resolve()), target_path_str))

        with FeatureCache(db) as cache:
            if disk_moves:
                cache.bulk_update_recording_paths(disk_moves)
            cache.set_recording_group(target_path_str, orig_grp.id, source="manual")
            after_g, after_a = cache.snapshot_state()

        self._history.push(
            HistoryStep(
                label=label,
                before_groups=before_g,
                after_groups=after_g,
                before_assignments=before_a,
                after_assignments=after_a,
                disk_moves=disk_moves,
                created_dirs=created_dirs,
            )
        )
        build_report_from_db(db, out_path=self.settings["report_path"])
        self.refresh_data()

    def _on_relocate_clicked(self) -> None:
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return
        start = str(self.settings.get("organized_root") or self.settings.get("target_dir") or self.dir_edit.text().strip() or Path.home())
        dest = QFileDialog.getExistingDirectory(self, self._tr("relocate_title"), start)
        if not dest:
            return
        try:
            plan = plan_moves(
                self.settings["db_path"],
                self.dir_edit.text().strip(),
                target_dir=dest,
                include_unclustered=True,
                use_category_dirs=True,
                include_all_tracked=True,
            )
        except Exception as exc:
            QMessageBox.critical(self, self._tr("title"), str(exc))
            return
        if not plan:
            QMessageBox.information(self, self._tr("title"), self._tr("org_no_files"))
            return
        reply = QMessageBox.question(
            self,
            self._tr("relocate_title"),
            f"{self._tr('relocate_hint')}\n\n{self._tr('org_preview_move', count=len(plan))}\n→ {dest}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self.settings["target_dir"] = dest
        self.settings["organized_root"] = dest
        self.settings["organized_by_category"] = True
        self.settings["organize_action"] = "move"
        self._save_settings()
        self._apply_file_table_headers()

        with FeatureCache(self.settings["db_path"]) as cache:
            self._pending_organize_before = cache.snapshot_state()

        self._set_busy(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self._worker_thread = QThread(self)
        self._worker = MoveWorker(
            db_path=self.settings["db_path"],
            source_dir=self.dir_edit.text().strip(),
            target_dir=dest,
            include_unclustered=True,
            use_category_dirs=True,
            include_all_tracked=True,
        )
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_file_op_progress)
        self._worker.finished.connect(self._on_organize_finished)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker_thread.start()

    def _on_move_file(self) -> None:
        file_path = self._selected_file_path()
        if not file_path or not self._report:
            QMessageBox.information(self, self._tr("title"), self._tr("no_file"))
            return
        clusters = [
            c
            for c in self._report.get("clusters", [])
            if c["id"] != self._selected_bucket_id
        ]
        if not clusters:
            return
        labels = [
            f"{c['name']} ({c['id']})" if c.get("name") else c["id"]
            for c in clusters
        ]
        choice, ok = QInputDialog.getItem(
            self, self._tr("btn_move_file"), Path(file_path).name, labels, 0, False
        )
        if not ok:
            return
        target_id = clusters[labels.index(choice)]["id"]
        fname = Path(file_path).name
        label = f"移动文件 {fname}" if self.lang == "zh" else f"Move {fname}"

        def _do() -> None:
            with FeatureCache(self.settings["db_path"]) as cache:
                cache.set_recording_group(file_path, target_id, source="manual")

        self._run_undoable_edit(label, _do, sync_group_ids=[target_id])

    def _on_unassign_file(self) -> None:
        file_path = self._selected_file_path()
        if not file_path:
            QMessageBox.information(self, self._tr("title"), self._tr("no_file"))
            return
        fname = Path(file_path).name
        label = f"移到杂项 {fname}" if self.lang == "zh" else f"Move {fname} to Misc"
        misc_holder: list[str] = []

        def _do() -> None:
            with FeatureCache(self.settings["db_path"]) as cache:
                misc_grp = cache.get_or_create_misc_group()
                misc_holder.append(misc_grp.id)
                cache.set_recording_group(file_path, misc_grp.id, source="manual")

        with FeatureCache(self.settings["db_path"]) as cache:
            before_g, before_a = cache.snapshot_state()
        _do()
        disk_moves: list[tuple[str, str]] = []
        created_dirs: list[str] = []
        org_root = self._resolve_organized_root()
        if org_root and misc_holder:
            extra_roots = [self.dir_edit.text().strip()] if self.dir_edit.text().strip() else None
            disk_moves, created_dirs = sync_groups_on_disk(
                self.settings["db_path"],
                misc_holder,
                org_root,
                use_category_dirs=bool(self.settings.get("organized_by_category", True)),
                extra_source_roots=extra_roots,
            )
        with FeatureCache(self.settings["db_path"]) as cache:
            after_g, after_a = cache.snapshot_state()
        self._history.push(
            HistoryStep(
                label=label,
                before_groups=before_g,
                after_groups=after_g,
                before_assignments=before_a,
                after_assignments=after_a,
                disk_moves=disk_moves,
                created_dirs=created_dirs,
            )
        )
        build_report_from_db(self.settings["db_path"], out_path=self.settings["report_path"])
        self.refresh_data()

    def _on_organize_clicked(self) -> None:
        if self._worker_thread is not None and self._worker_thread.isRunning():
            return
        root_dir = self.dir_edit.text().strip()
        dlg = OrganizeDialog(
            db_path=self.settings["db_path"],
            source_dir=root_dir,
            default_target_dir=str(self.settings.get("target_dir") or root_dir),
            lang=self.lang,
            default_action=str(self.settings.get("organize_action", "symlink")),
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            dlg.deleteLater()
            return
        target_dir, include_unc, by_cat, action = dlg.values()
        dlg.deleteLater()
        self.settings["target_dir"] = target_dir
        self.settings["organize_action"] = action
        self._apply_file_table_headers()

        if action != "move":
            self._save_settings()
            self._set_busy(True)
            self.cancel_btn.setVisible(False)
            self.progress_bar.setRange(0, 0)
            self.status_label.setText(
                f"正在导出（{action}）..." if self.lang == "zh" else f"Exporting ({action})..."
            )
            self._worker_thread = QThread(self)
            self._worker = ExportWorker(
                db_path=self.settings["db_path"],
                target_dir=target_dir,
                action=action,
            )
            self._worker.moveToThread(self._worker_thread)
            self._worker_thread.started.connect(self._worker.run)
            self._worker.finished.connect(self._on_export_finished)
            self._worker.finished.connect(self._worker_thread.quit)
            self._worker_thread.start()
            return

        if not root_dir or not Path(root_dir).is_dir():
            QMessageBox.warning(self, self._tr("title"), self._tr("no_dir"))
            return
        self.settings["organized_root"] = target_dir
        self.settings["organized_by_category"] = by_cat
        self._save_settings()

        with FeatureCache(self.settings["db_path"]) as cache:
            self._pending_organize_before = cache.snapshot_state()

        self._set_busy(True)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self._worker_thread = QThread(self)
        self._worker = MoveWorker(
            db_path=self.settings["db_path"],
            source_dir=root_dir,
            target_dir=target_dir,
            include_unclustered=include_unc,
            use_category_dirs=by_cat,
        )
        self._worker.moveToThread(self._worker_thread)
        self._worker_thread.started.connect(self._worker.run)
        self._worker.progress.connect(self._on_file_op_progress)
        self._worker.finished.connect(self._on_organize_finished)
        self._worker.finished.connect(self._worker_thread.quit)
        self._worker_thread.start()

    def _on_export_finished(self, ok: bool, message: str) -> None:
        self.progress_bar.setRange(0, 100)
        self._set_busy(False)
        self.status_label.setText(message)
        if not ok:
            QMessageBox.critical(self, self._tr("title"), message)

    def _on_organize_finished(self, ok: bool, message: str, res: dict[str, Any]) -> None:
        self._set_busy(False)
        if ok and res and res.get("disk_moves"):
            before_state = self._pending_organize_before
            if before_state is not None:
                with FeatureCache(self.settings["db_path"]) as cache:
                    after_g, after_a = cache.snapshot_state()
                self._history.push(
                    HistoryStep(
                        label=(
                            f"整理文件 ({res.get('moved', 0)} 个)"
                            if self.lang == "zh"
                            else f"Organize ({res.get('moved', 0)} files)"
                        ),
                        before_groups=before_state[0],
                        after_groups=after_g,
                        before_assignments=before_state[1],
                        after_assignments=after_a,
                        disk_moves=list(res.get("disk_moves") or []),
                        created_dirs=list(res.get("created_dirs") or []),
                    )
                )
        self._pending_organize_before = None
        build_report_from_db(self.settings["db_path"], out_path=self.settings["report_path"])
        self.refresh_data()
        self.status_label.setText(message)
        if not ok:
            QMessageBox.critical(self, self._tr("title"), message)

    def _on_file_op_progress(self, done: int, total: int, filename: str) -> None:
        pct = int(round((done / total) * 100)) if total > 0 else 0
        self.progress_bar.setValue(min(100, max(0, pct)))
        self.status_label.setText(f"{done}/{total} · {filename}")

    def _on_file_op_finished(self, ok: bool, message: str) -> None:
        self._set_busy(False)
        build_report_from_db(self.settings["db_path"], out_path=self.settings["report_path"])
        self.refresh_data()
        self.status_label.setText(message)
        if not ok:
            QMessageBox.critical(self, self._tr("title"), message)

    def _on_reset_groups(self) -> None:
        reply = QMessageBox.question(
            self,
            self._tr("confirm_reset_title"),
            self._tr("confirm_reset_msg"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._start_scan_worker(do_scan=False, do_reset=True)

    def _play_selected(self) -> None:
        if self._player is None:
            QMessageBox.information(self, self._tr("title"), self._tr("audio_unavailable"))
            return
        file_path = self._selected_file_path()
        if not file_path or not Path(file_path).is_file():
            return
        self._player.stop()
        self._player.setSource(QUrl.fromLocalFile(file_path))
        self._player.play()

    def _toggle_play_pause(self) -> None:
        if self._player is None:
            QMessageBox.information(self, self._tr("title"), self._tr("audio_unavailable"))
            return
        from PySide6.QtMultimedia import QMediaPlayer

        if self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self._player.pause()
        elif self._player.source().isEmpty():
            self._play_selected()
        else:
            self._player.play()

    def _stop_audio(self) -> None:
        if self._player is not None:
            self._player.stop()

    def _on_seek(self, pos_ms: int) -> None:
        if self._player is not None:
            self._player.setPosition(int(pos_ms))

    def _on_audio_position(self, pos_ms: int) -> None:
        if not self.seek_slider.isSliderDown():
            self.seek_slider.setValue(int(pos_ms))
        dur_ms = self.seek_slider.maximum()
        self.time_label.setText(f"{_fmt_ms(pos_ms)} / {_fmt_ms(dur_ms)}")

    def _on_audio_duration(self, dur_ms: int) -> None:
        self.seek_slider.setRange(0, max(0, int(dur_ms)))
        self.time_label.setText(f"00:00 / {_fmt_ms(dur_ms)}")

    def _on_audio_state(self, state) -> None:
        from PySide6.QtMultimedia import QMediaPlayer

        playing = state == QMediaPlayer.PlaybackState.PlayingState
        self.play_btn.setText(self._tr("btn_pause") if playing else self._tr("btn_play"))

    def closeEvent(self, event) -> None:  # noqa: N802
        self._save_settings()
        if self._worker is not None and hasattr(self._worker, "cancel"):
            self._worker.cancel()
        if self._worker_thread is not None and self._worker_thread.isRunning():
            self._worker_thread.quit()
            self._worker_thread.wait(2000)
        self._stop_audio()
        super().closeEvent(event)


def launch_gui(
    db_path: str | Path = "recordings_cache.db",
    report_path: str | Path = "clusters.json",
) -> int:
    _configure_wayland_ime()
    app = QApplication.instance() or QApplication(sys.argv)
    if hasattr(app, "setDesktopFileName"):
        app.setDesktopFileName("recording-classifier")
    icon = _app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    window = MainWindow(db_path=db_path, report_path=report_path)
    window.show()
    return int(app.exec())
