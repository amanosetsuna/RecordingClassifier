"""Smoke test for the native PySide6 desktop GUI (runs headless with QT_QPA_PLATFORM=offscreen)."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from recording_classifier.cache import FeatureCache, RecordingRecord

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytest.importorskip("PySide6")


def test_gui_main_window_loads_groups_and_handles_refresh(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from recording_classifier.gui.app import MainWindow

    db_path = tmp_path / "gui.db"
    report_path = tmp_path / "clusters.json"
    state_file = tmp_path / "gui_state.json"

    with FeatureCache(db_path) as cache:
        grp = cache.create_group("vocal", name="Sample Piece")
        for i in range(2):
            cache.upsert(
                RecordingRecord(
                    path=str(tmp_path / f"sample_{i}.m4a"),
                    file_hash=f"hash_{i}",
                    size_bytes=100,
                    mtime=1.0,
                    original_duration=10.0,
                    active_duration=9.0,
                    modality="vocal",
                    modality_score=60.0,
                    transcript="la la la",
                    normalized_lyrics="la la la",
                    chroma_events=np.zeros((0, 12), dtype=np.float32),
                    coarse_vec=np.zeros(300, dtype=np.float32),
                    updated_at=1.0,
                    group_id=grp.id,
                    assignment_source="auto",
                )
            )

    app = QApplication.instance() or QApplication([])
    win = MainWindow(db_path=db_path, report_path=report_path, state_file=state_file)
    try:
        assert win.group_list.count() == 1
        assert "Sample Piece" in win.group_list.item(0).text()
        assert win.file_table.rowCount() == 2
        assert not win.undo_btn.isEnabled()
        assert not win.redo_btn.isEnabled()
        assert not hasattr(win, "offline_chk")
        assert not hasattr(win, "retranscribe_btn")
        assert not hasattr(win, "batch_ai_btn")
        assert not hasattr(win, "more_btn")
        assert win.reclassify_btn.isHidden() is True
        assert win.reset_groups_btn.isHidden() is True

        # Language toggle works cleanly
        win._toggle_lang()
        assert win.lang == "en"
        assert "Sample Piece" in win.group_list.item(0).text()
    finally:
        win.close()
        app.processEvents()


def test_configure_wayland_ime_unsets_missing_plugin(monkeypatch) -> None:
    from recording_classifier.gui.app import _configure_wayland_ime

    # Under Wayland with a missing plugin (e.g. fcitx), QT_IM_MODULE should be cleared.
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-0")
    monkeypatch.setenv("QT_IM_MODULE", "fcitx")
    _configure_wayland_ime()
    assert "QT_IM_MODULE" not in os.environ

    # Without Wayland, QT_IM_MODULE should be preserved untouched.
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setenv("QT_IM_MODULE", "fcitx")
    _configure_wayland_ime()
    assert os.environ.get("QT_IM_MODULE") == "fcitx"


def test_organize_dialog_instantiates_cleanly(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from recording_classifier.gui.app import OrganizeDialog

    src = tmp_path / "src"
    src.mkdir()
    db_path = tmp_path / "dlg.db"
    with FeatureCache(db_path) as cache:
        grp = cache.create_group("vocal", name="Demo")
        f = src / "d1.m4a"
        f.write_bytes(b"a")
        cache.upsert(
            RecordingRecord(
                path=str(f),
                file_hash="dh1",
                size_bytes=1,
                mtime=1.0,
                original_duration=5.0,
                active_duration=5.0,
                modality="vocal",
                modality_score=50.0,
                transcript="ok",
                normalized_lyrics="ok",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=grp.id,
            )
        )

    _ = QApplication.instance() or QApplication([])
    dlg = OrganizeDialog(str(db_path), str(src), str(tmp_path / "dst"), lang="zh")
    tgt, include_unc, by_cat, action = dlg.values()
    assert tgt == str(tmp_path / "dst")
    assert include_unc is True
    assert by_cat is True
    assert action == "symlink"
    assert not hasattr(dlg, "by_cat_chk")
    assert not hasattr(dlg, "include_unc_chk")
    assert dlg.action_combo.findData("manifest") == -1
    assert "symlink" in dlg.preview_label.text()

    move_idx = dlg.action_combo.findData("move")
    assert move_idx >= 0
    dlg.action_combo.setCurrentIndex(move_idx)
    assert "1" in dlg.preview_label.text()
    dlg.close()


def test_gui_inline_rename_category_switch_and_lookup_preview(
    tmp_path: Path, monkeypatch
) -> None:
    from PySide6.QtWidgets import QApplication

    import recording_classifier.gui.app as gui_app
    from recording_classifier.gui.app import CategoryManagerDialog, LookupDialog, MainWindow

    db_path = tmp_path / "gui_stage2.db"
    report_path = tmp_path / "clusters.json"
    state_file = tmp_path / "gui_state.json"

    with FeatureCache(db_path) as cache:
        custom_cat = cache.create_category(name="Essays", strategy="vocal")
        grp = cache.create_group("vocal", name="Initial")
        for i in range(2):
            cache.upsert(
                RecordingRecord(
                    path=str(tmp_path / f"v_{i}.m4a"),
                    file_hash=f"vh_{i}",
                    size_bytes=10,
                    mtime=1.0,
                    original_duration=10.0,
                    active_duration=9.0,
                    modality="vocal",
                    modality_score=60.0,
                    transcript="晨光照亮安静的山谷，微风吹动树叶。",
                    normalized_lyrics="chen guang",
                    chroma_events=np.zeros((0, 12), dtype=np.float32),
                    coarse_vec=np.zeros(300, dtype=np.float32),
                    updated_at=1.0,
                    group_id=grp.id,
                )
            )

    app = QApplication.instance() or QApplication([])
    win = MainWindow(db_path=db_path, report_path=report_path, state_file=state_file)
    try:
        win.inline_name_edit.setText("Renamed Inline")
        win._save_inline_rename()
        assert "Renamed Inline" in win.group_list.item(0).text()
        assert win.undo_btn.isEnabled()
        win._on_undo()
        assert "Initial" in win.group_list.item(0).text()
        assert win.redo_btn.isEnabled()
        win._on_redo()
        assert "Renamed Inline" in win.group_list.item(0).text()

        idx = win.inline_cat_combo.findData(custom_cat.id)
        assert idx >= 0
        win.inline_cat_combo.setCurrentIndex(idx)
        assert "[Essays]" in win.group_list.item(0).text()

        cat_dlg = CategoryManagerDialog(str(db_path), lang="zh", parent=win)
        assert cat_dlg.table.rowCount() == 5
        cat_dlg.close()

        # Local desensitized preview opens with ZERO network traffic
        lookup_dlg = LookupDialog(str(db_path), grp.id, lang="zh", parent=win)
        assert "晨光照亮安静的山谷" in lookup_dlg.query_edit.toPlainText()
        lookup_dlg.close()

        # One-click quick Web AI button on MainWindow works and defaults to private window (no temp chat)
        assert win.inline_quick_ai_btn.isEnabled()
        launched_urls: list[str] = []
        monkeypatch.setattr(
            gui_app,
            "_open_url_in_private_window",
            lambda url: (launched_urls.append(url), (True, "firefox"))[1],
        )
        win._on_quick_web_ai()
        assert len(launched_urls) == 1
        assert launched_urls[0].startswith("https://chatgpt.com/?q=")
        assert "temporary-chat=true" not in launched_urls[0]
        clip = QApplication.clipboard()
        assert clip is not None
        assert "晨光照亮安静的山谷" in clip.text()
    finally:
        win.close()
        app.processEvents()


def test_lookup_dialog_lyrics_and_synth_melody_dialog(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from recording_classifier.gui.app import LookupDialog, SynthMelodyDialog

    db_path = tmp_path / "lk.db"
    m4a_dummy = tmp_path / "i.m4a"
    m4a_dummy.write_bytes(b"placeholder")
    with FeatureCache(db_path) as cache:
        gv = cache.create_group("vocal", name="Song")
        gi = cache.create_group("instrumental", name="Piece")
        cache.upsert(
            RecordingRecord(
                path=str(tmp_path / "v.m4a"),
                file_hash="lv1",
                size_bytes=10,
                mtime=1.0,
                original_duration=10.0,
                active_duration=9.0,
                modality="vocal",
                modality_score=60.0,
                transcript="quiet evening breeze across the garden",
                normalized_lyrics="quiet evening breeze across the garden",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=gv.id,
            )
        )
        cache.upsert(
            RecordingRecord(
                path=str(m4a_dummy),
                file_hash="li1",
                size_bytes=11,
                mtime=1.0,
                original_duration=10.0,
                active_duration=9.0,
                modality="instrumental",
                modality_score=0.0,
                transcript="",
                normalized_lyrics="",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=gi.id,
            )
        )

    _ = QApplication.instance() or QApplication([])
    dv = LookupDialog(str(db_path), gv.id, lang="zh")
    assert not dv.query_edit.isHidden()
    assert not dv.ask_ai_btn.isHidden()
    assert not dv.copy_prompt_btn.isHidden()
    assert not dv.custom_title_edit.isHidden()
    assert not dv.paste_title_btn.isHidden()
    for removed in (
        "web_ai_combo",
        "web_ai_btn",
        "private_win_chk",
        "temp_chat_chk",
        "ai_cfg_btn",
        "search_btn",
        "include_artist_chk",
    ):
        assert not hasattr(dv, removed)
    dv._copy_prompt_only()
    clip = QApplication.clipboard()
    assert clip is not None
    assert "quiet evening breeze across the garden" in clip.text()
    # Direct manual/pasted title can be applied without any API candidates
    dv.custom_title_edit.setText("Manual Song Title - Demo Artist")
    dv._apply_selected()
    assert dv.selected_title == "Manual Song Title - Demo Artist"
    dv.close()

    ds = SynthMelodyDialog(
        db_path=str(db_path),
        group_id=gi.id,
        group_label="Piece",
        files=[str(m4a_dummy)],
        lang="zh",
    )
    assert ds.full_track_chk.isChecked()
    assert not hasattr(ds, "snap_chk")
    assert not hasattr(ds, "dyn_chk")
    assert ds.file_combo.count() == 1
    assert not ds.start_spin.isEnabled()
    ds.close()


def test_synth_melody_dialog_stops_main_preview_before_play(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from recording_classifier.gui.app import SynthMelodyDialog

    stopped: list[bool] = []
    synth_stopped: list[str] = []

    class _FakePlayer:
        def playbackState(self):
            return 0

        def play(self):
            assert stopped == [True]

        def stop(self):
            synth_stopped.append("stop")

        def setSource(self, url):
            synth_stopped.append(f"src:{url.toString()}")

    _ = QApplication.instance() or QApplication([])
    ds = SynthMelodyDialog(
        db_path=str(tmp_path / "dummy.db"),
        group_id="instrumental_001",
        group_label="Piece",
        files=[],
        lang="zh",
        on_before_play=lambda: stopped.append(True),
    )
    ds._player = _FakePlayer()
    ds._toggle_play()
    assert stopped == [True]
    # Clicking Close calls accept() -> done(), which must stop & clear source
    ds.accept()
    assert "stop" in synth_stopped
    assert "src:" in synth_stopped


def test_gui_quick_ai_api_mode_renames_undoably(tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtWidgets import QApplication

    import recording_classifier.gui.app as gui_app
    from recording_classifier.gui.app import MainWindow
    from recording_classifier.lookup import LookupCandidate

    db_path = tmp_path / "ai_quick.db"
    report_path = tmp_path / "clusters.json"
    state_file = tmp_path / "gui_state.json"
    with FeatureCache(db_path) as cache:
        grp = cache.create_group("vocal", name="Unnamed Demo")
        cache.upsert(
            RecordingRecord(
                path=str(tmp_path / "q1.m4a"),
                file_hash="qh1",
                size_bytes=10,
                mtime=1.0,
                original_duration=10.0,
                active_duration=9.0,
                modality="vocal",
                modality_score=50.0,
                transcript="quiet evening breeze across the garden",
                normalized_lyrics="quiet evening breeze across the garden",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=grp.id,
            )
        )

    monkeypatch.setattr(
        gui_app,
        "identify_group_via_ai_api",
        lambda *a, **kw: (
            [LookupCandidate(title="Evening Breeze", artist="Demo Artist", source="AI", confidence="high")],
            "desensitized_lyrics",
        ),
    )

    app = QApplication.instance() or QApplication([])
    win = MainWindow(db_path=db_path, report_path=report_path, state_file=state_file)
    try:
        win.settings.update(
            {
                "lookup_mode": "api",
                "ai_api_base": "https://example.invalid/v1",
                "ai_api_model": "demo-model",
                "include_artist": True,
            }
        )
        win._pending_ai_group_id = grp.id
        win._on_single_ai_finished(True, "Evening Breeze - Demo Artist", "desensitized_lyrics")
        assert "Evening Breeze - Demo Artist" in win.group_list.item(0).text()
        assert win.undo_btn.isEnabled()
        win._on_undo()
        assert "Unnamed Demo" in win.group_list.item(0).text()
    finally:
        win.close()
        app.processEvents()


def test_open_url_in_private_window(monkeypatch) -> None:
    import shutil
    import subprocess
    from types import SimpleNamespace

    from recording_classifier.gui.app import _open_url_in_private_window

    launched: list[list[str]] = []

    def _fake_popen(cmd, **kwargs):
        launched.append(list(cmd))
        return object()

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)

    # Firefox family uses --private-window
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout="firefox.desktop\n"),
    )
    monkeypatch.setattr(
        shutil, "which", lambda name: f"/usr/bin/{name}" if name == "firefox" else None
    )
    ok, browser = _open_url_in_private_window("https://chatgpt.com/?temporary-chat=true&q=hi")
    assert ok is True
    assert browser == "firefox"
    assert launched[-1] == [
        "/usr/bin/firefox",
        "--private-window",
        "https://chatgpt.com/?temporary-chat=true&q=hi",
    ]

    # Chromium/Brave family uses --incognito
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: SimpleNamespace(stdout="brave-browser.desktop\n"),
    )
    monkeypatch.setattr(
        shutil, "which", lambda name: f"/usr/bin/{name}" if name == "brave-browser" else None
    )
    ok, browser = _open_url_in_private_window("https://gemini.google.com/app")
    assert ok is True
    assert browser == "brave-browser"
    assert launched[-1] == [
        "/usr/bin/brave-browser",
        "--incognito",
        "https://gemini.google.com/app",
    ]

    # No supported browser installed
    monkeypatch.setattr(shutil, "which", lambda name: None)
    ok, browser = _open_url_in_private_window("https://duck.ai/")
    assert ok is False
    assert browser == ""


def test_advanced_settings_dialog_either_or_and_provider_autofill(tmp_path: Path) -> None:
    import json

    from PySide6.QtWidgets import QApplication

    from recording_classifier.gui.app import AdvancedSettingsDialog, MainWindow

    _ = QApplication.instance() or QApplication([])
    settings = {
        "db_path": "recordings_cache.db",
        "whisper_model": "small",
        "lookup_mode": "web",
        "web_ai_provider": "gemini",
        "web_ai_custom_url": "https://example.invalid/?q={q}",
        "web_ai_open_mode": "private",
        "ai_api_provider": "openai",
        "ai_api_base": "",
        "ai_api_model": "demo-model",
        "ai_api_key": "",
        "ai_input_mode": "lyrics_only",
        "ai_auto_name_after_scan": True,
        "include_artist": True,
        "auto_cross_modal_merge": True,
        "debug_mode": False,
    }
    dlg = AdvancedSettingsDialog(settings, lang="zh")
    assert dlg.web_ai_box.isHidden() is False
    assert dlg.ai_api_box.isHidden() is True
    vals = dlg.values()
    assert vals["lookup_mode"] == "web"
    assert vals["web_ai_provider"] == "gemini"
    assert vals["web_ai_open_mode"] == "private"
    assert vals["ai_api_base"] == "https://api.openai.com/v1"
    assert vals["include_artist"] is True
    assert vals["debug_mode"] is False

    # Switch to API mode and pick DeepSeek -> base URL auto-fills
    dlg.lookup_mode_combo.setCurrentIndex(dlg.lookup_mode_combo.findData("api"))
    assert dlg.web_ai_box.isHidden() is True
    assert dlg.ai_api_box.isHidden() is False
    dlg.ai_api_provider_combo.setCurrentIndex(dlg.ai_api_provider_combo.findData("deepseek"))
    dlg.ai_input_mode_combo.setCurrentIndex(dlg.ai_input_mode_combo.findData("lyrics_or_synth"))
    dlg.include_artist_chk.setChecked(False)
    dlg.debug_chk.setChecked(True)
    updated = dlg.values()
    assert updated["lookup_mode"] == "api"
    assert updated["ai_api_provider"] == "deepseek"
    assert updated["ai_api_base"] == "https://api.deepseek.com/v1"
    assert updated["ai_input_mode"] == "lyrics_or_synth"
    assert updated["include_artist"] is False
    assert updated["debug_mode"] is True
    dlg.close()

    # Legacy boolean migration in MainWindow._load_settings
    legacy_state = tmp_path / "legacy_state.json"
    legacy_state.write_text(
        json.dumps({"web_ai_private_window": False, "web_ai_temp_chat": True}),
        encoding="utf-8",
    )
    win = MainWindow(
        db_path=tmp_path / "m.db",
        report_path=tmp_path / "r.json",
        state_file=legacy_state,
    )
    try:
        assert win.settings["web_ai_open_mode"] == "temp_chat"
    finally:
        win.close()


def test_gui_enables_lookup_on_instrumental_group_with_cached_lyrics(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from recording_classifier.gui.app import MainWindow

    db_path = tmp_path / "inst_lookup.db"
    report_path = tmp_path / "clusters.json"
    state_file = tmp_path / "gui_state.json"

    with FeatureCache(db_path) as cache:
        gi = cache.create_group("instrumental", name="Misclassified Song")
        cache.upsert(
            RecordingRecord(
                path=str(tmp_path / "m1.m4a"),
                file_hash="ml1",
                size_bytes=10,
                mtime=1.0,
                original_duration=10.0,
                active_duration=9.0,
                modality="vocal",
                modality_score=31.0,
                transcript="山谷里的微风轻轻吹过，带来远方的旋律。",
                normalized_lyrics="shan gu li",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=gi.id,
            )
        )

    app = QApplication.instance() or QApplication([])
    win = MainWindow(db_path=db_path, report_path=report_path, state_file=state_file)
    try:
        assert win.reclassify_btn.isHidden() is True
        assert win.inline_lookup_btn.isEnabled() is True
        assert win.inline_quick_ai_btn.isEnabled() is True
        assert not hasattr(win, "act_classify_speech")
    finally:
        win.close()
        app.processEvents()


def test_i18n_catalogs_complete_and_gui_history_panel(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from recording_classifier.gui.app import AdvancedSettingsDialog, MainWindow, _app_icon
    from recording_classifier.gui.i18n import SUPPORTED_LANGUAGES, load_catalog

    en = load_catalog("en")
    assert len(SUPPORTED_LANGUAGES) == 10
    assert en
    for code, _label in SUPPORTED_LANGUAGES:
        cat = load_catalog(code)
        missing = set(en.keys()) - set(cat.keys())
        assert not missing, f"i18n/{code}.json missing keys: {sorted(missing)}"
        blob = " ".join(cat.values()).lower()
        for banned in ("vibrato", "揉弦", "ビブラート", "вибрато", "비브라토"):
            assert banned not in blob, f"i18n/{code}.json contains banned term: {banned}"

    app = QApplication.instance() or QApplication([])
    icon = _app_icon()
    assert not icon.isNull()

    db_path = tmp_path / "hist_gui.db"
    report_path = tmp_path / "clusters.json"
    state_file = tmp_path / "gui_state.json"
    with FeatureCache(db_path) as cache:
        grp = cache.create_group("vocal", name="Origin")
        cache.upsert(
            RecordingRecord(
                path=str(tmp_path / "h1.m4a"),
                file_hash="hh_gui_1",
                size_bytes=10,
                mtime=1.0,
                original_duration=10.0,
                active_duration=9.0,
                modality="vocal",
                modality_score=50.0,
                transcript="hello",
                normalized_lyrics="hello",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=grp.id,
            )
        )

    win = MainWindow(db_path=db_path, report_path=report_path, state_file=state_file)
    try:
        assert win.history_panel.isHidden() is True
        win.history_btn.setChecked(True)
        assert win.history_panel.isHidden() is False
        assert win.history_list.count() == 1  # Initial State

        win.inline_name_edit.setText("Step One")
        win._save_inline_rename()
        win.inline_name_edit.setText("Step Two")
        win._save_inline_rename()
        assert win.history_list.count() == 3

        # Jump back to Initial State via Adobe-style history click
        win._on_history_jump(0)
        assert "Origin" in win.group_list.item(0).text()
        # Jump forward to Step Two
        win._on_history_jump(2)
        assert "Step Two" in win.group_list.item(0).text()

        # File table columns must all be user-resizable (Interactive) with full-path tooltip
        from PySide6.QtWidgets import QHeaderView

        assert win.file_table.columnCount() == 5
        header = win.file_table.horizontalHeader()
        for col in range(5):
            assert header.sectionResizeMode(col) == QHeaderView.ResizeMode.Interactive
        assert str(tmp_path / "h1.m4a") in win.file_table.item(0, 0).toolTip()

        # Verify mode-aware headers in Settings without triggering disk actions
        win.lang_combo.setCurrentIndex(win.lang_combo.findData("en"))
        assert win.file_table.horizontalHeaderItem(3).text() == "Current Path"
        assert win.file_table.horizontalHeaderItem(4).text() == "Auto-Classified"
        win.settings["organize_action"] = "move"
        win._apply_file_table_headers()
        assert win.file_table.horizontalHeaderItem(3).text() == "Auto-Classified"
        assert win.file_table.horizontalHeaderItem(4).text() == "Original Location"

        # Verify relocate button exists on toolbar
        assert hasattr(win, "relocate_btn")
        assert not win.relocate_btn.isHidden()

        # history_max_steps roundtrip in AdvancedSettingsDialog
        sd = AdvancedSettingsDialog(win.settings, lang="en")
        sd.history_max_spin.setValue(120)
        sd.organize_mode_combo.setCurrentIndex(sd.organize_mode_combo.findData("copy"))
        vals = sd.values()
        assert vals["history_max_steps"] == 120
        assert vals["organize_action"] == "copy"
        sd.close()
    finally:
        win.close()
        app.processEvents()
