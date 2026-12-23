# RecordingClassifier Architecture

General-purpose, local, privacy-first tool for unsupervised clustering and organization of vocal, instrumental, and speech practice recordings.

## Module Map (`src/recording_classifier/`)

| Module | Responsibility |
| :--- | :--- |
| `config.py` | Default configuration dataclasses (`AudioConfig`, `InstrumentalConfig`, `VocalConfig`, `ClusterConfig`). |
| `audio.py` | Recursive audio discovery, chunked SHA-256 hashing, PyAV decoding (no system `ffmpeg` needed), peak normalization, and silence/pause compression. |
| `instrumental.py` | Smoothed `chroma_cens` extraction, event compression, 300-dim transposition-invariant coarse descriptor retrieval, and Numba-accelerated Smith-Waterman local alignment. |
| `vocal.py` | Lazy-loading `faster-whisper` wrapper (auto GPU/CPU fallback, local-first cache loading), multilingual normalization (CJK toneless pinyin, Kana folding, Latin diacritic/ligature folding, Hangul splitting), multilingual hallucination filtering, and TF-IDF n-gram + bigram overlap matching. |
| `speech.py` | Local acoustic + lyric-repetition classifier distinguishing singing from spoken presentations/speeches. |
| `cache.py` | SQLite persistent store with automatic backwards-compatible schema migration, pickle-free zlib+numpy serialization, content-hash reuse, 4 built-in categories (`vocal`, `instrumental`, `speech`, `misc`), custom categories, neutral `grp_*` IDs, `original_path` / `auto_classified_path` / `auto_group_id` tracking, `history_state` persistence, and move transaction logs. |
| `history.py` | Persistent multi-step Undo/Redo timeline (`UndoManager`) keeping SQLite assignments and real disk moves in sync, supporting Adobe-style direct snapshot jumping (`jump_to`) across restarts. |
| `cluster.py` | Louvain community detection + average-linkage post-merge, report editing helpers, and safe non-destructive export cleanup. |
| `pipeline.py` | Shared `run_scan`, `run_incremental_group` (using manual user rescues/merges as permanent feature anchors), `recluster_single_group`, `reclassify_group`, `retranscribe_group_as_vocal`, cross-modal melody merge, and `build_report_from_db`. |
| `organize.py` | Fast atomic (`os.replace` / cross-device fallback) file moves, library relocation (`include_all_tracked=True`), and per-group disk sync (`sync_groups_on_disk`) preserving original filenames and skipping restored-to-origin entries. |
| `lookup.py` | Opt-in desensitized title lookup: multi-line consensus text extraction, mutually exclusive Web AI providers (private/incognito default) or OpenAI-compatible AI API presets with automatic `/models` listing. |
| `melody_synth.py` | Local desensitized single-voice melody synthesizer using `f0` contour and leveled RMS envelope with automatic pitch smoothing, chromatic quantization, and dynamic loudness leveling. |
| `gui/app.py` | Native PySide6 / Qt6 desktop window (`./start-gui.sh`) with bundled app icon, Wayland `text-input-v3` IME support, collapsible persistent History timeline panel, mode-aware resizable file table with full-path hover tooltips, right-click restore actions, library relocation, and built-in `QMediaPlayer` preview. |
| `gui/i18n.py` / `gui/i18n/*.json` | 10-language localization catalogs (`en`, `zh`, `es`, `pt`, `ja`, `id`, `de`, `ru`, `fr`, `ko`) with automatic system-locale detection and English fallback. |
| `web/server.py` / `index.html` | Optional zero-dependency local browser UI (`./start-ui.sh`) bound to `127.0.0.1`. |
| `cli.py` | CLI entry point (`scan`, `cluster`, `export`, `run`, `status`, `organize`, `undo`, `lookup`, `synth-melody`, `suggest-merges`, `gui`, `ui`). |

## Key Engineering Invariants

1. **No system `ffmpeg` required** — PyAV decodes `.m4a`, `.mp3`, `.wav`, `.flac`, `.ogg`, `.aac`, `.opus`, `.wma`.
2. **Always cache melody features** — Enables cross-modal matching and melody-only re-clustering without re-scanning.
3. **Learn from user edits** — Manual moves and group merges set `assignment_source='manual'`; incremental matching always retains manual entries as learning anchors.
4. **Full path traceability** — `original_path`, `auto_classified_path`, and `auto_group_id` remain preserved even across subsequent disk moves.
5. **Persistent timeline history** — Every undoable action persists its DB snapshot and exact disk move pairs in SQLite `history_state`.
6. **Folders only** — Organize moves rename folders only and keep original audio filenames intact.
7. **Privacy-first** — Zero silent uploads; no personal paths, hardware identifiers, or single-use metadata in tracked files.
