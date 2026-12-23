<div align="center">
  <img src="docs/assets/app_icon.png" alt="RecordingClassifier icon" width="96" />
  <h1>RecordingClassifier</h1>
  <p>A local, privacy-first tool that automatically clusters vocal, instrumental, and speech practice recordings into organized folders.</p>
  <p><a href="#english">English</a> | <a href="#中文">中文</a></p>
</div>

---

## English

### What Is This Project?

**RecordingClassifier** scans a folder of messy audio practice recordings, separates **vocal**, **instrumental**, **speech**, and **miscellaneous** takes locally, and groups multiple takes of the same piece together—without reference studio tracks, cloud uploads, or a preset number of songs.

### Why I Built This

Open a folder packed with hundreds of timestamped recordings, and you have no idea which take belongs to which piece?
Slow early rehearsals, awkward pauses, mid-phrase restarts, or a slight key shift—and standard audio fingerprinting falls apart?
How nice would it be to have a tool that organizes everything strictly locally, lets you click any history snapshot to rewind like Photoshop, and never leaks your raw voice when looking up an unknown title!

### Core Features

- **Multi-Category Automatic Routing**: Routes recordings into **Vocal**, **Instrumental**, **Speech**, and **Miscellaneous** (plus user-defined custom categories with optional dedicated target folders).
- **Tempo- & Restart-Resilient Instrumental Matching**: Uses smoothed `chroma_cens` event compression, vectorized coarse retrieval (optional 12-semitone transposition invariance), and **Numba-accelerated Smith-Waterman local alignment** to handle uneven tempo, pauses, partial takes, and restarts.
- **Multilingual Vocal & Speech Clustering**: Local `faster-whisper` transcription (auto GPU/CPU fallback) with CJK toneless pinyin conversion, Kana folding, Latin diacritic folding (`es`/`pt`/`fr`/`de`), Hangul splitting, and multilingual hallucination filtering.
- **Cross-Modal Melody Merge**: Silently checks cached melody features after scanning to merge takes split across vocal and instrumental groups due to heavy accompaniment.
- **Privacy-First Title Lookup & Melody Synthesis**:
  - Extracts multi-line consensus text across takes (filtering out one-off spoken remarks).
  - Supports mutually exclusive **Web AI** (private/incognito window by default) or **AI API** (OpenAI-compatible providers with automatic model-list fetching).
  - Synthesizes desensitized single-voice melody previews locally from `f0` contour and leveled RMS envelope (zero voiceprint or raw audio leaves your device).
- **Adobe-Style Persistent History Snapshots & Disk Sync**: Multi-step Undo/Redo (`Ctrl+Z` / `Ctrl+Y`) plus a collapsible **History** timeline panel persisted in SQLite across restarts; clicking any snapshot jumps directly to that state while keeping group assignments, original/auto-classified paths, and real disk moves in sync (configurable max steps in Settings).
- **10-Language Desktop GUI**: Native PySide6 / Qt6 window supporting `en`, `zh`, `es`, `pt`, `ja`, `id`, `de`, `ru`, `fr`, and `ko` with automatic system-locale detection and English fallback.
- **No System `ffmpeg` Required**: Decodes `.m4a`, `.mp3`, `.wav`, `.flac`, `.ogg`, `.aac`, `.opus`, and `.wma` directly via **PyAV**.

### Interface Preview

| Main Window & History Timeline | Settings (Mutually Exclusive Web AI / API) |
| :---: | :---: |
| ![Main window with collapsible history timeline](docs/assets/gui_main.png) | ![Settings dialog](docs/assets/gui_settings.png) |

*(Screenshots rendered with synthetic placeholder recordings.)*

### Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate

# Desktop GUI + vocal transcription + tests
pip install -e ".[vocal,gui,dev]"

# Optional NVIDIA GPU acceleration (no system CUDA toolkit required)
pip install -e ".[vocal,cuda,gui,dev]"

# Lightweight instrumental-only install
# pip install -e ".[dev]"

# Launch the native desktop app
./start-gui.sh
# or: recording-classifier gui
```

To install the application icon and launcher entry into a Linux desktop environment (so taskbars display the icon reliably):

```bash
./scripts/install-desktop-entry.sh
```

CLI workflow (optional):

```bash
# End-to-end scan, cluster, and symlink export
recording-classifier run /path/to/recordings --export-dir ./output

# Step-by-step cache workflow
recording-classifier scan /path/to/recordings --db recordings_cache.db
recording-classifier cluster --db recordings_cache.db --out clusters.json
recording-classifier export clusters.json ./output --action symlink

# Inspect cache status
recording-classifier status --db recordings_cache.db
```

### Internal Architecture

```mermaid
flowchart TD
    A["Local Audio Files<br/>(.m4a / .mp3 / .wav / .flac / ...)"] --> B["PyAV Decode + Loudness Norm<br/>+ Silence / Pause Compression"]
    B --> C{"Modality Probe<br/>(auto / vocal / instrumental)"}
    C -->|Vocal / Speech| D["faster-whisper Local ASR<br/>(GPU auto-fallback to CPU)"]
    D --> E["Multilingual Normalization<br/>(Pinyin / Kana / Latin diacritics / Hangul)"]
    E --> F["Speech vs. Singing Classifier<br/>(Acoustic + lyric repetition cues)"]
    F --> G["TF-IDF n-gram + Bigram Overlap"]
    C -->|Instrumental| H["CENS Chroma Extraction<br/>+ Note-Event Compression"]
    H --> I["Coarse Descriptor Retrieval (Top-K)<br/>+ 12-Semitone Shift Option"]
    I --> J["Smith-Waterman Local Alignment<br/>(Numba-accelerated)"]
    G --> K["Louvain Community Detection<br/>(Singletons → Miscellaneous)"]
    J --> K
    K --> L["Cross-Modal Melody Merge<br/>(Cached features only)"]
    L --> M["SQLite Persistent Cache<br/>(Neutral grp_* IDs)"]
    M --> N["Desktop GUI / History Snapshots<br/>+ Move / Symlink / Copy / JSON Export"]
```

### Concepts, Modes & Reference

| Concept / Setting | Description |
| :--- | :--- |
| **Built-in Categories** | `Vocal`, `Instrumental`, `Speech`, and `Miscellaneous`. You can rename them or create custom categories with independent destination folders. |
| **Output Modes (`Organize / Export`)** | `symlink` (default, non-destructive links to target folder), `move` (folder-only move preserving original filenames, with persistent undo & original/auto-classified path tracking), `copy` (duplicate to target), or `manifest` (JSON only). |
| **Identify Mode (Either / Or)** | Choose **Web AI** (free, opens private/incognito window by default) or **AI API** (OpenAI-compatible endpoint with auto-fetched model dropdown) to automate the exact same desensitized lookup step. |
| **Desensitized Melody Synth** | Locally reconstructs a clean single-voice waveform from `f0` and leveled RMS with automatic pitch smoothing, chromatic quantization, and dynamic loudness leveling. |
| **History Snapshots** | Persistent SQLite timeline storing DB assignments and exact disk move pairs so snapshots survive restarts and power loss. Max steps configurable in Settings (`5–500`, default `50`). |
| **Privacy Boundary** | All audio decoding, ASR transcription, feature caching, clustering, and melody synthesis happen locally. No raw audio leaves your device unless you explicitly configure an external audio-capable API payload. |
| **CLI Tuning Flags** | `--inst-threshold` (`0.30`), `--vocal-threshold` (`0.32`), `--top-k` (`60`), `--resolution` (`1.0`), `--device` (`auto`), `--whisper-model` (`small`), `--no-transposition-invariant`. |

### What This Tool Does Not Do (Limitations & Scope)

- **Meetings, conversations, and one-off narrations**: The clustering engine is built to group *repeated takes of the same piece or script* using lyric and melody similarity. Meetings, interviews, and spontaneous voice notes rarely repeat the same text, so organizing them requires speaker diarization or voiceprint clustering—which is intentionally out of scope here (and typically belongs in a dedicated note/meeting organizer).
- **Automatic instrument-type recognition**: Instrumental matching operates on pitch-class and melodic contour rather than timbre classification. You can still organize recordings by specific instrument using custom categories, but automatic instrument tagging is not included.
- **Exact cover or performer identification from text alone**: Privacy-first lookup sends only desensitized consensus text rather than raw audio, so any suggested artist or performer name is for reference only.
- **Dense polyphonic mixes or noisy crowd recordings**: The pipeline is designed for local practice recordings. Heavily mixed studio audio or loud background noise can reduce ASR or pitch-tracking accuracy and may require manual review.

### License

Licensed under the **Apache License 2.0**.

---

## 中文

### 这是一个什么项目？

**RecordingClassifier** 是一个运行在本地、注重隐私的音频练习归档工具。它无需参考原曲、无需上传云端、也无需提前指定曲目数量，就能自动把杂乱的人声演唱、器乐练习、演讲录音和零散片段分类并聚合成有序文件夹。

### 我为什么要写这个项目？

打开一个塞满数百条时间戳录音的文件夹，却完全想不起来哪一条练的是哪一首？
遇到初学慢练、卡壳停顿、中途重来或移调，传统的听歌识曲/声纹指纹就几乎完全失效？
如果有一个完全在本地整理录音、能像 Photoshop 那样点击历史节点回退到任意状态、并且在查原名时绝不泄露自己原始人声的工具就好了！

### 核心特点

- **四大内置大类与自定义分类**：自动归入 **Vocal（人声）**、**Instrumental（器乐）**、**Speech（演讲）** 与 **Miscellaneous（杂项）**；支持重命名或新建自定义大类并绑定独立输出目录。
- **抗变速与抗重来的器乐匹配**：提取平滑后的 `chroma_cens` 色度特征并压缩为类音符事件，通过**向量化粗筛（可选 12 半音移调不变）** + **Numba 加速的 Smith-Waterman 局部序列对齐**，稳定处理快慢不均、停顿、片段与重来。
- **多语言人声与演讲聚类**：内置本地 `faster-whisper` 转写（GPU/CPU 自动回退），针对多语言歌词做了中文无声调拼音、假名折叠、拉丁语系重音折叠（`es`/`pt`/`fr`/`de`）、韩文音节拆分与多语言幻觉词过滤。
- **跨模态旋律自动合并**：扫描后静默复用已缓存的旋律特征，自动合并因强伴奏等原因被拆分到人声/器乐两侧的同一作品。
- **脱敏查原名与本地旋律合成**：
  - 从多条录音中提取多行共识文本，过滤单次口头杂音。
  - 提供互斥的 **网页端 AI**（默认隐私/无痕窗口）与 **AI 接口**（兼容 OpenAI 格式预设与自动拉取模型列表）两种模式。
  - 本地从 `f0` 音高曲线与均衡响度包络合成脱敏单声部旋律（默认启用音高平滑、音阶量化与动态响度均衡）。
- **类 Adobe 持久化历史快照面板与磁盘同步**：支持多步撤销/重做（`Ctrl+Z` / `Ctrl+Y`）以及可折叠的 **操作历史** 时间轴（SQLite 持久化保存，重启或断电后仍可用）；点击任意节点即可同步回退/前进数据库状态与真实磁盘文件移动，同时保留原始位置与自动归类位置，最大记录步数可在设置中自定义。
- **10 国语言原生桌面界面**：基于 PySide6 / Qt6，内置 `en / zh / es / pt / ja / id / de / ru / fr / ko` 共 10 种界面语言，首次启动自动跟随系统语言并回退英文。
- **无需系统安装 `ffmpeg`**：直接通过 **PyAV** 解码 `.m4a`、`.mp3`、`.wav`、`.flac`、`.ogg`、`.aac`、`.opus`、`.wma` 等格式。

### 界面预览

| 主界面与可折叠操作历史面板 | 设置界面（网页端 AI / API 二选一） |
| :---: | :---: |
| ![主界面与操作历史时间轴](docs/assets/gui_main.png) | ![设置界面](docs/assets/gui_settings.png) |

（以上截图均使用虚构占位数据生成。）

### 快速上手

```bash
python3 -m venv .venv
source .venv/bin/activate

# 安装桌面 GUI、人声转写与测试依赖
pip install -e ".[vocal,gui,dev]"

# 可选：NVIDIA GPU 加速（无需系统安装 CUDA toolkit）
pip install -e ".[vocal,cuda,gui,dev]"

# 仅器乐轻量安装
# pip install -e ".[dev]"

# 启动原生桌面窗口
./start-gui.sh
# 或：recording-classifier gui
```

在 Linux 桌面环境中安装任务栏图标与启动器条目：

```bash
./scripts/install-desktop-entry.sh
```

命令行模式（可选）：

```bash
# 一键完成扫描、聚类并导出软链接
recording-classifier run /path/to/recordings --export-dir ./output

# 分步缓存工作流
recording-classifier scan /path/to/recordings --db recordings_cache.db
recording-classifier cluster --db recordings_cache.db --out clusters.json
recording-classifier export clusters.json ./output --action symlink

# 查看缓存状态
recording-classifier status --db recordings_cache.db
```

### 内部运作架构

```mermaid
flowchart TD
    A["本地录音文件<br/>(.m4a / .mp3 / .wav / .flac / ...)"] --> B["PyAV 解码 + 响度归一化<br/>+ 静音与长停顿压缩"]
    B --> C{"模态探测<br/>(auto / vocal / instrumental)"}
    C -->|人声 / 演讲| D["faster-whisper 本地转写<br/>(GPU 自动回退 CPU)"]
    D --> E["多语言文本规范化<br/>(拼音 / 假名 / 拉丁重音折叠 / 韩文)"]
    E --> F["歌唱 / 演讲声学与文本判定"]
    F --> G["TF-IDF n-gram + 2-gram 重叠"]
    C -->|器乐| H["CENS 色度特征提取<br/>+ 类音符事件压缩"]
    H --> I["粗筛检索 (Top-K)<br/>+ 可选 12 半音移调不变"]
    I --> J["Smith-Waterman 局部对齐<br/>(Numba 加速)"]
    G --> K["Louvain 图社区聚类<br/>(孤立项归入 Miscellaneous)"]
    J --> K
    K --> L["跨模态旋律合并<br/>(仅复用缓存特征)"]
    L --> M["SQLite 持久化缓存<br/>(中性 grp_* 编号)"]
    M --> N["桌面 GUI / 操作历史快照<br/>+ 移动 / 软链接 / 复制 / JSON 导出"]
```

### 各项概念与参数说明

| 概念 / 参数 | 说明 |
| :--- | :--- |
| **内置大类** | `Vocal`、`Instrumental`、`Speech`、`Miscellaneous`；均可重命名或新建自定义大类并指定独立目标目录。 |
| **整理 / 导出模式** | `symlink`（默认，导出软链接到目标目录，不改动原文件）、`move`（仅重命名分组文件夹并保留原音频文件名，支持持久化撤销与原路径记录）、`copy`（复制到目标目录）、`manifest`（仅导出 JSON 清单）。 |
| **识别方式（二选一）** | 在 **网页端 AI**（免费，默认隐私/无痕窗口）与 **AI 接口**（OpenAI 兼容服务预设，自动获取模型下拉列表）之间二选一；API 仅自动化复制粘贴步骤。 |
| **脱敏旋律合成** | 本地仅依据 `f0` 音高与均衡响度重新合成单声部音轨，默认开启音高平滑、音阶量化与动态响度均衡。 |
| **操作历史快照** | SQLite 持久化时间轴，记录每一步数据库快照与真实磁盘移动路径；重启或断电后仍可回退/前进并保持目录整洁。最大步数可在设置中调整（`5–500`，默认 `50`）。 |
| **隐私边界** | 解码、转写、特征缓存、聚类与旋律合成全部在本地完成；除非你主动开启支持音频的外部 API，否则原始音频绝不会离开本机。 |
| **常用 CLI 调参** | `--inst-threshold`（`0.30`）、`--vocal-threshold`（`0.32`）、`--top-k`（`60`）、`--resolution`（`1.0`）、`--device`（`auto`）、`--whisper-model`（`small`）、`--no-transposition-invariant`。 |

### 这个工具不适合做什么（边界与说明）

- **不支持会议、对话与一次性叙述记录的自动归类**：核心聚类逻辑依赖歌词与旋律相似度来聚合**同一作品或讲稿的多次重复练习**。会议、访谈、随口备忘录等几乎不会重复相同文本，这类场景需要的是说话人分离/声纹聚类，不在本项目定位范围内（更适合交给专门的会议或笔记工具）。
- **不自动识别具体乐器种类**：器乐匹配关注的是音级分布与旋律轮廓，而非音色分类。如果你希望按具体乐器分文件夹，可以自行新建自定义大类管理，但不会自动打乐器标签。
- **仅凭脱敏文本无法精确区分翻唱/演奏版本**：为了保护隐私，查原名默认只发送脱敏后的共识文本而不上传原音频，因此返回的歌手/演奏者信息仅供参考。
- **不针对复杂多声部混音或强噪音现场录音优化**：工具面向本地个人练习录音场景；高密度商业混音或严重环境噪音会降低转写与音高提取准确率，必要时需手动微调。

### 许可证

本项目基于 **Apache License 2.0** 开源。
