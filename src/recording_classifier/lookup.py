"""Privacy-first desensitized online title lookup (lyrics and abstract melody contour)."""

from __future__ import annotations

import base64
import io
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

import numpy as np

from recording_classifier.cache import FeatureCache

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_TIMESTAMP_RE = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
_BRACKET_RE = re.compile(r"\[[^\]]*\]|\([^)]*\)|（[^）]*）")
_SPLIT_RE = re.compile(r"[\r\n。！？!?，,;；、/|\\]+|\s{2,}")
_WS_RE = re.compile(r"\s+")
_PARSONS_CLEAN_RE = re.compile(r"[^udr]")

_BROWSER_UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
_APP_UA = "RecordingClassifier/0.1 (local practice organizer)"


@dataclass(slots=True)
class LookupCandidate:
    title: str
    artist: str
    source: str
    url: str = ""
    extra: str = ""
    confidence: str = ""


@dataclass(slots=True)
class DesensitizedQuery:
    kind: str  # "lyrics" or "melody"
    query_text: str
    detail: str
    preview_url: str = ""


def _clean_text_line(text: str) -> str:
    cleaned = _URL_RE.sub(" ", text or "")
    cleaned = _TIMESTAMP_RE.sub(" ", cleaned)
    cleaned = _BRACKET_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\d+", " ", cleaned)
    cleaned = _WS_RE.sub(" ", cleaned).strip()
    return cleaned


def _first_clean_line(text: str, max_chars: int = 45) -> str:
    """Return the first clean non-empty lyric line (for strict single-line APIs)."""
    for raw_line in (text or "").splitlines():
        line = _WS_RE.sub(" ", raw_line).strip()
        if line:
            return line[:max_chars].strip()
    return _WS_RE.sub(" ", (text or "").strip())[:max_chars].strip()


def _is_overlapping_phrase(a: str, b: str) -> bool:
    """Check if two phrases are duplicates or heavily overlapping substrings."""
    na = _WS_RE.sub("", a.lower())
    nb = _WS_RE.sub("", b.lower())
    if not na or not nb:
        return True
    if na in nb or nb in na:
        return True
    shorter, longer = (na, nb) if len(na) <= len(nb) else (nb, na)
    if len(shorter) >= 8:
        # Reject if most bigrams of the shorter phrase already appear in the longer one.
        b_short = {shorter[i : i + 2] for i in range(len(shorter) - 1)}
        b_long = {longer[i : i + 2] for i in range(len(longer) - 1)}
        if b_short and len(b_short & b_long) / len(b_short) >= 0.70:
            return True
    return False


def extract_desensitized_lyric_query(
    transcripts: list[str],
    max_lines: int = 6,
    max_total_chars: int = 260,
    max_chars: int = 56,
) -> DesensitizedQuery:
    """Extract multiple consensus lyric phrases shared across takes.

    Preferring phrases appearing in >= 2 distinct recordings automatically drops
    one-off spoken remarks or accidental personal context from individual takes.
    """
    cleaned_docs = [_clean_text_line(t) for t in transcripts if (t or "").strip()]
    cleaned_docs = [d for d in cleaned_docs if len(d) >= 4]
    if not cleaned_docs:
        return DesensitizedQuery(
            kind="lyrics",
            query_text="",
            detail="No usable lyric text available in cached transcripts.",
        )

    doc_freq: Counter[str] = Counter()
    for doc in cleaned_docs:
        seen_in_doc: set[str] = set()
        parts = [p.strip() for p in _SPLIT_RE.split(doc) if p.strip()]
        for part in parts:
            if 6 <= len(part) <= max_chars:
                seen_in_doc.add(part)
            elif len(part) > max_chars:
                # Emit sliding phrase chunks so long unpunctuated lines still match.
                step = 6
                for start in range(0, len(part) - 16, step):
                    chunk = part[start : start + 28].strip()
                    if 10 <= len(chunk) <= max_chars:
                        seen_in_doc.add(chunk)
        for cand in seen_in_doc:
            doc_freq[cand] += 1

    if not doc_freq:
        sample = cleaned_docs[0][:max_chars].strip()
        return DesensitizedQuery(
            kind="lyrics",
            query_text=sample,
            detail=f"Extracted from 1 of {len(cleaned_docs)} transcript(s).",
        )

    multi_doc = len(cleaned_docs) >= 2

    def _score(item: tuple[str, int]) -> tuple[int, float, int]:
        phrase, freq = item
        is_shared = 1 if (multi_doc and freq >= 2) else 0
        length = len(phrase)
        # Prefer ideal phrase length (14..32 chars).
        len_bonus = -abs(length - 22)
        return (is_shared, float(freq) + 0.02 * len_bonus, length)

    ranked = sorted(doc_freq.items(), key=_score, reverse=True)
    # When multiple takes exist, strictly prefer consensus (freq >= 2) if any exist.
    shared_candidates = [(p, f) for p, f in ranked if f >= 2] if multi_doc else []
    pool = shared_candidates if shared_candidates else ranked

    selected: list[tuple[str, int]] = []
    total_chars = 0
    for phrase, freq in pool:
        phrase_clean = phrase[:max_chars].strip()
        if not phrase_clean:
            continue
        if any(_is_overlapping_phrase(phrase_clean, prev) for prev, _ in selected):
            continue
        projected = total_chars + len(phrase_clean) + (1 if selected else 0)
        if selected and projected > max_total_chars:
            continue
        selected.append((phrase_clean, freq))
        total_chars = projected
        if len(selected) >= max_lines:
            break

    if not selected:
        first_p, first_f = pool[0]
        selected = [(first_p[:max_chars].strip(), first_f)]

    joined = "\n".join(p for p, _ in selected)
    top_freq = max(f for _, f in selected)
    if multi_doc and shared_candidates:
        detail = (
            f"{len(selected)} consensus line(s) shared across up to "
            f"{top_freq}/{len(cleaned_docs)} takes (one-off remarks excluded)."
        )
    else:
        detail = (
            f"{len(selected)} snippet line(s) extracted from cached transcript(s) "
            f"({len(cleaned_docs)} take(s))."
        )
    return DesensitizedQuery(kind="lyrics", query_text=joined, detail=detail)


def extract_desensitized_melody_query(
    events_list: list[np.ndarray],
    max_steps: int = 18,
    min_energy: float = 0.35,
) -> DesensitizedQuery:
    """Convert cached chroma events into an abstract Parsons Code contour string.

    Only directional pitch movement letters ('u'=up, 'd'=down, 'r'=repeat) are
    emitted; no raw audio, timbre, or voiceprint leaves the device.
    """
    valid = [ev for ev in events_list if ev is not None and getattr(ev, "ndim", 0) == 2 and ev.shape[0] >= 3]
    if not valid:
        return DesensitizedQuery(
            kind="melody",
            query_text="",
            detail="No usable melody feature sequence found.",
            preview_url="",
        )

    # Pick median-length recording as representative take.
    valid.sort(key=lambda arr: arr.shape[0])
    rep = valid[len(valid) // 2]

    pitches: list[int] = []
    for frame in rep:
        if float(np.max(frame)) < min_energy:
            continue
        pitches.append(int(np.argmax(frame)) % 12)

    steps: list[str] = []
    for i in range(1, len(pitches)):
        delta = (pitches[i] - pitches[i - 1]) % 12
        if delta == 0:
            if not steps or steps[-1] != "r":
                steps.append("r")
        elif 1 <= delta <= 5:
            steps.append("u")
        elif 7 <= delta <= 11:
            steps.append("d")
        # delta == 6 (tritone) skipped due to octave-wrap direction ambiguity.

    if len(steps) > max_steps + 4:
        steps = steps[1 : 1 + max_steps]
    else:
        steps = steps[:max_steps]

    code = "".join(steps)
    url = f"https://www.musipedia.org/{code}" if code else ""
    detail = f"Abstract contour of {len(code)} relative pitch steps (no audio or timbre)."
    return DesensitizedQuery(
        kind="melody",
        query_text=code,
        detail=detail,
        preview_url=url,
    )


def prepare_group_lookup(db_path: str | Path, group_id: str) -> DesensitizedQuery:
    """Build a local desensitized lookup query for a group (zero network traffic)."""
    with FeatureCache(db_path) as cache:
        group = cache.get_group(group_id)
        if group is None:
            raise KeyError(f"Group not found: {group_id}")
        members = cache.load_by_group(group_id)

    transcripts = [m.transcript for m in members if (m.transcript or "").strip()]
    if transcripts:
        return extract_desensitized_lyric_query(transcripts)

    events_list = [m.chroma_events for m in members if m.chroma_events.shape[0] > 0]
    return extract_desensitized_melody_query(events_list)


def _fetch_json(url: str, user_agent: str, timeout: float) -> object:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", errors="replace")
    return json.loads(raw)


def _fetch_text(url: str, user_agent: str, timeout: float) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def search_lyrics_online(
    query: str,
    timeout: float = 10.0,
) -> list[LookupCandidate]:
    """Query public lyric metadata endpoints (Genius multi-search + LRCLIB)."""
    cleaned = _first_clean_line(query, max_chars=45)
    if not cleaned:
        return []

    encoded = urllib.parse.quote(cleaned)
    candidates: list[LookupCandidate] = []
    seen: set[tuple[str, str]] = set()
    errors: list[str] = []

    def _add(cand: LookupCandidate) -> None:
        key = (cand.title.strip().lower(), cand.artist.strip().lower())
        if not key[0] or key in seen:
            return
        seen.add(key)
        candidates.append(cand)

    # Provider 1: Genius public multi-search (strong lyric-snippet matching)
    try:
        data = _fetch_json(
            f"https://genius.com/api/search/multi?q={encoded}",
            user_agent=_BROWSER_UA,
            timeout=timeout,
        )
        if isinstance(data, dict):
            sections = data.get("response", {}).get("sections", [])
            # Prefer lyric matches over general song title matches.
            ordered = sorted(
                sections,
                key=lambda s: 0 if s.get("type") == "lyric" else (1 if s.get("type") == "song" else 2),
            )
            for sec in ordered:
                if sec.get("type") not in {"lyric", "song"}:
                    continue
                for hit in sec.get("hits", []):
                    res = hit.get("result") or {}
                    title = str(res.get("title") or "").strip()
                    artist = str(res.get("artist_names") or res.get("primary_artist", {}).get("name") or "").strip()
                    path = str(res.get("path") or "").strip()
                    url = f"https://genius.com{path}" if path.startswith("/") else ""
                    if title:
                        _add(LookupCandidate(title=title, artist=artist, source="Genius", url=url))
    except Exception as exc:
        errors.append(f"Genius: {exc}")

    # Provider 2: LRCLIB public API
    try:
        data = _fetch_json(
            f"https://lrclib.net/api/search?q={encoded}",
            user_agent=_APP_UA,
            timeout=timeout,
        )
        if isinstance(data, list):
            for item in data:
                if not isinstance(item, dict):
                    continue
                title = str(item.get("trackName") or item.get("name") or "").strip()
                artist = str(item.get("artistName") or "").strip()
                album = str(item.get("albumName") or "").strip()
                if title:
                    _add(LookupCandidate(title=title, artist=artist, source="LRCLIB", extra=album))
    except Exception as exc:
        errors.append(f"LRCLIB: {exc}")

    if not candidates and len(errors) == 2:
        raise RuntimeError("Online lyric lookup failed: " + " | ".join(errors))

    return candidates[:12]


class _MusipediaHTMLParser(HTMLParser):
    """Best-effort parser extracting melody match entries from Musipedia HTML."""

    def __init__(self) -> None:
        super().__init__()
        self._in_title_link = False
        self._current_href = ""
        self._buf: list[str] = []
        self.items: list[LookupCandidate] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag != "a":
            return
        attr_map = dict(attrs)
        href = str(attr_map.get("href") or "")
        cls = str(attr_map.get("class") or "")
        # Match result links inside Musipedia tune entries.
        if (
            "searchres" in cls
            or "tune" in cls
            or href.startswith("http") and "musipedia.org/js_piano" in href
            or href.startswith("/?id=")
            or href.startswith("https://www.musipedia.org/result")
            or ("/wiki/" in href)
        ):
            self._in_title_link = True
            self._current_href = href
            self._buf = []

    def handle_data(self, data: str) -> None:
        if self._in_title_link:
            self._buf.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title_link:
            text = _WS_RE.sub(" ", "".join(self._buf)).strip()
            self._in_title_link = False
            if 3 <= len(text) <= 120:
                href = self._current_href
                if href.startswith("/"):
                    href = f"https://www.musipedia.org{href}"
                self.items.append(
                    LookupCandidate(title=text, artist="", source="Musipedia", url=href)
                )


def _parse_musipedia_html(html_text: str) -> list[LookupCandidate]:
    parser = _MusipediaHTMLParser()
    parser.feed(html_text or "")
    seen: set[str] = set()
    out: list[LookupCandidate] = []
    for item in parser.items:
        key = item.title.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out[:12]


def build_lyric_browser_search_url(query: str) -> str:
    """Build a browser search URL for a desensitized lyric query."""
    cleaned = _first_clean_line(query, max_chars=60)
    if not cleaned:
        return ""
    return f"https://www.google.com/search?q={urllib.parse.quote(cleaned + ' lyrics')}"


def build_ai_identification_prompt(lyrics_text: str, lang: str = "zh") -> str:
    """Build a desensitized prompt asking an AI to identify a song or speech from ASR text."""
    lines = [
        _WS_RE.sub(" ", ln).strip()
        for ln in (lyrics_text or "").splitlines()
        if ln.strip()
    ]
    cleaned = "\n".join(lines)
    if lang == "zh":
        return (
            "以下是从本地录音中通过语音识别（ASR）提取的文本片段，可能来自歌曲歌词、演讲、朗诵、独白或台词，可能存在少量同音字、错别字或漏字。\n"
            "请根据这些内容推测最可能的原作，最多列出 5 个候选结果，每行严格按「序号. 作品名 - 作者/歌手/演讲者」格式输出；不确定时请说明。\n\n"
            f"{cleaned}"
        )
    return (
        "The following text lines were extracted by local speech recognition (ASR) and may come from song lyrics, a speech, recitation, monologue, or script excerpt. They may contain minor typos or homophone errors.\n"
        "Please identify the most likely original work(s). Return up to 5 candidates, one per line strictly in the format '1. Title - Artist/Speaker/Author'.\n\n"
        f"{cleaned}"
    )


WEB_AI_PROVIDERS: tuple[dict[str, str], ...] = (
    {
        "id": "chatgpt",
        "label_zh": "ChatGPT（免登录/自动填词）",
        "label_en": "ChatGPT (No-login, prefilled)",
    },
    {
        "id": "gemini",
        "label_zh": "Gemini（支持无痕免登录，粘贴发送）",
        "label_en": "Gemini (Guest / Incognito supported)",
    },
    {
        "id": "duckai",
        "label_zh": "Duck.ai（隐私免登录，多模型可选）",
        "label_en": "Duck.ai (Privacy, no login required)",
    },
    {
        "id": "perplexity",
        "label_zh": "Perplexity（免登录联网搜索，自动填词）",
        "label_en": "Perplexity (No-login web AI, prefilled)",
    },
    {
        "id": "google",
        "label_zh": "Google 搜索（免登录）",
        "label_en": "Google Search (No login)",
    },
    {
        "id": "custom",
        "label_zh": "自定义网页端 AI（在设置中填写链接）",
        "label_en": "Custom Web AI URL (set in Settings)",
    },
)

AI_API_PROVIDERS: tuple[dict[str, str], ...] = (
    {
        "id": "openai",
        "label_zh": "OpenAI",
        "label_en": "OpenAI",
        "base_url": "https://api.openai.com/v1",
    },
    {
        "id": "gemini",
        "label_zh": "Google Gemini（OpenAI 兼容端点）",
        "label_en": "Google Gemini (OpenAI-compatible)",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
    },
    {
        "id": "deepseek",
        "label_zh": "DeepSeek",
        "label_en": "DeepSeek",
        "base_url": "https://api.deepseek.com/v1",
    },
    {
        "id": "openrouter",
        "label_zh": "OpenRouter",
        "label_en": "OpenRouter",
        "base_url": "https://openrouter.ai/api/v1",
    },
    {
        "id": "ollama",
        "label_zh": "Ollama（本地服务）",
        "label_en": "Ollama (Local)",
        "base_url": "http://127.0.0.1:11434/v1",
    },
    {
        "id": "custom",
        "label_zh": "自定义兼容接口",
        "label_en": "Custom OpenAI-compatible",
        "base_url": "",
    },
)


def fetch_ai_models(
    api_base: str,
    api_key: str = "",
    timeout: float = 10.0,
) -> list[str]:
    """Fetch available model IDs from an OpenAI-compatible GET /models endpoint."""
    base = (api_base or "").strip().rstrip("/")
    if not base:
        raise ValueError("AI API base URL is required.")
    if base.endswith("/chat/completions"):
        base = base[: -len("/chat/completions")].rstrip("/")
    url = base if base.endswith("/models") else f"{base}/models"

    headers = {
        "User-Agent": _APP_UA,
        "Accept": "application/json",
    }
    token = (api_key or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:200] if hasattr(exc, "read") else ""
        raise RuntimeError(f"Model list error (HTTP {exc.code}): {body or exc.reason}") from exc
    except Exception as exc:
        raise RuntimeError(f"Failed to fetch models: {exc}") from exc

    try:
        data = json.loads(raw)
    except Exception as exc:
        raise RuntimeError(f"Invalid JSON from models endpoint: {exc}") from exc

    items: list[object] = []
    if isinstance(data, dict):
        if isinstance(data.get("data"), list):
            items = data["data"]
        elif isinstance(data.get("models"), list):
            items = data["models"]
    elif isinstance(data, list):
        items = data

    models: set[str] = set()
    for entry in items:
        model_id = ""
        if isinstance(entry, dict):
            model_id = str(entry.get("id") or entry.get("name") or "").strip()
        elif isinstance(entry, str):
            model_id = entry.strip()
        if model_id.startswith("models/"):
            model_id = model_id[len("models/") :]
        if model_id:
            models.add(model_id)
    return sorted(models)


def build_web_ai_url(
    provider: str,
    prompt: str,
    raw_lyrics: str = "",
    temporary_chat: bool = False,
    custom_url: str = "",
) -> str:
    """Build a target URL for Web AI or search engine identification."""
    key = (provider or "chatgpt").strip().lower()
    if key == "chatgpt":
        q = urllib.parse.quote(prompt)
        if temporary_chat:
            return f"https://chatgpt.com/?temporary-chat=true&q={q}"
        return f"https://chatgpt.com/?q={q}"
    if key == "gemini":
        return "https://gemini.google.com/app"
    if key == "duckai":
        return "https://duck.ai/"
    if key == "perplexity":
        return f"https://www.perplexity.ai/search?q={urllib.parse.quote(prompt)}"
    if key == "google":
        return build_lyric_browser_search_url(raw_lyrics or prompt)
    if key == "custom":
        base = (custom_url or "").strip()
        if not base:
            return ""
        if "{q}" in base:
            return base.replace("{q}", urllib.parse.quote(prompt))
        return base
    q = urllib.parse.quote(prompt)
    if temporary_chat:
        return f"https://chatgpt.com/?temporary-chat=true&q={q}"
    return f"https://chatgpt.com/?q={q}"


_AI_LINE_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)、])\s*(.+)$")
_AI_BOOKTITLE_RE = re.compile(r"《([^》]+)》")
_AI_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)


def _normalize_confidence(value: object) -> str:
    raw = str(value or "").strip().lower()
    if raw in {"high", "高", "certain", "sure"}:
        return "high"
    if raw in {"medium", "med", "中", "moderate", "likely"}:
        return "medium"
    if raw in {"low", "低", "uncertain", "weak", "guess"}:
        return "low"
    return ""


def _parse_ai_json_candidates(text: str) -> list[LookupCandidate]:
    """Try parsing structured JSON song candidates from an AI response."""
    raw = (text or "").strip()
    if not raw:
        return []

    snippets = [m.group(1).strip() for m in _AI_FENCE_RE.finditer(raw)]
    snippets.append(raw)

    # Also try locating first [...] or {...} block if extra prose surrounds JSON.
    for open_ch, close_ch in (("[", "]"), ("{", "}")):
        i = raw.find(open_ch)
        j = raw.rfind(close_ch)
        if 0 <= i < j:
            snippets.append(raw[i : j + 1])

    for snippet in snippets:
        try:
            data = json.loads(snippet)
        except Exception:
            continue
        items = None
        if isinstance(data, list):
            items = data
        elif isinstance(data, dict):
            if isinstance(data.get("candidates"), list):
                items = data["candidates"]
            elif "title" in data:
                items = [data]
        if not items:
            continue
        out: list[LookupCandidate] = []
        seen: set[tuple[str, str]] = set()
        for obj in items:
            if not isinstance(obj, dict):
                continue
            title = str(obj.get("title") or obj.get("name") or "").strip(" 《》\"'「」")
            artist = str(obj.get("artist") or obj.get("composer") or "").strip(" 《》\"'「」")
            conf = _normalize_confidence(obj.get("confidence"))
            if not title or len(title) > 100:
                continue
            key = (title.lower(), artist.lower())
            if key in seen:
                continue
            seen.add(key)
            out.append(
                LookupCandidate(title=title, artist=artist, source="AI", confidence=conf)
            )
            if len(out) >= 8:
                break
        if out:
            return out
    return []


def _parse_ai_candidates(text: str) -> list[LookupCandidate]:
    """Parse JSON or numbered/bulleted 'Title - Artist' lines from an AI response."""
    json_cands = _parse_ai_json_candidates(text)
    if json_cands:
        return json_cands

    candidates: list[LookupCandidate] = []
    seen: set[tuple[str, str]] = set()
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = _AI_LINE_RE.match(line)
        body = m.group(1).strip() if m else line
        # Strip bold markdown markers
        body = body.replace("**", "").strip()
        title = ""
        artist = ""
        for sep in (" - ", " — ", " – ", " / ", " by "):
            if sep in body:
                left, right = body.split(sep, 1)
                title = left.strip(" 《》\"'「」")
                # Trim trailing parenthetical confidence notes from artist if long
                artist = re.split(r"[（(]", right.strip(), maxsplit=1)[0].strip(" 《》\"'「」")
                break
        if not title:
            bm = _AI_BOOKTITLE_RE.search(body)
            if bm:
                title = bm.group(1).strip()
        if not title or len(title) > 100:
            continue
        key = (title.lower(), artist.lower())
        if key in seen:
            continue
        seen.add(key)
        candidates.append(LookupCandidate(title=title, artist=artist, source="AI"))
        if len(candidates) >= 8:
            break
    return candidates


def format_identified_name(
    candidate: LookupCandidate, naming_style: str = "title_artist"
) -> str:
    """Format an identified song candidate into a clean folder/group name."""
    title = (candidate.title or "").strip()
    artist = (candidate.artist or "").strip()
    if naming_style == "title_only" or not artist:
        return title
    return f"{title} - {artist}"


def _encode_wav_snippet_b64(y: np.ndarray, sr: int, max_sec: float = 25.0) -> str:
    """Extract the strongest active segment (up to max_sec) as base64 16-bit PCM WAV."""
    import librosa
    from scipy.io import wavfile

    from recording_classifier.melody_synth import _select_active_segment

    arr = np.asarray(y, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return ""

    target_sr = 16000
    if sr != target_sr:
        arr = librosa.resample(arr, orig_sr=sr, target_sr=target_sr).astype(np.float32, copy=False)

    seg, _start = _select_active_segment(arr, target_sr, duration_sec=max_sec)
    peak = float(np.max(np.abs(seg))) if seg.size else 0.0
    if peak > 1e-6:
        seg = seg * (0.90 / peak)
    pcm16 = (np.clip(seg, -1.0, 1.0) * 32767.0).astype(np.int16)

    buf = io.BytesIO()
    wavfile.write(buf, target_sr, pcm16)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _post_openai_chat(
    api_base: str,
    api_key: str,
    model: str,
    messages: list[dict[str, object]],
    timeout: float = 25.0,
) -> str:
    """POST to an OpenAI-compatible /chat/completions endpoint and return message content."""
    base = (api_base or "").strip().rstrip("/")
    model_name = (model or "").strip()
    if not base or not model_name:
        raise ValueError("AI API base URL and model name are required.")

    url = base if base.endswith("/chat/completions") else f"{base}/chat/completions"
    payload = {
        "model": model_name,
        "temperature": 0.2,
        "messages": messages,
    }
    headers = {
        "Content-Type": "application/json",
        "User-Agent": _APP_UA,
    }
    token = (api_key or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:200] if hasattr(exc, "read") else ""
        raise RuntimeError(f"AI API error (HTTP {exc.code}): {body or exc.reason}") from exc
    except Exception as exc:
        raise RuntimeError(f"AI API request failed: {exc}") from exc

    data = json.loads(raw)
    if isinstance(data, dict):
        choices = data.get("choices") or []
        if choices and isinstance(choices[0], dict):
            msg = choices[0].get("message") or {}
            return str(msg.get("content") or "")
    return ""


def search_lyrics_via_ai_api(
    lyrics_text: str,
    api_base: str,
    api_key: str,
    model: str,
    lang: str = "zh",
    timeout: float = 25.0,
) -> list[LookupCandidate]:
    """Identify song candidates via an OpenAI-compatible /chat/completions endpoint."""
    prompt = build_ai_identification_prompt(lyrics_text, lang=lang)
    content = _post_openai_chat(
        api_base=api_base,
        api_key=api_key,
        model=model,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a media identification assistant for songs, speeches, recitations, and monologues. "
                    "Respond strictly with numbered lines formatted as '1. Title - Artist/Speaker/Author'. No extra commentary."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        timeout=timeout,
    )
    return _parse_ai_candidates(content)


def identify_group_via_ai_api(
    db_path: str | Path,
    group_id: str,
    api_base: str,
    api_key: str,
    model: str,
    privacy_mode: str = "desensitized",
    allow_synth_audio: bool = True,
    lang: str = "zh",
    timeout: float = 35.0,
) -> tuple[list[LookupCandidate], str]:
    """Identify a group's song title/artist via an OpenAI-compatible endpoint.

    Returns ``(candidates, mode_used)`` where ``mode_used`` is one of:
    ``"desensitized_lyrics"``, ``"desensitized_melody"``, ``"raw_audio"``, or
    ``"skipped_no_lyrics"``.
    """
    from recording_classifier.audio import load_audio
    from recording_classifier.melody_synth import synthesize_desensitized_melody

    with FeatureCache(db_path) as cache:
        if cache.get_group(group_id) is None:
            raise KeyError(f"Group not found: {group_id}")
        members = cache.load_by_group(group_id)

    transcripts = [m.transcript for m in members if (m.transcript or "").strip()]
    lyric_q = extract_desensitized_lyric_query(transcripts) if transcripts else None
    lyric_text = lyric_q.query_text.strip() if lyric_q is not None else ""

    existing = [m for m in members if Path(m.path).is_file()]
    existing.sort(key=lambda r: r.active_duration)
    rep_path = Path(existing[len(existing) // 2].path) if existing else None

    sys_msg = {
        "role": "system",
        "content": (
            "You are a media identification assistant for songs, instrumental pieces, speeches, and recitations. "
            "Respond ONLY with a JSON array of up to 3 objects: "
            "[{\"title\": \"...\", \"artist\": \"...\", \"confidence\": \"high|medium|low\"}]. "
            "Put the artist, composer, speaker, or author in artist. No markdown prose."
        ),
    }
    json_inst = (
        "请根据提供的信息识别最可能的原作（歌曲、乐曲、演讲、朗诵或独白），仅返回 JSON 数组（最多 3 项）："
        "[{\"title\": \"作品名\", \"artist\": \"歌手/作曲家/演讲者/作者\", \"confidence\": \"high|medium|low\"}]。"
        if lang == "zh"
        else "Identify the most likely original work (song, instrumental piece, speech, recitation, or monologue). "
        "Return ONLY a JSON array (max 3 items): "
        "[{\"title\": \"Title\", \"artist\": \"Artist/Composer/Speaker/Author\", \"confidence\": \"high|medium|low\"}]."
    )

    if privacy_mode == "raw_audio":
        if rep_path is None:
            return [], "skipped_no_audio"
        y = load_audio(rep_path, target_sr=16000)
        b64 = _encode_wav_snippet_b64(y, 16000, max_sec=25.0)
        text_body = json_inst
        if lyric_text:
            text_body += f"\n\nASR text:\n{lyric_text}"
        messages = [
            sys_msg,
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": text_body},
                    {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                ],
            },
        ]
        raw_reply = _post_openai_chat(api_base, api_key, model, messages, timeout=timeout)
        return _parse_ai_candidates(raw_reply), "raw_audio"

    # Default: privacy-preserving desensitized mode.
    if lyric_text:
        messages = [
            sys_msg,
            {"role": "user", "content": f"{json_inst}\n\n{lyric_text}"},
        ]
        raw_reply = _post_openai_chat(api_base, api_key, model, messages, timeout=timeout)
        return _parse_ai_candidates(raw_reply), "desensitized_lyrics"

    if allow_synth_audio and rep_path is not None:
        y = load_audio(rep_path, target_sr=22050)
        synth, _meta = synthesize_desensitized_melody(
            y,
            sr=22050,
            duration_sec=25.0,
            snap_semitones=True,
            normalize_dynamics=True,
        )
        b64 = _encode_wav_snippet_b64(synth, 22050, max_sec=25.0)
        if b64:
            messages = [
                sys_msg,
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"{json_inst}\n(Note: Audio is a desensitized single-voice melody contour "
                                "synthesized from pitch and envelope only.)"
                            ),
                        },
                        {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                    ],
                },
            ]
            raw_reply = _post_openai_chat(api_base, api_key, model, messages, timeout=timeout)
            return _parse_ai_candidates(raw_reply), "desensitized_melody"

    return [], "skipped_no_lyrics"


def build_musipedia_url(parsons_code: str, keywords: str = "") -> str:
    """Build a Musipedia contour URL using strictly sanitized [udr] characters."""
    code = _PARSONS_CLEAN_RE.sub("", (parsons_code or "").lower())
    if not code:
        return ""
    url = f"https://www.musipedia.org/{code}"
    kw = (keywords or "").strip()
    if kw:
        url = f"{url}/{urllib.parse.quote(kw)}"
    return url


def search_melody_online(
    parsons_code: str,
    keywords: str = "",
    timeout: float = 10.0,
) -> tuple[list[LookupCandidate], str]:
    """Query Musipedia using a strictly sanitized [udr] Parsons Code contour."""
    url = build_musipedia_url(parsons_code, keywords=keywords)
    if not url:
        return [], ""

    try:
        html = _fetch_text(url, user_agent=_BROWSER_UA, timeout=timeout)
    except urllib.error.HTTPError as exc:
        if exc.code == 403:
            raise RuntimeError(
                "Musipedia blocked direct automated lookup (HTTP 403). "
                "Please click 'Open in Musipedia' to view this contour in your browser."
            ) from exc
        raise RuntimeError(f"Musipedia lookup failed: HTTP Error {exc.code}: {exc.reason}") from exc
    except Exception as exc:
        raise RuntimeError(f"Musipedia lookup failed: {exc}") from exc

    return _parse_musipedia_html(html), url
