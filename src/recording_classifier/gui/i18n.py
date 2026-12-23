"""Lightweight 10-language i18n loader with system locale detection and English fallback."""

from __future__ import annotations

import json
import os
from pathlib import Path

# Ordered by GitHub language contributor ranking.
SUPPORTED_LANGUAGES: tuple[tuple[str, str], ...] = (
    ("en", "English"),
    ("zh", "中文"),
    ("es", "Español"),
    ("pt", "Português"),
    ("ja", "日本語"),
    ("id", "Bahasa Indonesia"),
    ("de", "Deutsch"),
    ("ru", "Русский"),
    ("fr", "Français"),
    ("ko", "한국어"),
)

SUPPORTED_LANG_CODES: frozenset[str] = frozenset(code for code, _ in SUPPORTED_LANGUAGES)

_I18N_DIR = Path(__file__).resolve().parent / "i18n"
_CACHE: dict[str, dict[str, str]] = {}


def load_catalog(lang: str) -> dict[str, str]:
    """Load and cache the translation JSON for ``lang`` (empty dict if missing)."""
    code = (lang or "en").strip().lower()
    if code in _CACHE:
        return _CACHE[code]
    path = _I18N_DIR / f"{code}.json"
    if not path.is_file():
        _CACHE[code] = {}
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        catalog = {str(k): str(v) for k, v in data.items()} if isinstance(data, dict) else {}
    except Exception:
        catalog = {}
    _CACHE[code] = catalog
    return catalog


def detect_system_language() -> str:
    """Detect preferred UI language from environment or Qt locale; fallback to 'en'."""
    candidates: list[str] = []
    for var in ("LC_ALL", "LC_MESSAGES", "LANG"):
        val = os.environ.get(var, "").strip()
        if val and val.upper() not in ("C", "POSIX"):
            candidates.append(val)
    try:
        from PySide6.QtCore import QLocale

        candidates.append(QLocale.system().name())
    except Exception:
        pass

    for raw in candidates:
        base = raw.split(".", 1)[0].split("@", 1)[0].replace("-", "_").lower()
        prefix = base.split("_", 1)[0]
        if prefix in SUPPORTED_LANG_CODES:
            return prefix
    return "en"


def tr(lang: str, key: str, **kwargs: object) -> str:
    """Translate ``key`` in ``lang``, falling back to English and then the raw key."""
    code = (lang or "en").strip().lower()
    text = load_catalog(code).get(key)
    if text is None and code != "en":
        text = load_catalog("en").get(key)
    if text is None:
        return key
    if kwargs:
        try:
            return text.format(**kwargs)
        except Exception:
            return text
    return text
