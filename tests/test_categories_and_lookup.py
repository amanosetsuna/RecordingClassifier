"""Tests for custom categories, legacy migration, category-aware moves, and desensitized lookup."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from recording_classifier import lookup
from recording_classifier.cache import FeatureCache, RecordingRecord
from recording_classifier.organize import apply_moves, undo_last_move
from recording_classifier.pipeline import build_report_from_db


def test_legacy_groups_table_migrates_category_id(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy_groups.db"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        CREATE TABLE groups (
            id TEXT PRIMARY KEY,
            modality TEXT NOT NULL,
            name TEXT NOT NULL DEFAULT '',
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    )
    conn.execute(
        "INSERT INTO groups VALUES (?, ?, ?, ?, ?)",
        ("vocal_001", "vocal", "Old Song", 1.0, 2.0),
    )
    conn.commit()
    conn.close()

    with FeatureCache(db_path) as cache:
        cats = {c.id: c for c in cache.list_categories()}
        for bid in ("vocal", "instrumental", "speech", "misc"):
            assert bid in cats and cats[bid].is_builtin
        assert "conversation" not in cats
        grp = cache.get_group("vocal_001")
        assert grp is not None
        assert grp.category_id == "vocal"
        assert grp.name == "Old Song"


def test_category_dirs_move_preserves_filenames_and_undoes(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    default_out = tmp_path / "library"
    custom_cat_dir = tmp_path / "talks_archive"
    staging.mkdir()
    db_path = tmp_path / "cats.db"

    keep = staging / "readme.txt"
    keep.write_text("keep", encoding="utf-8")

    with FeatureCache(db_path) as cache:
        cache.update_category("vocal", name="Songs")
        talk_cat = cache.create_category(
            name="Talks", strategy="vocal", target_dir=str(custom_cat_dir)
        )
        g_song = cache.create_group("vocal", name="Track A", category_id="vocal")
        g_talk = cache.create_group("vocal", name="Speech B", category_id=talk_cat.id)

        f1 = staging / "20260101_take1.m4a"
        f2 = staging / "20260102_take2.m4a"
        f1.write_bytes(b"s1")
        f2.write_bytes(b"s2")

        for idx, (p, gid) in enumerate(((f1, g_song.id), (f2, g_talk.id))):
            cache.upsert(
                RecordingRecord(
                    path=str(p),
                    file_hash=f"ch_{idx}",
                    size_bytes=2,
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
                    group_id=gid,
                )
            )

    report = build_report_from_db(db_path)
    assert len(report["categories"]) == 5

    res = apply_moves(
        db_path,
        staging,
        target_dir=default_out,
        use_category_dirs=True,
    )
    assert res["moved"] == 2
    # Original filenames preserved; folders organized by category.
    assert (default_out / "Songs" / "Track A" / "20260101_take1.m4a").is_file()
    assert (custom_cat_dir / "Speech B" / "20260102_take2.m4a").is_file()
    assert keep.is_file()

    undo_res = undo_last_move(db_path)
    assert undo_res["restored"] == 2
    assert f1.is_file()
    assert f2.is_file()
    assert not default_out.exists()
    assert not custom_cat_dir.exists()


def test_extract_desensitized_lyric_query_filters_one_off_remarks() -> None:
    transcripts = [
        "我的电话号码一二三，刚才关门太吵了。夜空下的星星轻轻闪烁，微风吹过安静的街道，远处传来缓慢的钟声。",
        "夜空下的星星轻轻闪烁，微风吹过安静的街道，远处传来缓慢的钟声。",
        "今天有点困。夜空下的星星轻轻闪烁，微风吹过安静的街道，远处传来缓慢的钟声。",
    ]
    q = lookup.extract_desensitized_lyric_query(transcripts)
    assert q.kind == "lyrics"
    lines = [ln.strip() for ln in q.query_text.splitlines() if ln.strip()]
    assert len(lines) >= 2
    assert "夜空下的星星轻轻闪烁" in q.query_text
    assert "远处传来缓慢的钟声" in q.query_text
    assert "电话" not in q.query_text
    assert "关门" not in q.query_text
    assert "有点困" not in q.query_text


def test_ai_prompt_web_urls_and_api_lookup_mocked(monkeypatch) -> None:
    lyrics = "夜空下的星星轻轻闪烁\n微风吹过安静的街道"
    prompt = lookup.build_ai_identification_prompt(lyrics, lang="zh")
    assert "夜空下的星星轻轻闪烁" in prompt
    assert "微风吹过安静的街道" in prompt
    assert "作品名 - 作者/歌手/演讲者" in prompt
    assert "演讲" in prompt
    prompt_en = lookup.build_ai_identification_prompt(lyrics, lang="en")
    assert "speech" in prompt_en.lower()
    assert "recitation" in prompt_en.lower()
    assert "Title - Artist/Speaker/Author" in prompt_en

    provider_ids = [p["id"] for p in lookup.WEB_AI_PROVIDERS]
    assert "deepseek" not in provider_ids
    for pid in ("chatgpt", "gemini", "duckai", "perplexity", "google", "custom"):
        assert pid in provider_ids

    chatgpt_default = lookup.build_web_ai_url("chatgpt", prompt)
    assert chatgpt_default.startswith("https://chatgpt.com/?q=")
    assert "temporary-chat=true" not in chatgpt_default
    chatgpt_temp = lookup.build_web_ai_url("chatgpt", prompt, temporary_chat=True)
    assert chatgpt_temp.startswith("https://chatgpt.com/?temporary-chat=true&q=")
    chatgpt_normal = lookup.build_web_ai_url("chatgpt", prompt, temporary_chat=False)
    assert chatgpt_normal.startswith("https://chatgpt.com/?q=")
    assert "temporary-chat=true" not in chatgpt_normal

    assert lookup.build_web_ai_url("gemini", prompt) == "https://gemini.google.com/app"
    assert lookup.build_web_ai_url("duckai", prompt) == "https://duck.ai/"
    assert lookup.build_web_ai_url("perplexity", prompt).startswith(
        "https://www.perplexity.ai/search?q="
    )
    assert "lyrics" in lookup.build_web_ai_url("google", prompt, raw_lyrics=lyrics)
    assert lookup.build_web_ai_url(
        "custom", prompt, custom_url="https://example.invalid/chat?q={q}"
    ).startswith("https://example.invalid/chat?q=")
    assert (
        lookup.build_web_ai_url(
            "custom", prompt, custom_url="https://example.invalid/chat"
        )
        == "https://example.invalid/chat"
    )
    assert lookup.build_web_ai_url("custom", prompt, custom_url="") == ""

    class _FakeResp:
        def __init__(self, body: str) -> None:
            self._body = body.encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    captured: dict[str, object] = {}

    def _fake_urlopen(req, timeout=25.0):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        return _FakeResp(
            json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "content": "1. Starlight Walk - Demo Artist\n2. 《Night Breeze》 - Sample Singer"
                            }
                        }
                    ]
                }
            )
        )

    monkeypatch.setattr(lookup.urllib.request, "urlopen", _fake_urlopen)
    cands = lookup.search_lyrics_via_ai_api(
        lyrics,
        api_base="https://example.invalid/v1",
        api_key="test-key",
        model="demo-model",
        lang="zh",
    )
    assert captured["url"] == "https://example.invalid/v1/chat/completions"
    assert captured["auth"] == "Bearer test-key"
    assert len(cands) == 2
    assert cands[0].title == "Starlight Walk"
    assert cands[0].artist == "Demo Artist"
    assert cands[0].source == "AI"
    assert cands[1].title == "Night Breeze"
    assert cands[1].artist == "Sample Singer"


def test_extract_desensitized_melody_query_parsons_code() -> None:
    # C -> D -> E -> G -> E -> D -> C  =>  u u u d d d
    pitch_classes = [0, 2, 4, 7, 4, 2, 0]
    events = np.zeros((len(pitch_classes), 12), dtype=np.float32)
    for i, pc in enumerate(pitch_classes):
        events[i, pc] = 1.0

    q = lookup.extract_desensitized_melody_query([events])
    assert q.kind == "melody"
    assert q.query_text == "uuuddd"
    assert q.preview_url == "https://www.musipedia.org/uuuddd"


def test_search_lyrics_and_melody_online_mocked(monkeypatch) -> None:
    def _fake_fetch_json(url: str, user_agent: str, timeout: float):
        if "genius.com" in url:
            return {
                "response": {
                    "sections": [
                        {
                            "type": "lyric",
                            "hits": [
                                {
                                    "result": {
                                        "title": "Starlight Walk",
                                        "artist_names": "Demo Artist",
                                        "path": "/Demo-artist-starlight-walk-lyrics",
                                    }
                                }
                            ],
                        }
                    ]
                }
            }
        return [
            {
                "trackName": "Night Breeze",
                "artistName": "Another Artist",
                "albumName": "Sample Album",
            }
        ]

    monkeypatch.setattr(lookup, "_fetch_json", _fake_fetch_json)
    cands = lookup.search_lyrics_online("starlight walk")
    assert len(cands) == 2
    assert cands[0].source == "Genius"
    assert cands[0].title == "Starlight Walk"
    assert cands[1].source == "LRCLIB"

    captured_urls: list[str] = []

    def _fake_fetch_text(url: str, user_agent: str, timeout: float) -> str:
        captured_urls.append(url)
        return '<html><body><a class="tune" href="/?id=42">Theme in G Major</a></body></html>'

    monkeypatch.setattr(lookup, "_fetch_text", _fake_fetch_text)
    mcands, murl = lookup.search_melody_online("UUU!!ddd 123", keywords="classical")
    assert murl == "https://www.musipedia.org/uuuddd/classical"
    assert captured_urls == [murl]
    assert len(mcands) == 1
    assert mcands[0].title == "Theme in G Major"


def test_lookup_url_helpers_and_musipedia_403(monkeypatch) -> None:
    import urllib.error

    assert lookup.build_musipedia_url("UUU! 123 ddd", "baroque") == (
        "https://www.musipedia.org/uuuddd/baroque"
    )
    assert "lyrics" in lookup.build_lyric_browser_search_url("starlight walk")

    def _fake_403(url: str, user_agent: str, timeout: float) -> str:
        raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)

    monkeypatch.setattr(lookup, "_fetch_text", _fake_403)
    try:
        lookup.search_melody_online("uuuddd")
        raise AssertionError("Expected RuntimeError on HTTP 403")
    except RuntimeError as exc:
        assert "HTTP 403" in str(exc)
        assert "Open in Musipedia" in str(exc)


def test_unclustered_routes_to_miscellaneous_category(tmp_path: Path) -> None:
    staging = tmp_path / "staging"
    out = tmp_path / "library"
    staging.mkdir()
    db_path = tmp_path / "misc.db"

    f_unc = staging / "fragment.m4a"
    f_unc.write_bytes(b"frag")
    with FeatureCache(db_path) as cache:
        cache.upsert(
            RecordingRecord(
                path=str(f_unc),
                file_hash="mh1",
                size_bytes=4,
                mtime=1.0,
                original_duration=4.0,
                active_duration=3.5,
                modality="instrumental",
                modality_score=0.0,
                transcript="",
                normalized_lyrics="",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=None,
            )
        )

    res = apply_moves(
        db_path,
        staging,
        target_dir=out,
        include_unclustered=True,
        use_category_dirs=True,
    )
    assert res["moved"] == 1
    assert (out / "Miscellaneous" / "unclustered_instrumental" / "fragment.m4a").is_file()


def test_ai_json_parsing_formatting_and_identify_group_mocked(
    tmp_path: Path, monkeypatch
) -> None:
    cands = lookup._parse_ai_candidates(
        '```json\n[{"title": "Nocturne Op.9 No.2", "artist": "Chopin", "confidence": "high"}]\n```'
    )
    assert len(cands) == 1
    assert cands[0].title == "Nocturne Op.9 No.2"
    assert cands[0].artist == "Chopin"
    assert cands[0].confidence == "high"
    assert lookup.format_identified_name(cands[0], "title_only") == "Nocturne Op.9 No.2"
    assert (
        lookup.format_identified_name(cands[0], "title_artist")
        == "Nocturne Op.9 No.2 - Chopin"
    )

    db_path = tmp_path / "id_ai.db"
    with FeatureCache(db_path) as cache:
        gv = cache.create_group("vocal")
        gi = cache.create_group("instrumental")
        cache.upsert(
            RecordingRecord(
                path=str(tmp_path / "v1.m4a"),
                file_hash="iv1",
                size_bytes=10,
                mtime=1.0,
                original_duration=10.0,
                active_duration=9.0,
                modality="vocal",
                modality_score=50.0,
                transcript="夜空下的星星轻轻闪烁，微风吹过安静的街道。",
                normalized_lyrics="ye kong",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=gv.id,
            )
        )
        cache.upsert(
            RecordingRecord(
                path=str(tmp_path / "missing_inst.m4a"),
                file_hash="ii1",
                size_bytes=10,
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

    captured: list[dict[str, object]] = []

    def _fake_chat(api_base, api_key, model, messages, timeout=35.0) -> str:
        captured.append({"messages": messages})
        return '[{"title": "Starlight Walk", "artist": "Demo Artist", "confidence": "high"}]'

    monkeypatch.setattr(lookup, "_post_openai_chat", _fake_chat)
    res_v, mode_v = lookup.identify_group_via_ai_api(
        db_path,
        gv.id,
        api_base="https://example.invalid/v1",
        api_key="k",
        model="demo",
        privacy_mode="desensitized",
    )
    assert mode_v == "desensitized_lyrics"
    assert len(res_v) == 1
    assert res_v[0].confidence == "high"
    assert len(captured) == 1

    res_i, mode_i = lookup.identify_group_via_ai_api(
        db_path,
        gi.id,
        api_base="https://example.invalid/v1",
        api_key="k",
        model="demo",
        privacy_mode="desensitized",
        allow_synth_audio=False,
    )
    assert mode_i == "skipped_no_lyrics"
    assert res_i == []


def test_instrumental_group_exposes_cached_lyrics_and_retranscribes(
    tmp_path: Path, monkeypatch
) -> None:
    import recording_classifier.pipeline as pl
    from recording_classifier.vocal import VocalResult

    db_path = tmp_path / "inst_vocal.db"
    audio_file = tmp_path / "borderline.m4a"
    audio_file.write_bytes(b"placeholder")

    with FeatureCache(db_path) as cache:
        gi = cache.create_group("instrumental", name="Keep Name")
        cache.upsert(
            RecordingRecord(
                path=str(audio_file),
                file_hash="bv1",
                size_bytes=11,
                mtime=1.0,
                original_duration=10.0,
                active_duration=9.0,
                modality="vocal",
                modality_score=30.0,
                transcript="夜空下的星星轻轻闪烁，微风吹过安静的街道。",
                normalized_lyrics="ye kong",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=gi.id,
            )
        )

    # Cached transcript is immediately exposed even before changing group modality
    report = build_report_from_db(db_path)
    grp_entry = next(c for c in report["clusters"] if c["id"] == gi.id)
    assert "夜空下的星星轻轻闪烁" in grp_entry["preview_lyrics"]
    q = lookup.prepare_group_lookup(db_path, gi.id)
    assert q.kind == "lyrics"
    assert "夜空下的星星轻轻闪烁" in q.query_text

    # Test forced re-transcription on an instrumental group without lyrics
    empty_file = tmp_path / "silent_lyrics.m4a"
    empty_file.write_bytes(b"placeholder2")
    with FeatureCache(db_path) as cache:
        gi2 = cache.create_group("instrumental", name="Borderline")
        cache.upsert(
            RecordingRecord(
                path=str(empty_file),
                file_hash="bv2",
                size_bytes=12,
                mtime=1.0,
                original_duration=10.0,
                active_duration=9.0,
                modality="instrumental",
                modality_score=21.0,
                transcript="",
                normalized_lyrics="",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=1.0,
                group_id=gi2.id,
            )
        )

    monkeypatch.setattr(pl, "load_audio", lambda path, target_sr=22050: np.ones(target_sr * 4, dtype=np.float32) * 0.1)
    monkeypatch.setattr(pl, "preprocess_audio", lambda y, sr, cfg: (y, 4.0, 4.0))
    monkeypatch.setattr(
        pl.VocalTranscriber,
        "probe_and_transcribe",
        lambda self, y, sr, mode="vocal": VocalResult(
            is_vocal=True,
            modality_score=42.0,
            raw_transcript="清晨微风吹过山谷，阳光照亮前方的路。",
            normalized_lyrics="qing chen wei feng",
        ),
    )
    monkeypatch.setattr(
        pl,
        "classify_vocal_content",
        lambda y, sr, units_per_min=None, normalized_lyrics="": {"speech_type": "singing"},
    )

    res = pl.retranscribe_group_as_vocal(db_path, gi2.id, only_missing=True)
    assert res["transcribed"] == 1
    assert res["has_lyrics"] is True
    with FeatureCache(db_path) as cache:
        grp2 = cache.get_group(gi2.id)
        assert grp2 is not None
        assert grp2.modality == "vocal"
        assert grp2.category_id == "vocal"
        assert grp2.name == "Borderline"


def test_neutral_group_ids_migration_and_misc_consolidation(tmp_path: Path) -> None:
    import re
    import time

    db_path = tmp_path / "neutral.db"
    now = time.time()
    with FeatureCache(db_path) as cache:
        new_grp = cache.create_group("vocal", name="Fresh")
        assert re.match(r"^grp_\d{8}_\d{6}_\d{3}$", new_grp.id)
        assert "vocal" not in new_grp.id
        assert "instrumental" not in new_grp.id

        # Insert legacy IDs directly
        cache._conn.execute(
            "INSERT INTO groups (id, modality, name, category_id, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            ("instrumental_005", "instrumental", "My Piece", "instrumental", now - 10, now - 10),
        )
        cache._conn.commit()
        cache.upsert(
            RecordingRecord(
                path=str(tmp_path / "a.m4a"),
                file_hash="nh1",
                size_bytes=1,
                mtime=1.0,
                original_duration=10.0,
                active_duration=10.0,
                modality="instrumental",
                modality_score=0.0,
                transcript="",
                normalized_lyrics="",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=now,
                group_id="instrumental_005",
            )
        )
        cache.upsert(
            RecordingRecord(
                path=str(tmp_path / "orphan.m4a"),
                file_hash="nh2",
                size_bytes=1,
                mtime=1.0,
                original_duration=5.0,
                active_duration=5.0,
                modality="instrumental",
                modality_score=0.0,
                transcript="",
                normalized_lyrics="",
                chroma_events=np.zeros((0, 12), dtype=np.float32),
                coarse_vec=np.zeros(300, dtype=np.float32),
                updated_at=now,
                group_id=None,
            )
        )

        mapping = cache.migrate_legacy_group_ids()
        assert "instrumental_005" in mapping
        new_id = mapping["instrumental_005"]
        assert re.match(r"^grp_\d{8}_\d{6}_\d{3}$", new_id)
        migrated = cache.get_group(new_id)
        assert migrated is not None
        assert migrated.name == "My Piece"
        assert cache.get(tmp_path / "a.m4a").group_id == new_id

        moved = cache.consolidate_unclustered_to_misc()
        assert moved == 1
        misc = cache.get_or_create_misc_group()
        assert misc.category_id == "misc"
        assert cache.get(tmp_path / "orphan.m4a").group_id == misc.id


def test_ai_api_providers_and_fetch_ai_models_mocked(monkeypatch) -> None:
    provider_ids = [p["id"] for p in lookup.AI_API_PROVIDERS]
    for pid in ("openai", "gemini", "deepseek", "openrouter", "ollama", "custom"):
        assert pid in provider_ids

    class _FakeResp:
        def __init__(self, body: str) -> None:
            self._body = body.encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    captured: dict[str, object] = {}

    def _fake_urlopen(req, timeout=10.0):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        return _FakeResp(
            json.dumps(
                {
                    "data": [
                        {"id": "models/gemini-2.5-flash"},
                        {"id": "gpt-4o-mini"},
                        {"id": "gemini-2.5-flash"},
                    ]
                }
            )
        )

    monkeypatch.setattr(lookup.urllib.request, "urlopen", _fake_urlopen)
    models = lookup.fetch_ai_models(
        "https://example.invalid/v1/",
        api_key="sk-test",
    )
    assert captured["url"] == "https://example.invalid/v1/models"
    assert captured["auth"] == "Bearer sk-test"
    assert models == ["gemini-2.5-flash", "gpt-4o-mini"]
