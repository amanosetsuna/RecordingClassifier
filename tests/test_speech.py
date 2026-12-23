"""Tests for local vocal content classification (singing vs speech vs conversation)."""

from __future__ import annotations

import numpy as np

from recording_classifier.speech import classify_vocal_content

SR = 22050


def _synth_melodic_singing(sr: int = SR) -> np.ndarray:
    notes = [
        (261.63, 0.7), (293.66, 0.7), (329.63, 0.8), (392.00, 0.9),
        (329.63, 0.7), (293.66, 0.7), (261.63, 0.9),
    ]
    parts = []
    for freq, dur in notes:
        t = np.arange(int(round(dur * sr)), dtype=np.float32) / float(sr)
        sig = (
            0.7 * np.sin(2.0 * np.pi * freq * t)
            + 0.35 * np.sin(2.0 * np.pi * 2.0 * freq * t)
            + 0.15 * np.sin(2.0 * np.pi * 3.0 * freq * t)
        ).astype(np.float32)
        parts.append(sig)
    return np.concatenate(parts, axis=0)


def _synth_gliding_voice(
    base_hz: float,
    dur_sec: float,
    harmonic_weights: tuple[float, ...],
    mod_hz: float = 2.8,
    mod_depth_hz: float = 45.0,
    sr: int = SR,
) -> np.ndarray:
    """Synthesize a non-melodic speech-like voiced signal with rapid pitch gliding."""
    n = int(round(dur_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    rng = np.random.default_rng(42)
    f0 = base_hz + mod_depth_hz * np.sin(2.0 * np.pi * mod_hz * t) + 22.0 * np.sin(2.0 * np.pi * 4.7 * t)
    phase = 2.0 * np.pi * np.cumsum(f0 / float(sr))
    sig = np.zeros(n, dtype=np.float64)
    for k, w in enumerate(harmonic_weights, start=1):
        sig += w * np.sin(k * phase)
    # Add light syllable amplitude modulation so it resembles running speech.
    env = 0.55 + 0.45 * np.abs(np.sin(2.0 * np.pi * 2.3 * t))
    noise = 0.04 * rng.standard_normal(n)
    return ((sig * env) + noise).astype(np.float32)


def test_classify_vocal_content_detects_singing() -> None:
    y = _synth_melodic_singing()
    res = classify_vocal_content(y, sr=SR)
    assert res["speech_type"] == "singing"
    assert res["melodic_score"] >= 0.32


def test_classify_vocal_content_detects_single_speaker_speech() -> None:
    y = _synth_gliding_voice(
        base_hz=145.0,
        dur_sec=14.0,
        harmonic_weights=(1.0, 0.7, 0.4, 0.2),
        mod_hz=3.1,
        mod_depth_hz=48.0,
    )
    res = classify_vocal_content(y, sr=SR)
    assert res["speech_type"] == "speech"


def test_classify_vocal_content_detects_multi_speaker_conversation() -> None:
    # Alternating two distinct voices (low fundamental/warm vs higher fundamental/bright)
    speaker_a = _synth_gliding_voice(
        base_hz=120.0,
        dur_sec=1.5,
        harmonic_weights=(1.0, 0.3, 0.1, 0.05),
        mod_hz=3.0,
        mod_depth_hz=38.0,
    )
    speaker_b = _synth_gliding_voice(
        base_hz=260.0,
        dur_sec=1.5,
        harmonic_weights=(0.3, 0.6, 0.9, 1.0, 0.8),
        mod_hz=3.4,
        mod_depth_hz=65.0,
    )
    turns = [speaker_a, speaker_b] * 5  # 15 seconds total
    y = np.concatenate(turns, axis=0)
    res = classify_vocal_content(y, sr=SR)
    assert res["speech_type"] == "conversation"


def test_classify_vocal_groups_speech_backfills_existing_db(tmp_path, monkeypatch) -> None:
    import recording_classifier.pipeline as pl
    from recording_classifier.cache import FeatureCache, RecordingRecord

    db_path = tmp_path / "backfill.db"
    sing_file = tmp_path / "song.m4a"
    talk_file = tmp_path / "talk.m4a"
    sing_file.write_bytes(b"s")
    talk_file.write_bytes(b"t")

    with FeatureCache(db_path) as cache:
        g_sing = cache.create_group("vocal", name="Song")
        g_talk = cache.create_group("vocal", name="Talk")
        for p, h, gid in ((sing_file, "h1", g_sing.id), (talk_file, "h2", g_talk.id)):
            cache.upsert(
                RecordingRecord(
                    path=str(p),
                    file_hash=h,
                    size_bytes=1,
                    mtime=1.0,
                    original_duration=14.0,
                    active_duration=14.0,
                    modality="vocal",
                    modality_score=40.0,
                    transcript="sample words",
                    normalized_lyrics="sample words",
                    chroma_events=np.zeros((0, 12), dtype=np.float32),
                    coarse_vec=np.zeros(300, dtype=np.float32),
                    updated_at=1.0,
                    group_id=gid,
                    speech_type="",
                )
            )

    sing_audio = _synth_melodic_singing()
    talk_audio = _synth_gliding_voice(
        base_hz=145.0,
        dur_sec=14.0,
        harmonic_weights=(1.0, 0.7, 0.4, 0.2),
        mod_hz=3.1,
        mod_depth_hz=48.0,
    )

    monkeypatch.setattr(
        pl,
        "load_audio",
        lambda path, target_sr=22050: sing_audio if path.name == "song.m4a" else talk_audio,
    )
    monkeypatch.setattr(pl, "preprocess_audio", lambda y, sr, cfg: (y, 14.0, 14.0))

    summary = pl.classify_vocal_groups_speech(db_path)
    assert summary["checked_groups"] == 2
    assert summary["speech_groups"] == 1
    with FeatureCache(db_path) as cache:
        assert cache.get_group(g_sing.id).category_id == "vocal"
        assert cache.get_group(g_talk.id).category_id == "speech"


def test_classify_vocal_content_rejects_short_vowel_speech() -> None:
    # Realistic fast narration: 0.18s vowels with small pauses, ~4-semitone pitch span
    chunks = []
    pitches = [140.0, 152.0, 136.0, 160.0, 145.0, 150.0, 138.0, 155.0]
    pause = np.zeros(int(0.06 * SR), dtype=np.float32)
    for k in range(48):
        hz = pitches[k % len(pitches)]
        t = np.arange(int(0.18 * SR), dtype=np.float64) / float(SR)
        # Gentle spoken inflection across the short vowel
        f0 = hz + 14.0 * np.sin(2.0 * np.pi * 4.5 * t)
        ph = 2.0 * np.pi * np.cumsum(f0 / float(SR))
        sig = (0.7 * np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph)).astype(np.float32)
        chunks.extend([sig, pause])
    y = np.concatenate(chunks, axis=0)
    res = classify_vocal_content(y, sr=SR, units_per_min=185.0)
    assert res["speech_type"] == "speech"


def test_reclassify_group_runs_auto_modality_and_speech(tmp_path, monkeypatch) -> None:
    import recording_classifier.pipeline as pl
    from recording_classifier.cache import FeatureCache, RecordingRecord
    from recording_classifier.vocal import VocalResult

    db_path = tmp_path / "reclass.db"
    f_inst = tmp_path / "was_inst.m4a"
    f_talk = tmp_path / "was_song.m4a"
    f_inst.write_bytes(b"a")
    f_talk.write_bytes(b"b")

    with FeatureCache(db_path) as cache:
        g_inst = cache.create_group("instrumental", name="Keep Inst")
        g_talk = cache.create_group("vocal", name="Keep Talk")
        for p, h, gid, mod in (
            (f_inst, "rh1", g_inst.id, "instrumental"),
            (f_talk, "rh2", g_talk.id, "vocal"),
        ):
            cache.upsert(
                RecordingRecord(
                    path=str(p),
                    file_hash=h,
                    size_bytes=1,
                    mtime=1.0,
                    original_duration=14.0,
                    active_duration=14.0,
                    modality=mod,
                    modality_score=20.0,
                    transcript="",
                    normalized_lyrics="",
                    chroma_events=np.zeros((0, 12), dtype=np.float32),
                    coarse_vec=np.zeros(300, dtype=np.float32),
                    updated_at=1.0,
                    group_id=gid,
                )
            )

    sing_audio = _synth_melodic_singing()
    talk_audio = _synth_gliding_voice(
        base_hz=145.0,
        dur_sec=14.0,
        harmonic_weights=(1.0, 0.7, 0.4, 0.2),
        mod_hz=3.1,
        mod_depth_hz=48.0,
    )
    monkeypatch.setattr(
        pl,
        "load_audio",
        lambda path, target_sr=22050: sing_audio if path.name == "was_inst.m4a" else talk_audio,
    )
    monkeypatch.setattr(pl, "preprocess_audio", lambda y, sr, cfg: (y, 14.0, 14.0))
    monkeypatch.setattr(
        pl.VocalTranscriber,
        "probe_and_transcribe",
        lambda self, y, sr, mode="auto": VocalResult(
            is_vocal=True,
            modality_score=45.0 if len(y) == len(sing_audio) else 180.0,
            raw_transcript="sample text",
            normalized_lyrics="sample text",
        ),
    )

    r1 = pl.reclassify_group(db_path, g_inst.id, refresh_id=True)
    assert r1["new_modality"] == "vocal"
    assert r1["new_category"] == "vocal"
    assert r1["group_id"] != g_inst.id
    assert r1["group_id"].startswith("grp_")

    r2 = pl.reclassify_group(db_path, g_talk.id, refresh_id=True)
    assert r2["new_modality"] == "vocal"
    assert r2["new_category"] == "speech"
    assert r2["group_id"] != g_talk.id


def test_classify_vocal_content_handles_expressive_narration() -> None:
    # Expressive narration: slightly longer 0.28s inflected vowels, fast rate, low lyric repetition
    chunks = []
    pitches = [135.0, 155.0, 142.0, 168.0, 130.0, 160.0, 148.0, 152.0]
    pause = np.zeros(int(0.05 * SR), dtype=np.float32)
    for k in range(36):
        hz = pitches[k % len(pitches)]
        t = np.arange(int(0.28 * SR), dtype=np.float64) / float(SR)
        f0 = hz + 18.0 * np.sin(2.0 * np.pi * 4.2 * t)
        ph = 2.0 * np.pi * np.cumsum(f0 / float(SR))
        sig = (0.7 * np.sin(ph) + 0.5 * np.sin(2 * ph) + 0.3 * np.sin(3 * ph)).astype(np.float32)
        chunks.extend([sig, pause])
    y = np.concatenate(chunks, axis=0)
    unique_words = " ".join(f"w{i}" for i in range(120))
    res = classify_vocal_content(y, sr=SR, units_per_min=185.0, normalized_lyrics=unique_words)
    assert res["speech_type"] == "speech"
