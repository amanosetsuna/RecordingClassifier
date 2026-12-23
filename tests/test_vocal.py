"""Tests for vocal lyric normalization, hallucination filtering, and clustering."""

from __future__ import annotations

from recording_classifier.cluster import cluster_from_edges
from recording_classifier.vocal import (
    VocalTranscriber,
    build_vocal_similarity_edges,
    count_lyric_units,
    count_unique_lyric_units,
    is_hallucination,
    normalize_lyrics,
)


def test_normalize_lyrics_converts_cjk_to_toneless_pinyin() -> None:
    s1 = normalize_lyrics("月光洒在窗口，微风轻轻吹过！")
    s2 = normalize_lyrics("月光洒在敞口 微风亲亲吹过")
    assert s1 == "yue guang sa zai chuang kou wei feng qing qing chui guo"
    assert all(ord(ch) < 128 for ch in s1)
    assert "yue guang sa zai" in s2
    assert "wei feng" in s2


def test_normalize_lyrics_tokenizes_kana_and_folds_katakana() -> None:
    # Synthetic Japanese lyric snippets (unrelated to any user recording)
    s1 = normalize_lyrics("あおいそらをみあげて、カタカナもまざるうた")
    s2 = normalize_lyrics("あおいそらをみあげて かたかなもまざるうた")
    assert s1 == s2
    assert count_lyric_units(s1) >= 18
    assert count_unique_lyric_units(s1) >= 12


def test_is_hallucination_filters_boilerplate() -> None:
    assert is_hallucination("字幕由Amara.org社区提供")
    assert is_hallucination("Thank you for watching!")
    assert is_hallucination("谢谢观看")
    assert is_hallucination("Gracias por ver")
    assert is_hallucination("Obrigado por assistir")
    assert is_hallucination("Merci d'avoir regardé")
    assert is_hallucination("Vielen Dank fürs Zuschauen")
    assert is_hallucination("Спасибо за просмотр")
    assert is_hallucination("시청해 주셔서 감사합니다")
    assert is_hallucination("Terima kasih sudah menonton")
    assert not is_hallucination("今天晚上风很轻")


def test_normalize_lyrics_folds_latin_diacritics_only() -> None:
    assert normalize_lyrics("Canción del corazón") == normalize_lyrics("cancion del corazon")
    assert normalize_lyrics("Cœur été naïve über") == "coeur ete naive uber"
    # Japanese dakuten & Korean Hangul syllables stay distinct/intact
    assert normalize_lyrics("が") != normalize_lyrics("か")
    assert "한" in normalize_lyrics("한국어 노래")


def test_vocal_clustering_handles_homophones_and_repeats() -> None:
    song_a_v1 = normalize_lyrics(
        "窗外的雨滴落下来 思念慢慢蔓延开 来不及说的告别 留在昨天的海"
    )
    song_a_v2 = normalize_lyrics(
        "窗外的雨滴落下来 思念漫漫蔓延开 来不及说的告别 留在昨天的海 "
        "窗外的雨滴落下来 思念漫漫蔓延开"
    )
    song_b = normalize_lyrics(
        "奔跑在夏天的操场 抬头看见云朵飞翔 青春的旋律在耳旁 我们一起向前闯"
    )

    edges = build_vocal_similarity_edges([song_a_v1, song_a_v2, song_b], threshold=0.32)
    clusters, unclustered = cluster_from_edges(3, edges, min_cluster_size=2)

    assert len(clusters) == 1
    assert set(clusters[0]) == {0, 1}
    assert unclustered == [2]


def test_vocal_clustering_handles_japanese_variations() -> None:
    # Synthetic Japanese lyrics with script & minor ASR variations
    v1 = normalize_lyrics(
        "静かな夜に星を数えて 小さな声で歌をうたう ココロの奥に響くメロディー"
    )
    v2 = normalize_lyrics(
        "しずかなよるにほしをかぞえて 小さな声でうたをうたう 心の奥に響くめろでぃー"
    )
    other = normalize_lyrics(
        "電車が走る朝の駅前 冷たい風とコーヒーの香り 新しい一日が始まる"
    )

    edges = build_vocal_similarity_edges([v1, v2, other], threshold=0.32)
    clusters, unclustered = cluster_from_edges(3, edges, min_cluster_size=2)

    assert len(clusters) == 1
    assert set(clusters[0]) == {0, 1}
    assert unclustered == [2]


def test_transcriber_falls_back_to_cpu_on_cuda_warmup_error(monkeypatch) -> None:
    """If a CUDA model fails during warmup transcribe, automatically fall back to CPU."""
    import sys
    import types

    calls: list[tuple[str, str]] = []

    class _FakeModel:
        def __init__(self, _name: str, device: str, compute_type: str) -> None:
            self.device = device
            self.compute_type = compute_type
            calls.append((device, compute_type))

        def transcribe(self, _audio, vad_filter: bool = False, beam_size: int = 1):
            if self.device == "cuda":
                raise RuntimeError("Library libcublas.so.12 is not found")
            return iter([]), None

    fake_ct2 = types.SimpleNamespace(
        get_cuda_device_count=lambda: 1,
        get_supported_compute_types=lambda dev: (
            ["int8_float32"] if dev == "cuda" else ["int8"]
        ),
    )
    fake_fw = types.SimpleNamespace(WhisperModel=_FakeModel)

    monkeypatch.setitem(sys.modules, "ctranslate2", fake_ct2)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    transcriber = VocalTranscriber()
    model = transcriber._load_model()
    assert model.device == "cpu"
    assert transcriber._device_used == "cpu (int8)"
    assert ("cuda", "int8_float32") in calls
    assert ("cpu", "int8") in calls


def test_transcribe_array_forwards_singing_thresholds_and_filters_segments() -> None:
    import types
    import numpy as np

    captured_kwargs: dict = {}

    class _FakeModel:
        def transcribe(self, _audio, **kwargs):
            captured_kwargs.update(kwargs)
            segs = [
                types.SimpleNamespace(
                    text="valid lyric line",
                    no_speech_prob=0.72,
                    compression_ratio=2.5,
                    avg_logprob=-1.05,
                ),
                types.SimpleNamespace(
                    text="谢谢观看",
                    no_speech_prob=0.1,
                    compression_ratio=1.2,
                    avg_logprob=-0.2,
                ),
                types.SimpleNamespace(
                    text="too silent",
                    no_speech_prob=0.95,
                    compression_ratio=1.2,
                    avg_logprob=-0.2,
                ),
                types.SimpleNamespace(
                    text="too uncertain",
                    no_speech_prob=0.1,
                    compression_ratio=1.2,
                    avg_logprob=-1.5,
                ),
            ]
            return iter(segs), None

    transcriber = VocalTranscriber()
    transcriber._model = _FakeModel()
    out = transcriber._transcribe_array(np.zeros(16000, dtype=np.float32), beam_size=1)

    assert captured_kwargs["vad_filter"] is False
    assert captured_kwargs["no_speech_threshold"] == 0.90
    assert captured_kwargs["log_prob_threshold"] == -1.3
    assert captured_kwargs["compression_ratio_threshold"] == 2.8
    assert out == "valid lyric line"
