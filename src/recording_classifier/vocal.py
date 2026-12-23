"""Vocal modality probing, speech-to-lyric transcription, and lyric similarity."""

from __future__ import annotations

import ctypes
import importlib.util
import logging
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
from pypinyin import Style, lazy_pinyin
from sklearn.feature_extraction.text import TfidfVectorizer

from recording_classifier.config import VocalConfig

logger = logging.getLogger(__name__)

# Common boilerplate phrases emitted by ASR models on music or silence.
HALLUCINATION_PATTERNS: tuple[str, ...] = (
    "字幕",
    "谢谢观看",
    "感谢观看",
    "感谢收看",
    "订阅",
    "点赞",
    "转发",
    "amara.org",
    "subtitles by",
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "ご視聴ありがとう",
    "チャンネル登録",
    "gracias por ver",
    "suscríbete",
    "obrigado por assistir",
    "inscreva-se",
    "vielen dank fürs zuschauen",
    "abonniere",
    "merci d'avoir regardé",
    "abonnez-vous",
    "спасибо за просмотр",
    "подписывайтесь",
    "시청해 주셔서 감사합니다",
    "구독과 좋아요",
    "terima kasih sudah menonton",
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_KANA_HANGUL_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]")
_NON_ALNUM_SPACE_RE = re.compile(r"[^\w\s]+", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")

_CUDA_COMPUTE_PREFERENCE: tuple[str, ...] = (
    "int8_float16",
    "float16",
    "int8_float32",
    "int8",
    "float32",
)
_CPU_COMPUTE_PREFERENCE: tuple[str, ...] = ("int8", "int8_float32", "float32")


@dataclass(slots=True)
class VocalResult:
    is_vocal: bool
    modality_score: float
    raw_transcript: str
    normalized_lyrics: str


def is_hallucination(text: str) -> bool:
    """Return True if a transcript segment looks like common ASR boilerplate."""
    cleaned = text.strip().lower()
    if not cleaned:
        return True
    return any(pat in cleaned for pat in HALLUCINATION_PATTERNS)


def _katakana_to_hiragana(text: str) -> str:
    chars: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            chars.append(chr(code - 0x60))
        else:
            chars.append(ch)
    return "".join(chars)


_LATIN_LIGATURES = str.maketrans(
    {"œ": "oe", "Œ": "OE", "æ": "ae", "Æ": "AE", "ß": "ss"}
)


def _fold_latin_diacritics(text: str) -> str:
    """Strip combining marks on Latin characters while preserving Kana/Hangul."""
    text = text.translate(_LATIN_LIGATURES)
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if code < 0x0370 or "LATIN" in unicodedata.name(ch, ""):
            decomposed = unicodedata.normalize("NFKD", ch)
            out.append(
                "".join(c for c in decomposed if unicodedata.category(c) != "Mn")
            )
        else:
            out.append(ch)
    return "".join(out)


def normalize_lyrics(text: str) -> str:
    """Normalize multilingual lyrics for robust fuzzy matching.

    - Folds Katakana to Hiragana so script variants match identically.
    - Converts CJK Unified Ideographs into space-separated toneless pinyin so
      homophone recognition errors map to identical tokens.
    - Splits Hiragana, remaining Katakana, and Hangul syllables into individual
      space-separated tokens.
    - Folds Latin diacritics (e.g. accented vowels in ES/PT/FR/DE).
    - Lowercases Latin/numeric tokens, strips punctuation, collapses whitespace.
    """
    if not text:
        return ""

    converted = _katakana_to_hiragana(text)

    def _cjk_to_pinyin(match: re.Match[str]) -> str:
        syllables = lazy_pinyin(match.group(0), style=Style.NORMAL, errors="ignore")
        return " " + " ".join(s for s in syllables if s) + " "

    converted = _CJK_RE.sub(_cjk_to_pinyin, converted)
    converted = _KANA_HANGUL_RE.sub(lambda m: f" {m.group(0)} ", converted)
    converted = _fold_latin_diacritics(converted)
    converted = converted.lower()
    converted = _NON_ALNUM_SPACE_RE.sub(" ", converted)
    converted = converted.replace("_", " ")
    converted = _WHITESPACE_RE.sub(" ", converted).strip()
    return converted


def count_lyric_units(normalized_text: str) -> int:
    """Count normalized syllable/word tokens."""
    if not normalized_text:
        return 0
    return len(normalized_text.split())


def count_unique_lyric_units(normalized_text: str) -> int:
    """Count unique normalized syllable/word tokens."""
    if not normalized_text:
        return 0
    return len(set(normalized_text.split()))


_CUDA_LIBS_PRELOADED = False


def _preload_cuda_libs() -> None:
    """Preload pip-installed NVIDIA cuBLAS/cuDNN shared libraries if present."""
    global _CUDA_LIBS_PRELOADED
    if _CUDA_LIBS_PRELOADED:
        return
    _CUDA_LIBS_PRELOADED = True

    for pkg_name in ("nvidia.cublas", "nvidia.cudnn"):
        spec = importlib.util.find_spec(pkg_name)
        if spec is None or not spec.submodule_search_locations:
            continue
        for location in spec.submodule_search_locations:
            lib_dir = Path(location) / "lib"
            if not lib_dir.is_dir():
                continue
            so_files = sorted(
                (p for p in lib_dir.iterdir() if p.is_file() and ".so" in p.name),
                key=lambda p: (
                    0 if ("cublasLt" in p.name or "libcudnn.so" in p.name) else
                    1 if ("libcudnn_ops" in p.name or "libcublas.so" in p.name) else 2,
                    p.name,
                ),
            )
            for so_file in so_files:
                try:
                    ctypes.CDLL(str(so_file), mode=ctypes.RTLD_GLOBAL)
                except OSError:
                    continue


class VocalTranscriber:
    """Lazy-loading local faster-whisper wrapper with automatic GPU/CPU fallback."""

    def __init__(self, cfg: VocalConfig | None = None) -> None:
        self.cfg = cfg or VocalConfig()
        self._model = None
        self._device_used: str | None = None

    def _resolve_candidates(self, ctranslate2_mod) -> list[tuple[str, str]]:
        requested_device = self.cfg.whisper_device
        requested_compute = self.cfg.whisper_compute_type
        candidates: list[tuple[str, str]] = []

        def _append_device_candidates(device: str, preference: tuple[str, ...]) -> None:
            if requested_compute != "auto":
                candidates.append((device, requested_compute))
                return
            supported: set[str] | None = None
            try:
                supported = set(ctranslate2_mod.get_supported_compute_types(device))
            except Exception:
                supported = None
            if supported:
                matched = [ct for ct in preference if ct in supported]
                if matched:
                    candidates.extend((device, ct) for ct in matched)
                    return
            candidates.extend((device, ct) for ct in preference)

        if requested_device == "auto":
            cuda_available = False
            try:
                cuda_available = ctranslate2_mod.get_cuda_device_count() > 0
            except Exception:
                cuda_available = False
            if cuda_available:
                _append_device_candidates("cuda", _CUDA_COMPUTE_PREFERENCE)
            _append_device_candidates("cpu", _CPU_COMPUTE_PREFERENCE)
        elif requested_device == "cuda":
            _append_device_candidates("cuda", _CUDA_COMPUTE_PREFERENCE)
        else:
            _append_device_candidates(requested_device, _CPU_COMPUTE_PREFERENCE)

        return candidates

    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            import ctranslate2
            from faster_whisper import WhisperModel
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError(
                "faster-whisper is not installed. Install with: pip install -e '.[vocal]'"
            ) from exc

        candidates = self._resolve_candidates(ctranslate2)
        if any(dev == "cuda" for dev, _ in candidates):
            _preload_cuda_libs()

        last_err: Exception | None = None
        for device, compute_type in candidates:
            try:
                try:
                    model = WhisperModel(
                        self.cfg.whisper_model,
                        device=device,
                        compute_type=compute_type,
                        local_files_only=True,
                    )
                except TypeError:
                    model = WhisperModel(
                        self.cfg.whisper_model,
                        device=device,
                        compute_type=compute_type,
                    )
                except Exception:
                    if os.environ.get("HF_HUB_OFFLINE") == "1":
                        raise
                    model = WhisperModel(
                        self.cfg.whisper_model,
                        device=device,
                        compute_type=compute_type,
                        local_files_only=False,
                    )
                if device == "cuda":
                    # Warmup check catches missing runtime libs (e.g. libcublas/libcudnn)
                    # before returning a broken CUDA model.
                    warmup = np.zeros(1600, dtype=np.float32)
                    segs, _info = model.transcribe(
                        warmup, vad_filter=False, beam_size=1
                    )
                    next(iter(segs), None)
                self._model = model
                self._device_used = f"{device} ({compute_type})"
                logger.info("Initialized faster-whisper on %s", self._device_used)
                return self._model
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "Failed to initialize faster-whisper on %s (%s): %s",
                    device,
                    compute_type,
                    exc,
                )

        raise RuntimeError(f"Could not initialize faster-whisper model: {last_err}")

    def _transcribe_array(self, y_16k: np.ndarray, beam_size: int) -> str:
        model = self._load_model()
        # Silence trimming and pause compression happen in preprocessing, so
        # disable speech-trained VAD that can discard melodic singing.
        segments, _info = model.transcribe(
            y_16k,
            vad_filter=False,
            condition_on_previous_text=False,
            beam_size=beam_size,
            no_speech_threshold=0.90,
            log_prob_threshold=-1.3,
            compression_ratio_threshold=2.8,
        )
        kept: list[str] = []
        for seg in segments:
            text = (seg.text or "").strip()
            if not text:
                continue
            if is_hallucination(text):
                continue
            if getattr(seg, "no_speech_prob", 0.0) > 0.88:
                continue
            if getattr(seg, "compression_ratio", 0.0) > 2.8:
                continue
            if getattr(seg, "avg_logprob", 0.0) < -1.2:
                continue
            kept.append(text)
        return " ".join(kept).strip()

    @staticmethod
    def _build_probe_audio(y_16k: np.ndarray, probe_sec: float) -> tuple[np.ndarray, float]:
        sr = 16000
        total_samples = len(y_16k)
        total_sec = float(total_samples) / float(sr)
        if total_sec <= probe_sec:
            return y_16k, total_sec

        # Sample two evenly spaced windows (~28% and ~68%) to avoid single interludes.
        win_samples = max(1, int(round((probe_sec * 0.5) * sr)))
        c1 = int(round(0.28 * total_samples))
        c2 = int(round(0.68 * total_samples))
        s1 = max(0, min(total_samples - win_samples, c1 - win_samples // 2))
        s2 = max(0, min(total_samples - win_samples, c2 - win_samples // 2))
        if s2 < s1 + win_samples:
            s2 = min(total_samples - win_samples, s1 + win_samples)
        probe_audio = np.concatenate([y_16k[s1 : s1 + win_samples], y_16k[s2 : s2 + win_samples]])
        return probe_audio, float(len(probe_audio)) / float(sr)

    def probe_and_transcribe(
        self, y_active: np.ndarray, sr: int, mode: str = "auto"
    ) -> VocalResult:
        """Probe whether audio contains singing/lyrics and transcribe if vocal."""
        if mode == "instrumental":
            return VocalResult(
                is_vocal=False,
                modality_score=0.0,
                raw_transcript="",
                normalized_lyrics="",
            )

        y_active = np.asarray(y_active, dtype=np.float32).reshape(-1)
        if y_active.size == 0:
            return VocalResult(
                is_vocal=False,
                modality_score=0.0,
                raw_transcript="",
                normalized_lyrics="",
            )

        if sr != 16000:
            y_16k = librosa.resample(y_active, orig_sr=sr, target_sr=16000).astype(
                np.float32, copy=False
            )
        else:
            y_16k = y_active

        total_sec = float(len(y_16k)) / 16000.0
        probe_sec = float(self.cfg.vocal_probe_sec)

        if mode == "vocal":
            raw = self._transcribe_array(y_16k, beam_size=3)
            norm = normalize_lyrics(raw)
            units = count_lyric_units(norm)
            upm = (units / max(total_sec, 1e-6)) * 60.0
            return VocalResult(
                is_vocal=True,
                modality_score=float(upm),
                raw_transcript=raw,
                normalized_lyrics=norm,
            )

        # mode == "auto": probe two evenly placed windows first
        probe_audio, probe_dur = self._build_probe_audio(y_16k, probe_sec)
        probe_raw = self._transcribe_array(probe_audio, beam_size=1)
        probe_norm = normalize_lyrics(probe_raw)
        probe_units = count_lyric_units(probe_norm)
        probe_unique = count_unique_lyric_units(probe_norm)
        units_per_min = (probe_units / max(probe_dur, 1e-6)) * 60.0
        min_unique = max(
            4, int(self.cfg.vocal_min_unique_units * min(1.0, probe_dur / 35.0))
        )

        if (
            units_per_min < self.cfg.vocal_min_units_per_min
            or probe_unique < min_unique
        ):
            return VocalResult(
                is_vocal=False,
                modality_score=float(units_per_min),
                raw_transcript="",
                normalized_lyrics="",
            )

        if total_sec <= probe_sec:
            return VocalResult(
                is_vocal=True,
                modality_score=float(units_per_min),
                raw_transcript=probe_raw,
                normalized_lyrics=probe_norm,
            )

        full_raw = self._transcribe_array(y_16k, beam_size=3)
        full_norm = normalize_lyrics(full_raw)
        full_units = count_lyric_units(full_norm)
        full_upm = (full_units / max(total_sec, 1e-6)) * 60.0
        return VocalResult(
            is_vocal=True,
            modality_score=float(full_upm),
            raw_transcript=full_raw,
            normalized_lyrics=full_norm,
        )


def _token_ngrams(tokens: list[str], n: int = 2) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


def build_vocal_similarity_edges(
    normalized_lyrics_list: list[str],
    threshold: float = 0.32,
) -> list[tuple[int, int, float]]:
    """Compute pairwise lyric similarity combining TF-IDF n-grams and bigram overlap."""
    n = len(normalized_lyrics_list)
    if n <= 1:
        return []

    non_empty = [i for i, txt in enumerate(normalized_lyrics_list) if txt.strip()]
    if len(non_empty) <= 1:
        return []

    texts = [normalized_lyrics_list[i] for i in non_empty]
    vectorizer = TfidfVectorizer(
        analyzer="word",
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 3),
        sublinear_tf=True,
    )
    tfidf = vectorizer.fit_transform(texts)
    cos_mat = (tfidf @ tfidf.T).toarray()

    bigrams = [_token_ngrams(t.split(), n=2) for t in texts]
    edges: list[tuple[int, int, float]] = []
    pre_thresh = threshold * 0.6

    m = len(non_empty)
    for a in range(m):
        for b in range(a + 1, m):
            cos_sim = float(cos_mat[a, b])
            if cos_sim < pre_thresh:
                continue
            bg_a, bg_b = bigrams[a], bigrams[b]
            denom = min(len(bg_a), len(bg_b)) + 5.0
            overlap = float(len(bg_a & bg_b)) / denom if denom > 0 else 0.0
            blended = 0.65 * cos_sim + 0.35 * overlap
            if blended >= threshold:
                edges.append((non_empty[a], non_empty[b], blended))

    edges.sort(key=lambda e: e[2], reverse=True)
    return edges
