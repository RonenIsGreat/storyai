"""Qwen3-TTS synthesis, expressive reference caching, and WAV assembly."""

from __future__ import annotations

import gc
import hashlib
import inspect
import io
import json
import logging
import math
import re
import warnings
import wave
from array import array
from pathlib import Path
from typing import Any, Dict, List, Optional

from storyai.emotions import (
    EMOTION_DIRECTIONS,
    REFERENCE_TEXT,
    normalize_emotion,
    to_intensity,
)
from storyai.progress import log_event
from storyai.state import RunState, atomic_write
from storyai.voices import TtsEngine

__all__ = [
    "SAMPLE_RATE",
    "PAUSE_MS",
    "SCENE_PAUSE_MS",
    "make_silence_frames",
    "Qwen3TtsEngine",
]

#: Canonical output sample rate (Hz).
SAMPLE_RATE = 24000

#: Silence inserted between consecutive segments (milliseconds).
PAUSE_MS = 300

#: Longer silence inserted before a scene-break segment (milliseconds).
SCENE_PAUSE_MS = 900

#: Silence before a new paragraph within a scene (milliseconds); emotion
#: pauses shorten it in heated exchanges and lengthen it after sad lines.
PARAGRAPH_PAUSE_MS = 550

#: The Qwen3-TTS VoiceDesign checkpoint (designs reference clips).
QWEN_VOICEDESIGN_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"

#: The Qwen3-TTS Base checkpoint (clones a voice from a reference clip).
QWEN_BASE_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

#: Transcript paired with every dynamically designed expressive reference clip.
QWEN_REFERENCE_TEXT = REFERENCE_TEXT
QWEN_VOICE_DESIGN_CACHE_VERSION = 3
#: Version of the emotion voice bank recipe (bump to rebuild emotion clips).
EMOTION_BANK_VERSION = 1

#: Shorter pause before lines in fast, heated moments; longer after sad ones.
_FAST_EMOTIONS = {"angry", "excited", "scared", "shout", "tense"}
_FAST_PAUSE_MS = 180
_SLOW_PAUSE_MS = 550
#: Speaking rate used by the duration sanity check (words per second).
_WORDS_PER_SECOND = 2.6


def _cache_fingerprint(value: Any) -> str:
    """Return a stable digest for the inputs that determine a cached WAV."""
    payload = json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _cache_matches(audio_path: Path, fingerprint: str) -> bool:
    """Whether *audio_path* has a non-empty WAV and matching cache record."""
    if not audio_path.is_file() or audio_path.stat().st_size == 0:
        return False
    record = audio_path.with_name(audio_path.name + ".cache.json")
    try:
        cached = json.loads(record.read_text(encoding="utf-8"))
        return cached.get("fingerprint") == fingerprint
    except (OSError, json.JSONDecodeError, AttributeError):
        return False


def _write_cache_record(audio_path: Path, fingerprint: str) -> None:
    """Record the inputs used to produce *audio_path* after synthesis."""
    record = audio_path.with_name(audio_path.name + ".cache.json")
    atomic_write(record, json.dumps({"fingerprint": fingerprint}) + "\n")


def _segment_fingerprint(engine: str, segment: dict, voices: Dict[str, dict]) -> str:
    speaker = segment["speaker"]
    payload = {
        "engine": engine,
        "text": segment["text"],
        "speaker": speaker,
        "voice": voices.get(speaker),
    }
    emotion = normalize_emotion(segment.get("emotion"))
    if emotion != "neutral":
        payload["emotion"] = emotion
        payload["intensity"] = to_intensity(segment.get("intensity"))
    if engine == "Qwen3TtsEngine":
        payload["voice_design_version"] = QWEN_VOICE_DESIGN_CACHE_VERSION
        if emotion != "neutral":
            payload["emotion_bank_version"] = EMOTION_BANK_VERSION
    return _cache_fingerprint(payload)


def _accepts_intensity(method: Any) -> bool:
    try:
        return "intensity" in inspect.signature(method).parameters
    except (TypeError, ValueError):
        return False


def _pause_before(previous: Optional[dict], segment: dict, base_ms: int) -> int:
    """Pause before *segment*: shorter in heated exchanges, longer after sad lines."""
    if previous is not None and normalize_emotion(previous.get("emotion")) == "sad":
        return max(base_ms, _SLOW_PAUSE_MS)
    if normalize_emotion(segment.get("emotion")) in _FAST_EMOTIONS and (
        previous is None or normalize_emotion(previous.get("emotion")) in _FAST_EMOTIONS
    ):
        return min(base_ms, _FAST_PAUSE_MS)
    return base_ms


def _apply_gain(frames: bytes, db: float) -> bytes:
    """Scale 16-bit PCM *frames* by *db* decibels, clipping at full scale."""
    if not db or not frames:
        return frames
    factor = 10 ** (db / 20.0)
    samples = array("h")
    samples.frombytes(frames)
    for index, value in enumerate(samples):
        samples[index] = max(-32768, min(32767, int(round(value * factor))))
    return samples.tobytes()


def _segment_gain_db(engine: Any, segment: dict) -> float:
    """Volume change for a whispered or shouted line (``tts.*_gain_db``)."""
    emotion = normalize_emotion(segment.get("emotion"))
    if emotion == "whisper":
        return float(engine._setting("whisper_gain_db", -4.0))
    if emotion == "shout":
        return float(engine._setting("shout_gain_db", 3.0))
    return 0.0


def _cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def _to_floats(vector: Any) -> List[float]:
    """Flatten a tensor / array / list speaker embedding to plain floats."""
    for attr in ("detach", "cpu", "float"):
        method = getattr(vector, attr, None)
        if callable(method):
            try:
                vector = method()
            except TypeError:
                pass
    tolist = getattr(vector, "tolist", None)
    if callable(tolist):
        vector = tolist()
    flat: List[float] = []

    def walk(value: Any) -> None:
        if isinstance(value, (list, tuple)):
            for item in value:
                walk(item)
        else:
            flat.append(float(value))

    walk(vector)
    return flat


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.casefold()).strip("-") or "voice"


class _PadTokenNoticeFilter(logging.Filter):
    """Hide Transformers' repeated informational pad-token notice."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not record.getMessage().startswith(
            "Setting `pad_token_id` to `eos_token_id`:"
        )


_PAD_TOKEN_NOTICE_FILTER = _PadTokenNoticeFilter()


def _suppress_pad_token_notice() -> None:
    logger = logging.getLogger("transformers.generation.utils")
    if _PAD_TOKEN_NOTICE_FILTER not in logger.filters:
        logger.addFilter(_PAD_TOKEN_NOTICE_FILTER)


def _report_progress(engine: Any, detail: str) -> None:
    reporter = getattr(engine, "_progress_reporter", None)
    if reporter is not None:
        reporter.set_detail(detail)


def _chapter_fingerprint(engine: str, script: dict, voices: Dict[str, dict]) -> str:
    payload = {"engine": engine, "script": script, "voices": voices}
    if engine == "Qwen3TtsEngine":
        payload["voice_design_version"] = QWEN_VOICE_DESIGN_CACHE_VERSION
    return _cache_fingerprint(payload)


def _synthesize_cached_segment(
    engine: TtsEngine,
    segment: dict,
    voices: Dict[str, dict],
    seg_path: Path,
) -> None:
    fingerprint = _segment_fingerprint(type(engine).__name__, segment, voices)
    if not _cache_matches(seg_path, fingerprint):
        # Existing audio without matching metadata came from an older run,
        # text, speaker assignment, or voice mapping. Force regeneration.
        seg_path.unlink(missing_ok=True)
        reporter = getattr(engine, "_progress_reporter", None)
        units = max(len(segment["text"]), 1)
        if reporter is not None:
            reporter.begin_work_unit(units)
        synthesize_segment = getattr(engine, "synthesize_segment", None)
        if callable(synthesize_segment):
            extra = (
                {"intensity": to_intensity(segment.get("intensity"))}
                if _accepts_intensity(synthesize_segment)
                else {}
            )
            synthesize_segment(
                segment["text"],
                segment["speaker"],
                seg_path,
                normalize_emotion(segment.get("emotion")),
                **extra,
            )
        else:
            engine.synthesize(segment["text"], segment["speaker"], seg_path)
        _write_cache_record(seg_path, fingerprint)
        if reporter is not None:
            reporter.finish_work_unit()


def _pending_segment_units(
    engine_name: str,
    segments: List[dict],
    voices: Dict[str, dict],
    seg_dir: Path,
) -> int:
    """Count text characters in segments that will need fresh synthesis."""
    pending = 0
    for index, segment in enumerate(segments, start=1):
        seg_path = seg_dir / f"seg_{index:02d}.wav"
        fingerprint = _segment_fingerprint(engine_name, segment, voices)
        if not _cache_matches(seg_path, fingerprint):
            pending += max(len(segment["text"]), 1)
    return pending


def make_silence_frames(ms: int, rate: int = SAMPLE_RATE) -> bytes:
    """Return *ms* milliseconds of silence as zero int16 PCM at *rate* Hz."""
    return b"\x00\x00" * (rate * ms // 1000)


def _samples_to_pcm16(samples: List[float]) -> bytes:
    """Convert float samples (assumed in [-1, 1]) to little-endian int16 PCM."""
    pcm = array("h")
    for sample in samples:
        value = min(1.0, max(-1.0, sample))
        pcm.append(int(round(value * 32767)))
    return pcm.tobytes()


def _resample(samples: List[float], src_rate: int, dst_rate: int) -> List[float]:
    """Linearly resample *samples* from *src_rate* Hz to *dst_rate* Hz.

    Simple linear interpolation between neighbouring source samples; used
    to normalize model output to :data:`SAMPLE_RATE`. Returns the samples
    unchanged (as a list) when the rates already match. The output length
    is ``round(len(samples) * dst_rate / src_rate)`` so the audio duration
    is preserved; the final output sample clamps to the last source sample.
    """
    if src_rate == dst_rate:
        return list(samples)
    n = len(samples)
    if n == 0:
        return []
    ratio = src_rate / dst_rate
    out_len = max(1, int(round(n * dst_rate / src_rate)))
    last = n - 1
    out: List[float] = []
    for j in range(out_len):
        pos = j * ratio
        if pos >= last:
            out.append(samples[last])
            continue
        lo = int(pos)
        hi = min(lo + 1, last)
        frac = pos - lo
        out.append(samples[lo] * (1.0 - frac) + samples[hi] * frac)
    return out


def _write_wav(path: Path, frames: bytes) -> None:
    """Write mono int16 *frames* as a WAV file at *path* (atomic)."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(frames)
    atomic_write(path, buffer.getvalue())


class Qwen3TtsEngine(TtsEngine):
    """Qwen3-TTS with a neutral identity clip and an emotion bank per character.

    One neutral identity clip is designed lazily per character and cached
    under the series dir (default ``output/series/voices/``). Qwen's Base
    clone model has no emotion instruction, but it copies the delivery of
    its reference clip, so the engine also keeps an **emotion voice bank**:
    for each character and palette emotion, VoiceDesign renders a few
    candidate clips (the character's description plus the emotion
    direction) and the candidate whose speaker embedding is closest to the
    neutral clip is kept, if it passes ``identity_threshold``. Otherwise
    that emotion falls back to the neutral clip (recorded, so it isn't
    retried every run). Each line is then cloned from the clip for its
    speaker and emotion. Clips live under
    ``voices/<character-slug>/<emotion>.wav``.
    ``voices`` is the cast mapping
    from ``storyai.voices.cast_voices`` (``{name: {"qwen3_voice",
    "description"}}``); it may be passed
    at construction or is set by :meth:`synthesize_chapter` before the
    segment loop. ``model`` (Base) and ``voice_model`` (VoiceDesign) are
    injectable stand-ins for tests (``None`` = lazy-load the real
    models). Model output is resampled to :data:`SAMPLE_RATE`; the
    ``qwen_tts`` import is lazy (see :meth:`_load_models`).
    """

    def __init__(
        self,
        config,
        voices: Optional[Dict[str, dict]] = None,
        model: Any = None,
        voice_model: Any = None,
    ):
        self.config = config
        self._voices: Dict[str, dict] = dict(voices) if voices else {}
        self._model = model
        self._voice_model = voice_model
        self._series_dir: Optional[Path] = None
        self._progress_reporter: Optional[Any] = None
        self._voice_position: Dict[str, int] = {}
        self._voice_total = 0
        self._clone_prompts: Dict[str, Any] = {}
        self._embeddings: Dict[str, List[float]] = {}

    def set_progress_reporter(self, reporter: Any) -> None:
        self._progress_reporter = reporter

    def close(self) -> None:
        """Release both Qwen models and free their GPU memory."""
        if self._model is None and self._voice_model is None:
            return
        self._model = None
        self._voice_model = None
        self._clone_prompts = {}
        gc.collect()
        try:
            import torch
        except ImportError:
            return
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load_models(self) -> None:
        """Load the Qwen3-TTS models once (lazy imports; CUDA when available).

        Loads the VoiceDesign model (reference-clip design) and the Base
        model (line synthesis), each only when not already injected or
        loaded. Raises a clear :class:`RuntimeError` if the ``qwen-tts``
        package is missing.
        """
        if self._model is None or self._voice_model is None:
            try:
                from qwen_tts import Qwen3TTSModel
            except ImportError as exc:
                raise RuntimeError(
                    "qwen-tts is not installed; install it with: "
                    "pip install qwen-tts"
                ) from exc
            _suppress_pad_token_notice()
            import torch
            # ``device_map="auto"`` leaves the weights on the meta device
            # when no usable GPU is available (or VRAM is insufficient),
            # and the first inference call then crashes with "Tensor.item()
            # cannot be called on meta tensors". Load onto an explicitly
            # available device instead: CUDA when present, else CPU.
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                warnings.warn(
                    "Qwen3-TTS is using CPU because this PyTorch install "
                    "cannot access CUDA. On an NVIDIA GPU system, install "
                    "the CUDA build with `python -m pip install "
                    "--force-reinstall torch --index-url "
                    "https://download.pytorch.org/whl/cu128` and verify "
                    "`torch.cuda.is_available()` is True.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            if self._voice_model is None:
                _report_progress(self, "Loading Qwen3-TTS VoiceDesign model…")
                self._voice_model = Qwen3TTSModel.from_pretrained(
                    QWEN_VOICEDESIGN_MODEL_ID,
                    device_map=device,
                    dtype=torch.bfloat16,
                )
            if self._model is None:
                _report_progress(self, "Loading Qwen3-TTS speech model…")
                self._model = Qwen3TTSModel.from_pretrained(
                    QWEN_BASE_MODEL_ID,
                    device_map=device,
                    dtype=torch.bfloat16,
                )

    def _ensure_reference_clip(
        self, entry: dict, voice_ref: str, emotion: str = "neutral"
    ) -> Path:
        """Return the one stable identity reference clip for this character.

        The clip lives at the entry's ``qwen3_voice`` path under the
        series dir (``self._series_dir`` when set by
        :meth:`synthesize_chapter`, else the default ``output/series``).
        ``emotion`` is accepted for compatibility but intentionally does not
        affect the reference: changing the clone reference per emotion caused
        audible character-identity drift. If the identity clip is missing or
        stale, VoiceDesign creates it from the stable voice persona and caches
        it atomically.
        """
        series_dir = self._series_dir if self._series_dir is not None else Path("output") / "series"
        base_clip = series_dir / entry["qwen3_voice"]
        clip = base_clip
        fingerprint = _cache_fingerprint(
            {
                "voice_ref": voice_ref,
                "description": entry.get("description", ""),
                "reference_text": QWEN_REFERENCE_TEXT,
                "voice_identity_version": QWEN_VOICE_DESIGN_CACHE_VERSION,
            }
        )
        if _cache_matches(clip, fingerprint):
            return clip
        position = self._voice_position.get(voice_ref)
        voice_count = f" ({position}/{self._voice_total})" if position else ""
        _report_progress(self, f"Preparing voice for {voice_ref}{voice_count}…")
        self._load_models()
        _report_progress(self, f"Designing reference voice for {voice_ref}{voice_count}…")
        wavs, sr = self._voice_model.generate_voice_design(
            text=QWEN_REFERENCE_TEXT,
            language="English",
            instruct=(
                f"{entry['description']}. "
                "Use a natural, conversational baseline delivery. This is the "
                "character's stable voice identity reference, not a dramatic "
                "performance. Preserve the specified accent, pitch, and vocal "
                "texture without exaggerated emotion."
            ),
        )
        samples = [float(sample) for sample in wavs[0]]
        if sr != SAMPLE_RATE:
            samples = _resample(samples, sr, SAMPLE_RATE)
        _write_wav(clip, _samples_to_pcm16(samples))
        _write_cache_record(clip, fingerprint)
        return clip

    def synthesize(self, text: str, voice_ref: str, out_path: Path) -> None:
        """Synthesize *text* with the voice named by *voice_ref* to *out_path*.

        Clip cache: if *out_path* exists and is non-empty, return without
        calling the model. *voice_ref* must be a key of the voices mapping
        (a character name or ``"narrator"``); unknown refs raise
        :class:`ValueError` listing the known refs. The line is cloned by
        the Base model against the character's designed reference clip
        (see :meth:`_ensure_reference_clip`) and resampled to
        :data:`SAMPLE_RATE`.
        """
        self.synthesize_segment(text, voice_ref, out_path, "neutral")

    # ------------------------------------------------------------------
    # Emotion voice bank
    # ------------------------------------------------------------------

    def _setting(self, name: str, default: Any) -> Any:
        value = getattr(self.config, name, default)
        return default if value is None or type(value).__name__ == "Mock" else value

    def _series_root(self) -> Path:
        return self._series_dir if self._series_dir is not None else Path("output") / "series"

    def _embedding(self, audio: Any, key: Optional[str] = None) -> Optional[List[float]]:
        """Speaker embedding from Qwen's own speaker encoder, or ``None``."""
        if key is not None and key in self._embeddings:
            return self._embeddings[key]
        create = getattr(self._model, "create_voice_clone_prompt", None)
        if not callable(create):
            return None
        try:
            items = create(ref_audio=audio, x_vector_only_mode=True)
            item = items[0] if isinstance(items, (list, tuple)) else items
            vector = _to_floats(getattr(item, "ref_spk_embedding"))
        except Exception:  # noqa: BLE001 - optional capability; fall back to neutral
            return None
        if not vector:
            return None
        if key is not None:
            self._embeddings[key] = vector
        return vector

    def _emotion_clip(self, entry: dict, voice_ref: str, emotion: str) -> tuple[Path, str]:
        """(clip, transcript) to clone *emotion* lines from for this character."""
        neutral = self._ensure_reference_clip(entry, voice_ref)
        emotion = normalize_emotion(emotion)
        palette = tuple(self._setting("tts_emotions", tuple(EMOTION_DIRECTIONS)))
        if emotion == "neutral" or emotion not in EMOTION_DIRECTIONS or emotion not in palette:
            return neutral, QWEN_REFERENCE_TEXT
        direction, line = EMOTION_DIRECTIONS[emotion]
        candidates = int(self._setting("candidates_per_emotion", 4))
        threshold = float(self._setting("identity_threshold", 0.70))
        bank = self._series_root() / "voices" / _slug(voice_ref)
        clip = bank / f"{emotion}.wav"
        fallback = bank / f"{emotion}.fallback.json"
        fingerprint = _cache_fingerprint(
            {
                "voice_ref": voice_ref,
                "description": entry.get("description", ""),
                "emotion": emotion,
                "direction": direction,
                "line": line,
                "candidates": candidates,
                "threshold": threshold,
                "bank_version": EMOTION_BANK_VERSION,
                "voice_identity_version": QWEN_VOICE_DESIGN_CACHE_VERSION,
            }
        )
        if _cache_matches(clip, fingerprint):
            return clip, line
        try:
            if json.loads(fallback.read_text(encoding="utf-8")).get("fingerprint") == fingerprint:
                return neutral, QWEN_REFERENCE_TEXT
        except (OSError, json.JSONDecodeError, AttributeError):
            pass

        self._load_models()
        _report_progress(self, f"Building {emotion} voice for {voice_ref}…")
        reference = self._embedding(str(neutral), key=str(neutral))
        best: Optional[tuple[float, List[float], int]] = None
        if reference is not None:
            for _ in range(candidates):
                wavs, sr = self._voice_model.generate_voice_design(
                    text=line,
                    language="English",
                    instruct=(
                        f"{entry['description']}. Performance: {direction}. "
                        "Keep exactly the same voice identity as this character's "
                        "normal speaking voice: same gender, age, accent, pitch "
                        "range and vocal texture."
                    ),
                )
                samples = [float(sample) for sample in wavs[0]]
                vector = self._embedding((wavs[0], sr))
                if vector is None:
                    continue
                score = _cosine(reference, vector)
                if best is None or score > best[0]:
                    if sr != SAMPLE_RATE:
                        samples = _resample(samples, sr, SAMPLE_RATE)
                    best = (score, samples, sr)
        if best is None or best[0] < threshold:
            log_event(
                self._series_root().parent,
                "emotion_fallback",
                f"voice={voice_ref} emotion={emotion} uses the neutral clip "
                f"(best similarity {'none' if best is None else round(best[0], 3)}, "
                f"threshold {threshold})",
            )
            atomic_write(
                fallback,
                json.dumps(
                    {
                        "fingerprint": fingerprint,
                        "best_similarity": None if best is None else round(best[0], 4),
                        "threshold": threshold,
                    }
                )
                + "\n",
            )
            return neutral, QWEN_REFERENCE_TEXT
        _write_wav(clip, _samples_to_pcm16(best[1]))
        _write_cache_record(clip, fingerprint)
        return clip, line

    def _clone(self, text: str, clip: Path, ref_text: str) -> tuple[List[float], int]:
        """Clone *text* from *clip*, reusing the clip's prepared clone prompt."""
        create = getattr(self._model, "create_voice_clone_prompt", None)
        prompt = None
        if callable(create):
            key = f"{clip}|{ref_text}"
            prompt = self._clone_prompts.get(key)
            if prompt is None:
                try:
                    prompt = create(ref_audio=str(clip), ref_text=ref_text)
                except Exception:  # noqa: BLE001 - fall back to per-call reference
                    prompt = None
                if prompt is not None:
                    self._clone_prompts[key] = prompt
        if prompt is not None:
            wavs, sr = self._model.generate_voice_clone(
                text=text, language="English", voice_clone_prompt=prompt
            )
        else:
            wavs, sr = self._model.generate_voice_clone(
                text=text,
                language="English",
                ref_audio=str(clip),
                ref_text=ref_text,
            )
        samples = [float(sample) for sample in wavs[0]]
        if sr != SAMPLE_RATE:
            samples = _resample(samples, sr, SAMPLE_RATE)
        return samples, SAMPLE_RATE

    @staticmethod
    def _duration_ok(text: str, samples: List[float]) -> bool:
        """Catch garbled or cut-off output: audio far longer/shorter than the text."""
        words = max(1, len(text.split()))
        expected = max(1.0, words / _WORDS_PER_SECOND)
        actual = len(samples) / SAMPLE_RATE
        return expected * 0.25 <= actual <= expected * 3 + 3

    def synthesize_segment(
        self,
        text: str,
        voice_ref: str,
        out_path: Path,
        emotion: str = "neutral",
        intensity: str = "high",
    ) -> None:
        """Synthesize a line in its speaker's voice and emotion.

        The line is cloned from the character's clip for *emotion* (see
        :meth:`_emotion_clip`); low-intensity lines use the neutral clip when
        ``tts.low_intensity`` is ``neutral``. If the result's length is far
        off what the text needs, it is regenerated once from the neutral clip.
        """
        out_path = Path(out_path)
        if out_path.exists() and out_path.stat().st_size > 0:
            return
        entry = self._voices.get(voice_ref)
        if entry is None:
            known = ", ".join(sorted(self._voices)) or "(none set)"
            raise ValueError(f"unknown voice_ref {voice_ref!r}; known refs: {known}")
        emotion = normalize_emotion(emotion)
        if to_intensity(intensity) == "low" and self._setting("low_intensity", "emotion") == "neutral":
            emotion = "neutral"
        clip, ref_text = self._emotion_clip(entry, voice_ref, emotion)
        self._load_models()
        samples, _ = self._clone(text, clip, ref_text)
        if not self._duration_ok(text, samples):
            neutral = self._ensure_reference_clip(entry, voice_ref)
            retry, _ = self._clone(text, neutral, QWEN_REFERENCE_TEXT)
            kept = self._duration_ok(text, retry) or clip == neutral
            if kept:
                samples = retry
            book, chapter = getattr(self, "_current_chapter", (None, None))
            log_event(
                self._series_root().parent,
                "audio_regenerated",
                f"voice={voice_ref} emotion={emotion} length looked wrong; "
                f"{'used' if kept else 'kept the first take over'} the neutral retake: "
                f"{text[:60]!r}",
                book=book,
                chapter=chapter,
            )
        _write_wav(out_path, _samples_to_pcm16(samples))

    def preview_voices(self, voices: Dict[str, dict], out_dir: Path, series_dir: Path) -> List[Path]:
        """One WAV per character: its clip for every palette emotion, in order."""
        self._series_dir = Path(series_dir)
        self._voices = dict(voices)
        out_dir = Path(out_dir)
        written: List[Path] = []
        palette = tuple(self._setting("tts_emotions", tuple(EMOTION_DIRECTIONS)))
        for voice_ref, entry in voices.items():
            frames: List[bytes] = []
            for emotion in palette:
                clip, _ = self._emotion_clip(entry, voice_ref, emotion)
                with wave.open(str(clip), "rb") as wav:
                    frames.append(wav.readframes(wav.getnframes()))
                frames.append(make_silence_frames(600))
            path = out_dir / f"{_slug(voice_ref)}.wav"
            _write_wav(path, b"".join(frames))
            written.append(path)
        return written

    def synthesize_chapter(
        self,
        script: dict,
        voices: Dict[str, dict],
        out_path: Path,
        book: int,
        chapter: int,
        state: RunState,
        pause_ms: int = PAUSE_MS,
        scene_pause_ms: int = SCENE_PAUSE_MS,
    ) -> Path:
        """Synthesize every segment of *script* and concatenate to *out_path*.

        Runs the ``("audio", book, chapter, "synth")`` step. A completed
        raw WAV is reused only when its cache fingerprint matches the
        current script and voice mapping. Otherwise each segment is checked
        against its own text/speaker/voice fingerprint and stale clips are
        regenerated before the chapter WAV is rebuilt.
        Segment clips are stored at ``<out_path.parent>/chapter_NN/seg_KK.wav``
        (1-based), and the segment WAVs are
        concatenated with the stdlib ``wave`` module into *out_path* (the
        canonical raw WAV from ``state.step_path``). A :data:`PAUSE_MS`
        silence is inserted between consecutive segments; the pause before
        a segment flagged ``scene_break`` is the longer
        :data:`SCENE_PAUSE_MS` (the longer pause marks scene transitions;
        the first segment gets no leading pause), and before a
        ``paragraph_break`` it is :data:`PARAGRAPH_PAUSE_MS`. With
        ``tts.emotion_pauses`` non-scene pauses shorten in heated exchanges
        and lengthen after sad lines. Whispered and shouted lines get the
        ``tts.whisper_gain_db`` / ``shout_gain_db`` volume change. Sets ``self._series_dir``
        to ``Path(state.root) / "series"`` and ``self._voices`` to *voices*
        before the segment loop and records the step as done.
        """
        out_path = Path(out_path)
        self._series_dir = Path(state.root) / "series"
        self._voices = dict(voices)
        self._current_chapter = (book, chapter)
        segments = script["segments"]
        speakers = list(dict.fromkeys(segment["speaker"] for segment in segments))
        self._voice_position = {speaker: index for index, speaker in enumerate(speakers, 1)}
        self._voice_total = len(speakers)
        chapter_fingerprint = _chapter_fingerprint(
            type(self).__name__, script, self._voices
        )
        if (
            state.is_done("audio", book, chapter, "synth")
            and _cache_matches(out_path, chapter_fingerprint)
        ):
            return out_path
        seg_dir = out_path.parent / f"chapter_{chapter:02d}"
        work_units = _pending_segment_units(
            type(self).__name__, segments, self._voices, seg_dir
        )
        if self._progress_reporter is not None:
            startup = (
                120.0
                if work_units and (self._model is None or self._voice_model is None)
                else 0.0
            )
            self._progress_reporter.start_work(
                work_units,
                unit="chars",
                default_rate=5.0,
                startup_seconds=startup,
            )
        if work_units and (self._model is None or self._voice_model is None):
            self._load_models()
        if self._progress_reporter is not None:
            self._progress_reporter.finish_work_startup()
        frames: List[bytes] = []
        emotion_pauses = bool(self._setting("emotion_pauses", True))
        for index, segment in enumerate(segments, start=1):
            if index > 1:
                if segment.get("scene_break"):
                    pause = scene_pause_ms
                else:
                    pause = PARAGRAPH_PAUSE_MS if segment.get("paragraph_break") else pause_ms
                    if emotion_pauses:
                        pause = _pause_before(segments[index - 2], segment, pause)
                frames.append(make_silence_frames(pause))
            seg_path = seg_dir / f"seg_{index:02d}.wav"
            _report_progress(
                self,
                f"Synthesizing segment {index}/{len(segments)} — {segment['speaker']}",
            )
            _synthesize_cached_segment(self, segment, self._voices, seg_path)
            with wave.open(str(seg_path), "rb") as wav:
                frames.append(_apply_gain(
                    wav.readframes(wav.getnframes()), _segment_gain_db(self, segment)
                ))
        _write_wav(out_path, b"".join(frames))
        _write_cache_record(out_path, chapter_fingerprint)
        state.mark_done("audio", book, chapter, "synth")
        return out_path
