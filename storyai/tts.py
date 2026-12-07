"""TTS synthesis engines behind one interface (see ``storyai.voices``).

v1 engine: Kokoro (``kokoro-pytorch``). The ``kokoro`` package is imported
lazily inside :meth:`KokoroEngine._load_model` — never at module level —
and the model is loaded once per run (audio phase only), then reused for
every segment. Kokoro runs on CPU by default and automatically uses CUDA
when available.

Clip cache: :meth:`KokoroEngine.synthesize` skips synthesis when the
target WAV already exists and is non-empty, so a resume re-scans existing
clips instead of re-synthesizing them.

Chapter assembly: :meth:`KokoroEngine.synthesize_chapter` synthesizes each
script segment (in order) to ``output/book_XX/audio/chapter_NN/seg_KK.wav``
(1-based), then concatenates the segment WAVs with the stdlib ``wave``
module into the canonical ``chapter_NN_raw.wav``. A :data:`PAUSE_MS`
silence is inserted between consecutive segments; the pause before a
segment flagged ``scene_break`` is the longer :data:`SCENE_PAUSE_MS` (the
longer pause marks scene transitions; the first segment gets no leading
pause).

Qwen3-TTS (``qwen-tts``) is an implemented optional engine using the
VoiceDesign reference-clip flow: one reference clip is designed per
character by the VoiceDesign model from the entry's ``description`` and
cached under ``output/series/voices/`` (path from the entry's
``qwen3_voice`` field); every line is then synthesized by the Base clone
model against that clip. Model output is resampled to :data:`SAMPLE_RATE`
and the ``qwen_tts`` import is lazy, raising an actionable
:class:`RuntimeError` when the package is absent.
"""

from __future__ import annotations

import hashlib
import json
import io
import logging
import os
import wave
import warnings
from array import array
from pathlib import Path
from typing import Any, Dict, List, Optional

from storyai.state import RunState, atomic_write
from storyai.emotions import EMOTION_REFERENCES, normalize_emotion
from storyai.voices import TtsEngine

__all__ = [
    "SAMPLE_RATE",
    "PAUSE_MS",
    "SCENE_PAUSE_MS",
    "make_silence_frames",
    "KokoroEngine",
    "Qwen3TtsEngine",
]

#: Kokoro's output sample rate (Hz).
SAMPLE_RATE = 24000

#: Silence inserted between consecutive segments (milliseconds).
PAUSE_MS = 300

#: Longer silence inserted before a scene-break segment (milliseconds).
SCENE_PAUSE_MS = 900

#: The Kokoro checkpoint to load. Passed explicitly to ``KPipeline`` so it
#: does not print "Defaulting repo_id to hexgrad/Kokoro-82M".
KOKORO_REPO_ID = "hexgrad/Kokoro-82M"

#: The Qwen3-TTS VoiceDesign checkpoint (designs reference clips).
QWEN_VOICEDESIGN_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"

#: The Qwen3-TTS Base checkpoint (clones a voice from a reference clip).
QWEN_BASE_MODEL_ID = "Qwen/Qwen3-TTS-12Hz-1.7B-Base"

#: Neutral sample retained for script segments without an explicit emotion.
QWEN_REFERENCE_TEXT = EMOTION_REFERENCES["neutral"][0]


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
    return _cache_fingerprint(
        {
            "engine": engine,
            "text": segment["text"],
            "speaker": speaker,
            "emotion": normalize_emotion(segment.get("emotion")),
            "voice": voices.get(speaker),
        }
    )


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
    return _cache_fingerprint(
        {"engine": engine, "script": script, "voices": voices}
    )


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
            synthesize_segment(
                segment["text"],
                segment["speaker"],
                seg_path,
                normalize_emotion(segment.get("emotion")),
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


def _suppress_kokoro_load_warnings() -> None:
    """Quiet the noisy-but-harmless warnings Kokoro's model load emits.

    Scoped to :meth:`KokoroEngine._load_model` (see its docstring). The
    filters match by message so they only swallow the specific warnings
    Kokoro's load path is known to raise, not all warnings from those
    modules:

    - ``huggingface_hub``: "You are sending unauthenticated requests to
      the HF Hub..." (no HF_TOKEN is needed for this public checkpoint);
    - ``torch.nn.modules.rnn``: "non-zero dropout expects num_layers
      greater than 1" (Kokoro's single-layer LSTM sets ``dropout=0.2``);
    - ``torch.nn.utils.weight_norm``: ``FutureWarning`` that
      ``weight_norm`` is deprecated in favor of
      ``parametrizations.weight_norm``.
    """
    warnings.filterwarnings(
        "ignore",
        message=r".*unauthenticated requests to the HF Hub.*",
    )
    warnings.filterwarnings(
        "ignore",
        message=r".*non-zero dropout expects num_layers greater than 1.*",
        module=r"torch\.nn\.modules\.rnn",
    )
    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
        module=r"torch\.nn\.utils\.weight_norm",
    )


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


class KokoroEngine(TtsEngine):
    """Kokoro (kokoro-pytorch) engine; CPU by default, CUDA when available.

    The model is loaded once per run (audio phase only). ``voices`` is the
    cast mapping from ``storyai.voices.cast_voices`` (``{name:
    {"engine", "preset", "kokoro_voice", "description"}}``); each entry's
    ``kokoro_voice`` field carries the real Kokoro voice ID (e.g.
    ``"af_heart"``), and :meth:`synthesize` passes it to the model as its
    ``voice`` argument (the ``preset`` key is internal matching metadata
    only). ``voices`` may be passed at construction or is set by
    :meth:`synthesize_chapter` before the segment loop. ``model`` is an
    injectable stand-in for tests (``None`` = lazy-load the real model).
    """

    def __init__(self, config, voices: Optional[Dict[str, dict]] = None, model: Any = None):
        self.config = config
        self._voices: Dict[str, dict] = dict(voices) if voices else {}
        self._model = model
        self._progress_reporter: Optional[Any] = None

    def set_progress_reporter(self, reporter: Any) -> None:
        self._progress_reporter = reporter

    def _load_model(self) -> None:
        """Load the Kokoro pipeline once (lazy import; CPU by default).

        Kokoro uses CUDA automatically when available. Raises a clear
        :class:`RuntimeError` if the ``kokoro`` package is missing.

        The construction is wrapped in :func:`warnings.catch_warnings`
        with targeted filters (see :func:`_suppress_kokoro_load_warnings`)
        and ``HF_HUB_DISABLE_SYMLINKS_WARNING`` is set, so the
        harmless warnings Kokoro's load path emits (HF unauthenticated
        requests, HF symlinks, torch LSTM dropout, weight_norm
        deprecation) do not clutter the audio-phase log.
        """
        if self._model is None:
            try:
                from kokoro import KPipeline
            except ImportError as exc:
                raise RuntimeError(
                    "kokoro is not installed; install it with: pip install kokoro"
                ) from exc
            os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
            with warnings.catch_warnings():
                _suppress_kokoro_load_warnings()
                self._model = KPipeline(lang_code="a", repo_id=KOKORO_REPO_ID)

    def synthesize(self, text: str, voice_ref: str, out_path: Path) -> None:
        """Synthesize *text* with the voice named by *voice_ref* to *out_path*.

        Clip cache: if *out_path* exists and is non-empty, return without
        calling the model. *voice_ref* must be a key of the voices mapping
        (a character name or ``"narrator"``); unknown refs raise
        :class:`ValueError` listing the known refs.
        """
        out_path = Path(out_path)
        if out_path.exists() and out_path.stat().st_size > 0:
            return
        entry = self._voices.get(voice_ref)
        if entry is None:
            known = ", ".join(sorted(self._voices)) or "(none set)"
            raise ValueError(f"unknown voice_ref {voice_ref!r}; known refs: {known}")
        self._load_model()
        samples: List[float] = []
        for _gs, _ps, audio in self._model(text, voice=entry["kokoro_voice"], speed=1.0):
            samples.extend(float(sample) for sample in audio)
        _write_wav(out_path, _samples_to_pcm16(samples))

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
        the first segment gets no leading pause). Sets ``self._voices`` to
        *voices* before the segment loop and records the step as done.
        """
        out_path = Path(out_path)
        self._voices = dict(voices)
        segments = script["segments"]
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
            startup = 20.0 if work_units and self._model is None else 0.0
            self._progress_reporter.start_work(
                work_units,
                unit="chars",
                default_rate=15.0,
                startup_seconds=startup,
            )
        if work_units and self._model is None:
            _report_progress(self, "Loading Kokoro speech model…")
            self._load_model()
        if self._progress_reporter is not None:
            self._progress_reporter.finish_work_startup()
        frames: List[bytes] = []
        for index, segment in enumerate(segments, start=1):
            if index > 1:
                pause = scene_pause_ms if segment.get("scene_break") else pause_ms
                frames.append(make_silence_frames(pause))
            seg_path = seg_dir / f"seg_{index:02d}.wav"
            _report_progress(
                self,
                f"Synthesizing segment {index}/{len(segments)} — {segment['speaker']}",
            )
            _synthesize_cached_segment(self, segment, self._voices, seg_path)
            with wave.open(str(seg_path), "rb") as wav:
                frames.append(wav.readframes(wav.getnframes()))
        _write_wav(out_path, b"".join(frames))
        _write_cache_record(out_path, chapter_fingerprint)
        state.mark_done("audio", book, chapter, "synth")
        return out_path


class Qwen3TtsEngine(TtsEngine):
    """Qwen3-TTS (qwen-tts) engine using the VoiceDesign reference-clip flow.

    One reference clip is designed lazily per character/emotion pair by the
    VoiceDesign model from the entry's ``description`` and cached under the
    series dir (default ``output/series/voices/``); every line is synthesized
    by the Base clone model against the matching clip. ``voices`` is the cast mapping
    from ``storyai.voices.cast_voices`` (``{name: {"engine", "preset",
    "kokoro_voice", "qwen3_voice", "description"}}``); it may be passed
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

    def set_progress_reporter(self, reporter: Any) -> None:
        self._progress_reporter = reporter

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
        """Return the designed clip for this character/emotion pair.

        The clip lives at the entry's ``qwen3_voice`` path under the
        series dir (``self._series_dir`` when set by
        :meth:`synthesize_chapter`, else the default ``output/series``).
        If the file exists and is non-empty it is returned as-is;
        otherwise VoiceDesign designs it from the character persona and
        matching emotion prompt, and the WAV is cached atomically.
        """
        emotion = normalize_emotion(emotion)
        series_dir = self._series_dir if self._series_dir is not None else Path("output") / "series"
        base_clip = series_dir / entry["qwen3_voice"]
        if emotion == "neutral":
            clip = base_clip
        else:
            clip = base_clip.with_name(
                f"{base_clip.stem}_{emotion}{base_clip.suffix}"
            )
        reference_text, emotion_instruct = EMOTION_REFERENCES[emotion]
        fingerprint = _cache_fingerprint(
            {
                "voice_ref": voice_ref,
                "description": entry.get("description", ""),
                "emotion": emotion,
                "reference_text": reference_text,
                "emotion_reference_version": 1,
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
            text=reference_text,
            language="English",
            instruct=(
                f"{entry['description']}. {emotion_instruct} "
                "Maintain the same recognizable vocal identity."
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

    def synthesize_segment(
        self, text: str, voice_ref: str, out_path: Path, emotion: str = "neutral"
    ) -> None:
        """Synthesize a line against the speaker's reference for *emotion*."""
        out_path = Path(out_path)
        if out_path.exists() and out_path.stat().st_size > 0:
            return
        entry = self._voices.get(voice_ref)
        if entry is None:
            known = ", ".join(sorted(self._voices)) or "(none set)"
            raise ValueError(f"unknown voice_ref {voice_ref!r}; known refs: {known}")
        emotion = normalize_emotion(emotion)
        clip = self._ensure_reference_clip(entry, voice_ref, emotion)
        self._load_models()
        reference_text = EMOTION_REFERENCES[emotion][0]
        wavs, sr = self._model.generate_voice_clone(
            text=text,
            language="English",
            ref_audio=str(clip),
            ref_text=reference_text,
        )
        samples = [float(sample) for sample in wavs[0]]
        if sr != SAMPLE_RATE:
            samples = _resample(samples, sr, SAMPLE_RATE)
        _write_wav(out_path, _samples_to_pcm16(samples))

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
        the first segment gets no leading pause). Sets ``self._series_dir``
        to ``Path(state.root) / "series"`` and ``self._voices`` to *voices*
        before the segment loop and records the step as done.
        """
        out_path = Path(out_path)
        self._series_dir = Path(state.root) / "series"
        self._voices = dict(voices)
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
        for index, segment in enumerate(segments, start=1):
            if index > 1:
                pause = scene_pause_ms if segment.get("scene_break") else pause_ms
                frames.append(make_silence_frames(pause))
            seg_path = seg_dir / f"seg_{index:02d}.wav"
            _report_progress(
                self,
                f"Synthesizing segment {index}/{len(segments)} — {segment['speaker']}",
            )
            _synthesize_cached_segment(self, segment, self._voices, seg_path)
            with wave.open(str(seg_path), "rb") as wav:
                frames.append(wav.readframes(wav.getnframes()))
        _write_wav(out_path, b"".join(frames))
        _write_cache_record(out_path, chapter_fingerprint)
        state.mark_done("audio", book, chapter, "synth")
        return out_path
