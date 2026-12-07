"""Unit tests for storyai.tts (Kokoro + Qwen3-TTS synthesis, hermetic).

Neither ``kokoro`` nor ``qwen_tts`` is installed in this venv: Kokoro uses
a :class:`FakeModel` injected via ``KokoroEngine(config, model=...)``;
Qwen3-TTS uses :class:`FakeQwenModel` (Base clone model) and
:class:`FakeVoiceModel` (VoiceDesign model) injected the same way. Each
fake clip is exactly 1.0 s (24000 samples), so WAV header math gives exact
expected frame counts.
"""

import sys
import types
import wave
from pathlib import Path

import pytest

from storyai.config import Config
from storyai.state import RunState
from storyai.tts import (
    PAUSE_MS,
    SCENE_PAUSE_MS,
    SAMPLE_RATE,
    KokoroEngine,
    QWEN_BASE_MODEL_ID,
    QWEN_REFERENCE_TEXT,
    QWEN_VOICEDESIGN_MODEL_ID,
    Qwen3TtsEngine,
    make_silence_frames,
)
from storyai.emotions import EMOTION_REFERENCES
from storyai.voices import create_engine

CLIP_FRAMES = SAMPLE_RATE  # 1.0 s per fake clip
PAUSE_FRAMES = PAUSE_MS / 1000 * SAMPLE_RATE  # 7200
SCENE_PAUSE_FRAMES = SCENE_PAUSE_MS / 1000 * SAMPLE_RATE  # 21600


def make_config(tts_engine="kokoro") -> Config:
    return Config(
        premise="A lighthouse keeper discovers the light holds back something old.",
        genre="literary fantasy",
        tone="atmospheric",
        audience="adult readers",
        num_books=1,
        chapters_per_book=3,
        words_per_chapter=900,
        pov="third person limited",
        llm_url="http://localhost:5001/v1",
        tts_engine=tts_engine,
    )


def make_state(tmp_path) -> RunState:
    return RunState(root=tmp_path / "output", config=make_config())


class FakeModel:
    """Yields one 3-tuple (graphemes, phonemes, samples) per call; 1.0 s of constant 0.5."""

    def __init__(self):
        self.texts = []
        self.voices = []

    def __call__(self, text, voice=None, speed=1.0):
        self.texts.append(text)
        self.voices.append(voice)
        yield "g", "p", [0.5] * CLIP_FRAMES


class FakeQwenModel:
    """Stands in for the Qwen3-TTS Base voice-clone model; records generate_voice_clone kwargs."""

    def __init__(self, rate=SAMPLE_RATE, frames=CLIP_FRAMES):
        self.rate = rate
        self.frames = frames
        self.calls = []

    def generate_voice_clone(self, text, language, ref_audio, ref_text):
        self.calls.append(
            {"text": text, "language": language, "ref_audio": ref_audio, "ref_text": ref_text}
        )
        return [[0.5] * self.frames], self.rate


class FakeVoiceModel:
    """Stands in for the Qwen3-TTS VoiceDesign model; records design kwargs."""

    def __init__(self):
        self.design_calls = []

    def generate_voice_design(self, text, language, instruct):
        self.design_calls.append({"text": text, "language": language, "instruct": instruct})
        return [[0.25] * CLIP_FRAMES], SAMPLE_RATE


VOICES = {
    "Mara": {
        "engine": "kokoro",
        "preset": "AMY",
        "kokoro_voice": "af_heart",
        "qwen3_voice": "voices/Mara.wav",
        "description": "a warm young woman",
    },
    "narrator": {
        "engine": "kokoro",
        "preset": "SAM",
        "kokoro_voice": "am_michael",
        "qwen3_voice": "voices/narrator.wav",
        "description": "adult male narrator with a calm, steady delivery and a naturally low-to-mid pitch",
    },
}

# Voices.json-format fixture with real kokoro voice IDs (pins the
# ``kokoro_voice`` field: prefix ``a`` = American English, gender ``f``/``m``).
REAL_VOICES = {
    "Mara": {
        "engine": "kokoro",
        "preset": "AMY",
        "kokoro_voice": "af_heart",
        "qwen3_voice": "voices/Mara.wav",
        "description": "a warm young woman",
    },
    "narrator": {
        "engine": "kokoro",
        "preset": "SAM",
        "kokoro_voice": "am_michael",
        "qwen3_voice": "voices/narrator.wav",
        "description": "adult male narrator with a calm, steady delivery and a naturally low-to-mid pitch",
    },
}


def make_script() -> dict:
    """4 segments (narrator, Mara, narrator, Mara); segment 3 is a scene break."""
    return {
        "segments": [
            {"speaker": "narrator", "text": "Narration one.", "kind": "narration", "scene_break": False},
            {"speaker": "Mara", "text": "Line one.", "kind": "dialogue", "scene_break": False},
            {"speaker": "narrator", "text": "Narration two.", "kind": "narration", "scene_break": True},
            {"speaker": "Mara", "text": "Line two.", "kind": "dialogue", "scene_break": False},
        ]
    }


def wav_frames(path: Path) -> int:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes()


# ---------------------------------------------------------------------------
# synthesize (clip cache)
# ---------------------------------------------------------------------------


def test_synthesize_cache_miss_writes_valid_wav(tmp_path):
    model = FakeModel()
    engine = KokoroEngine(make_config(), voices=VOICES, model=model)
    out = tmp_path / "a" / "b" / "seg_01.wav"

    engine.synthesize("hello", "Mara", out)

    assert model.texts == ["hello"]
    assert model.voices == ["af_heart"]
    with wave.open(str(out), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnframes() == CLIP_FRAMES


def test_synthesize_cache_hit_skips_model(tmp_path):
    model = FakeModel()
    engine = KokoroEngine(make_config(), voices=VOICES, model=model)
    out = tmp_path / "seg_01.wav"
    out.write_bytes(b"existing-bytes")

    engine.synthesize("hello", "Mara", out)

    assert model.texts == []
    assert out.read_bytes() == b"existing-bytes"


def test_synthesize_empty_file_is_cache_miss(tmp_path):
    model = FakeModel()
    engine = KokoroEngine(make_config(), voices=VOICES, model=model)
    out = tmp_path / "seg_01.wav"
    out.write_bytes(b"")

    engine.synthesize("hello", "Mara", out)

    assert model.texts == ["hello"]
    assert out.stat().st_size > 0


def test_synthesize_unknown_voice_ref_raises(tmp_path):
    model = FakeModel()
    engine = KokoroEngine(make_config(), voices=VOICES, model=model)

    with pytest.raises(ValueError, match="unknown voice_ref"):
        engine.synthesize("hello", "Ghost", tmp_path / "x.wav")

    assert model.texts == []


# ---------------------------------------------------------------------------
# synthesize_chapter
# ---------------------------------------------------------------------------


def test_synthesize_chapter_end_to_end(tmp_path):
    state = make_state(tmp_path)
    model = FakeModel()
    engine = KokoroEngine(make_config(), model=model)
    out = state.step_path("audio", 1, 2, "synth")

    result = engine.synthesize_chapter(make_script(), VOICES, out, book=1, chapter=2, state=state)

    assert result == out
    assert out.is_file()
    seg_dir = out.parent / "chapter_02"
    for i in range(1, 5):
        assert (seg_dir / f"seg_{i:02d}.wav").is_file()
    # 4 x 1.0 s clips + pauses before segments 2, 3, 4 (300, 900, 300 ms).
    assert wav_frames(out) == 4 * CLIP_FRAMES + PAUSE_FRAMES + SCENE_PAUSE_FRAMES + PAUSE_FRAMES
    assert model.texts == ["Narration one.", "Line one.", "Narration two.", "Line two."]
    assert model.voices == ["am_michael", "af_heart", "am_michael", "af_heart"]
    assert state.is_done("audio", 1, 2, "synth")


def test_scene_break_gets_longer_pause(tmp_path):
    state = make_state(tmp_path)
    model = FakeModel()
    engine = KokoroEngine(make_config(), model=model)
    script = {
        "segments": [
            {"speaker": "narrator", "text": "One.", "kind": "narration", "scene_break": False},
            {"speaker": "Mara", "text": "Two.", "kind": "dialogue", "scene_break": True},
        ]
    }
    out = state.step_path("audio", 1, 1, "synth")

    engine.synthesize_chapter(script, VOICES, out, book=1, chapter=1, state=state)

    assert wav_frames(out) == 2 * CLIP_FRAMES + SCENE_PAUSE_FRAMES


def test_synthesize_chapter_regenerates_unfingerprinted_output(tmp_path):
    state = make_state(tmp_path)
    out = state.step_path("audio", 1, 1, "synth")
    out.parent.mkdir(parents=True)
    out.write_bytes(b"raw-wav-bytes")
    state.mark_done("audio", 1, 1, "synth")
    model = FakeModel()
    engine = KokoroEngine(make_config(), model=model)

    result = engine.synthesize_chapter(make_script(), VOICES, out, book=1, chapter=1, state=state)

    assert result == out
    assert model.texts == ["Narration one.", "Line one.", "Narration two.", "Line two."]
    assert wav_frames(out) == 4 * CLIP_FRAMES + PAUSE_FRAMES + SCENE_PAUSE_FRAMES + PAUSE_FRAMES


def test_synthesize_chapter_per_segment_cache_without_state_entry(tmp_path):
    state = make_state(tmp_path)
    out = state.step_path("audio", 1, 1, "synth")
    model = FakeModel()
    engine = KokoroEngine(make_config(), model=model)
    engine.synthesize_chapter(make_script(), VOICES, out, book=1, chapter=1, state=state)
    assert len(model.texts) == 4

    # Simulate a crash before mark_done: files remain, state.json entry gone.
    state.state_file.unlink()
    state2 = make_state(tmp_path)
    model2 = FakeModel()
    engine2 = KokoroEngine(make_config(), model=model2)

    result = engine2.synthesize_chapter(make_script(), VOICES, out, book=1, chapter=1, state=state2)

    assert result == out
    assert model2.texts == []  # every segment WAV was a cache hit
    assert wav_frames(out) == 4 * CLIP_FRAMES + PAUSE_FRAMES + SCENE_PAUSE_FRAMES + PAUSE_FRAMES
    assert state2.is_done("audio", 1, 1, "synth")


# ---------------------------------------------------------------------------
# Silence helper + engine factory
# ---------------------------------------------------------------------------


def test_make_silence_frames_length():
    assert len(make_silence_frames(PAUSE_MS)) == PAUSE_FRAMES * 2
    assert len(make_silence_frames(SCENE_PAUSE_MS)) == SCENE_PAUSE_FRAMES * 2


def test_create_engine_selects_kokoro():
    engine = create_engine(make_config(tts_engine="kokoro"))
    assert isinstance(engine, KokoroEngine)


def test_create_engine_selects_qwen3tts():
    engine = create_engine(make_config(tts_engine="qwen3tts"))
    assert isinstance(engine, Qwen3TtsEngine)


# --- Qwen3-TTS tests (hermetic via FakeQwenModel / FakeVoiceModel) ---


def test_qwen3_synthesize_uses_character_reference_clip(tmp_path):
    model = FakeQwenModel()
    voice_model = FakeVoiceModel()
    engine = Qwen3TtsEngine(
        make_config(tts_engine="qwen3tts"), voices=VOICES, model=model, voice_model=voice_model
    )
    engine._series_dir = tmp_path / "series"
    clip = engine._series_dir / "voices" / "Mara.wav"
    clip.parent.mkdir(parents=True)
    engine._ensure_reference_clip(VOICES["Mara"], "Mara")
    voice_model.design_calls.clear()
    out = tmp_path / "out.wav"

    engine.synthesize("hello", "Mara", out)

    assert model.calls[0]["ref_audio"] == str(clip)
    assert model.calls[0]["ref_text"] == QWEN_REFERENCE_TEXT
    assert voice_model.design_calls == []  # pre-seeded clip needs no design
    assert out.stat().st_size > 0
    with wave.open(str(out), "rb") as wav:
        assert wav.getframerate() == SAMPLE_RATE


def test_qwen3_synthesize_designs_reference_clip_when_missing(tmp_path):
    model = FakeQwenModel()
    voice_model = FakeVoiceModel()
    engine = Qwen3TtsEngine(
        make_config(tts_engine="qwen3tts"), voices=VOICES, model=model, voice_model=voice_model
    )
    engine._series_dir = tmp_path / "series"
    clip = engine._series_dir / "voices" / "Mara.wav"

    engine.synthesize("hello", "Mara", tmp_path / "a.wav")

    assert len(voice_model.design_calls) == 1
    assert voice_model.design_calls[0]["instruct"].startswith("a warm young woman.")
    assert "emotion" in voice_model.design_calls[0]["instruct"]
    assert clip.is_file() and clip.stat().st_size > 0

    # Second line for the same character reuses the cached clip: no second design.
    engine.synthesize("again", "Mara", tmp_path / "b.wav")

    assert len(voice_model.design_calls) == 1
    assert len(model.calls) == 2


def test_qwen3_uses_per_emotion_reference_clip_for_each_segment(tmp_path):
    state = make_state(tmp_path)
    model = FakeQwenModel()
    voice_model = FakeVoiceModel()
    engine = Qwen3TtsEngine(
        make_config(tts_engine="qwen3tts"),
        voices=VOICES,
        model=model,
        voice_model=voice_model,
    )
    engine._series_dir = tmp_path / "series"
    script = {
        "segments": [
            {"speaker": "Mara", "text": "We can do this.", "kind": "dialogue", "emotion": "neutral"},
            {"speaker": "Mara", "text": "Get away from her!", "kind": "dialogue", "emotion": "angry"},
        ]
    }

    engine.synthesize_chapter(
        script,
        VOICES,
        state.step_path("audio", 1, 1, "synth"),
        book=1,
        chapter=1,
        state=state,
    )

    assert len(voice_model.design_calls) == 2
    assert len(model.calls) == 2
    assert model.calls[0]["ref_audio"].endswith("Mara.wav")
    assert model.calls[1]["ref_audio"].endswith("Mara_angry.wav")
    assert model.calls[0]["ref_text"] == EMOTION_REFERENCES["neutral"][0]
    assert model.calls[1]["ref_text"] == EMOTION_REFERENCES["angry"][0]
    assert "controlled anger" in voice_model.design_calls[1]["instruct"]


def test_qwen3_synthesize_unknown_ref_raises(tmp_path):
    model = FakeQwenModel()
    voice_model = FakeVoiceModel()
    engine = Qwen3TtsEngine(
        make_config(tts_engine="qwen3tts"), voices=VOICES, model=model, voice_model=voice_model
    )
    engine._series_dir = tmp_path / "series"

    with pytest.raises(ValueError, match="unknown voice_ref"):
        engine.synthesize("hello", "Ghost", tmp_path / "x.wav")

    assert model.calls == []
    assert voice_model.design_calls == []


def test_qwen3_synthesize_chapter_writes_wav_and_marks_done(tmp_path):
    state = make_state(tmp_path)
    model = FakeQwenModel()
    voice_model = FakeVoiceModel()
    engine = Qwen3TtsEngine(
        make_config(tts_engine="qwen3tts"), model=model, voice_model=voice_model
    )
    out = state.step_path("audio", 1, 1, "synth")

    result = engine.synthesize_chapter(make_script(), VOICES, out, book=1, chapter=1, state=state)

    assert result == out
    assert out.is_file()
    assert state.is_done("audio", 1, 1, "synth")
    seg_dir = out.parent / "chapter_01"
    for i in range(1, 5):
        assert (seg_dir / f"seg_{i:02d}.wav").is_file()
    # Both reference clips were designed during the run and cached under series/.
    voices_dir = state.root / "series" / "voices"
    assert (voices_dir / "narrator.wav").is_file()
    assert (voices_dir / "Mara.wav").is_file()
    assert len(voice_model.design_calls) == 2
    assert len(model.calls) == 4


def test_qwen3_synthesize_chapter_regenerates_unfingerprinted_output(tmp_path):
    state = make_state(tmp_path)
    out = state.step_path("audio", 1, 1, "synth")
    out.parent.mkdir(parents=True)
    out.write_bytes(b"raw-wav-bytes")
    state.mark_done("audio", 1, 1, "synth")
    model = FakeQwenModel()
    voice_model = FakeVoiceModel()
    engine = Qwen3TtsEngine(
        make_config(tts_engine="qwen3tts"), model=model, voice_model=voice_model
    )

    result = engine.synthesize_chapter(make_script(), VOICES, out, book=1, chapter=1, state=state)

    assert result == out
    assert len(model.calls) == 4
    assert len(voice_model.design_calls) == 2
    assert wav_frames(out) == 4 * CLIP_FRAMES + PAUSE_FRAMES + SCENE_PAUSE_FRAMES + PAUSE_FRAMES


def test_qwen3_changed_speaker_regenerates_only_that_segment(tmp_path):
    state = make_state(tmp_path)
    model = FakeQwenModel()
    voice_model = FakeVoiceModel()
    engine = Qwen3TtsEngine(
        make_config(tts_engine="qwen3tts"), model=model, voice_model=voice_model
    )
    out = state.step_path("audio", 1, 1, "synth")
    script = make_script()
    engine.synthesize_chapter(script, VOICES, out, book=1, chapter=1, state=state)
    assert len(model.calls) == 4

    changed_script = make_script()
    changed_script["segments"][1]["speaker"] = "narrator"
    engine.synthesize_chapter(
        changed_script, VOICES, out, book=1, chapter=1, state=state
    )

    assert len(model.calls) == 5
    assert model.calls[-1]["text"] == "Line one."
    assert model.calls[-1]["ref_audio"].endswith("narrator.wav")
    assert len(voice_model.design_calls) == 2


def test_qwen3_changed_emotion_regenerates_only_that_segment(tmp_path):
    state = make_state(tmp_path)
    model = FakeQwenModel()
    voice_model = FakeVoiceModel()
    engine = Qwen3TtsEngine(
        make_config(tts_engine="qwen3tts"), model=model, voice_model=voice_model
    )
    out = state.step_path("audio", 1, 1, "synth")
    script = make_script()
    script["segments"][1]["emotion"] = "happy"
    engine.synthesize_chapter(script, VOICES, out, book=1, chapter=1, state=state)
    assert len(model.calls) == 4

    changed_script = make_script()
    changed_script["segments"][1]["emotion"] = "angry"
    engine.synthesize_chapter(
        changed_script, VOICES, out, book=1, chapter=1, state=state
    )

    assert len(model.calls) == 5
    assert model.calls[-1]["text"] == "Line one."
    assert model.calls[-1]["ref_audio"].endswith("Mara_angry.wav")


def test_qwen3_resamples_to_sample_rate(tmp_path):
    model = FakeQwenModel(rate=48000, frames=48000)  # 1.0 s at 48 kHz
    voice_model = FakeVoiceModel()
    engine = Qwen3TtsEngine(
        make_config(tts_engine="qwen3tts"), voices=VOICES, model=model, voice_model=voice_model
    )
    engine._series_dir = tmp_path / "series"
    clip = engine._series_dir / "voices" / "Mara.wav"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"ref-clip-bytes")
    out = tmp_path / "out.wav"

    engine.synthesize("hello", "Mara", out)

    with wave.open(str(out), "rb") as wav:
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnframes() == CLIP_FRAMES  # duration preserved: 1.0 s


def test_qwen3_load_model_missing_package_raises_actionable(monkeypatch):
    # Hermetic pin: force the lazy `from qwen_tts import Qwen3TTSModel` to
    # fail with ImportError regardless of whether qwen_tts is installed.
    monkeypatch.setitem(sys.modules, "qwen_tts", None)
    engine = Qwen3TtsEngine(make_config(tts_engine="qwen3tts"), model=None, voice_model=None)

    with pytest.raises(
        RuntimeError,
        match="qwen-tts is not installed; install it with: pip install qwen-tts",
    ):
        engine._load_models()


def test_qwen3_load_models_uses_explicit_device_not_auto(monkeypatch):
    """Pin explicit device selection: never ``device_map="auto"``.

    With no usable GPU, ``device_map="auto"`` leaves the weights on the
    meta device and the first inference call crashes with
    "Tensor.item() cannot be called on meta tensors". The load must use
    ``"cuda:0"`` when CUDA is available and ``"cpu"`` otherwise.
    """

    class FakeQwen3TTSModel:
        @classmethod
        def from_pretrained(cls, model_id, device_map, dtype):
            cls.calls.append({"model_id": model_id, "device_map": device_map})
            return object()

    fake_module = types.ModuleType("qwen_tts")
    fake_module.Qwen3TTSModel = FakeQwen3TTSModel
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_module)

    for cuda_available, expected in ((True, "cuda:0"), (False, "cpu")):
        FakeQwen3TTSModel.calls = []
        torch_stub = types.ModuleType("torch")
        torch_stub.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)
        torch_stub.bfloat16 = "bf16"
        monkeypatch.setitem(sys.modules, "torch", torch_stub)
        engine = Qwen3TtsEngine(make_config(tts_engine="qwen3tts"))

        engine._load_models()

        assert FakeQwen3TTSModel.calls == [
            {"model_id": QWEN_VOICEDESIGN_MODEL_ID, "device_map": expected},
            {"model_id": QWEN_BASE_MODEL_ID, "device_map": expected},
        ]


# --- T-VF-001 tests ---


def test_load_model_missing_kokoro_raises_actionable_error(monkeypatch):
    # Hermetic pin: force the lazy `from kokoro import KPipeline` to fail
    # with ImportError regardless of whether kokoro is installed in the venv.
    monkeypatch.setitem(sys.modules, "kokoro", None)
    engine = KokoroEngine(make_config(), model=None)

    with pytest.raises(
        RuntimeError,
        match="kokoro is not installed; install it with: pip install kokoro",
    ):
        engine._load_model()


# --- T1: real KPipeline API contract (hermetic regression) ---


def test_load_model_builds_real_pipeline_with_lang_code(tmp_path, monkeypatch):
    """Pin the real kokoro ``KPipeline`` API contract.

    A fake ``kokoro`` module is injected into ``sys.modules`` (unlike the
    missing-package test, the import succeeds so the ``KPipeline``
    constructor is actually called). The fake ``KPipeline.__init__`` mirrors
    the real signature ``(self, lang_code, repo_id=None, model=True,
    trf=False, en_callable=None, device=None)`` — so passing the pre-fix
    ``lang=`` kwarg raises ``TypeError`` — and its ``__call__`` yields one
    3-tuple ``(graphemes, phonemes, audio)`` with the sample array at index 2.

    This test FAILS on the unfixed code with
    ``TypeError: __init__() got an unexpected keyword argument 'lang'``.
    """

    class FakeKPipeline:
        instances = []

        def __init__(self, lang_code, repo_id=None, model=True, trf=False,
                     en_callable=None, device=None):
            self.lang_code = lang_code
            self.repo_id = repo_id
            self.model = model
            self.trf = trf
            self.en_callable = en_callable
            self.device = device
            self.calls = []
            self.yielded = []
            FakeKPipeline.instances.append(self)

        def __call__(self, text, voice=None, speed=1.0):
            self.calls.append((text, voice, speed))
            clip = ("g", "p", [0.5] * CLIP_FRAMES)
            self.yielded.append(clip)
            yield clip

    fake_module = types.ModuleType("kokoro")
    fake_module.KPipeline = FakeKPipeline
    monkeypatch.setitem(sys.modules, "kokoro", fake_module)

    engine = KokoroEngine(make_config(), voices=REAL_VOICES, model=None)
    out = tmp_path / "seg_01.wav"

    engine.synthesize("hello", "Mara", out)

    assert len(FakeKPipeline.instances) == 1
    pipeline = FakeKPipeline.instances[0]
    # Constructed with lang_code="a" (construction succeeding at all proves
    # the pre-fix ``lang=`` kwarg was not passed, which would raise TypeError).
    assert pipeline.lang_code == "a"
    # The model received a real kokoro voice id from the fixture, not the preset.
    assert pipeline.calls == [("hello", "af_heart", 1.0)]
    # The real KPipeline yields 3-tuples; audio (index 2) is what is consumed.
    assert all(len(clip) == 3 for clip in pipeline.yielded)
    assert sum(len(clip[2]) for clip in pipeline.yielded) == CLIP_FRAMES
    # A valid non-empty WAV was written.
    with wave.open(str(out), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnframes() == CLIP_FRAMES


# --- T1: real Qwen3-TTS Base API contract (hermetic regression) ---


def test_qwen3_synthesize_pins_real_voice_clone_api(tmp_path, monkeypatch):
    """Pin the real Qwen3-TTS Base ``generate_voice_clone`` API contract.

    A fake ``qwen_tts`` module is injected into ``sys.modules`` (unlike the
    missing-package test, the import succeeds so the real load path runs),
    alongside a minimal fake ``torch`` module (the load path does
    ``import torch`` and reads ``torch.cuda.is_available()`` and
    ``torch.bfloat16``). The fake ``Qwen3TTSModel.from_pretrained`` mirrors
    the real signature ``(cls, model_id, device_map=None, dtype=None)`` and
    returns an instance exposing ONLY the two methods the real Base model
    has: ``generate_voice_clone(text, language=None, ref_audio=None,
    ref_text=None, **kwargs)`` and ``generate_voice_design(text, instruct,
    language=None, **kwargs)``. It deliberately defines NO ``generate``
    method — the pre-fix code calls ``self._model.generate(...)`` for line
    synthesis, which does not exist on the real model.

    This test FAILS on the unfixed code with
    ``AttributeError: 'FakeQwen3TTSModel' object has no attribute
    'generate'``.
    """

    class FakeQwen3TTSModel:
        instances = []

        def __init__(self, model_id):
            self.model_id = model_id
            self.clone_calls = []
            self.design_calls = []
            FakeQwen3TTSModel.instances.append(self)

        @classmethod
        def from_pretrained(cls, model_id, device_map=None, dtype=None):
            return cls(model_id)

        def generate_voice_clone(self, text, language=None, ref_audio=None,
                                 ref_text=None, **kwargs):
            self.clone_calls.append(
                {"text": text, "language": language, "ref_audio": ref_audio,
                 "ref_text": ref_text, **kwargs}
            )
            return [[0.5] * CLIP_FRAMES], SAMPLE_RATE

        def generate_voice_design(self, text, instruct, language=None, **kwargs):
            self.design_calls.append(
                {"text": text, "instruct": instruct, "language": language, **kwargs}
            )
            return [[0.25] * CLIP_FRAMES], SAMPLE_RATE

    fake_module = types.ModuleType("qwen_tts")
    fake_module.Qwen3TTSModel = FakeQwen3TTSModel
    monkeypatch.setitem(sys.modules, "qwen_tts", fake_module)

    torch_stub = types.ModuleType("torch")
    torch_stub.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch_stub.bfloat16 = "bf16"
    monkeypatch.setitem(sys.modules, "torch", torch_stub)

    engine = Qwen3TtsEngine(make_config(tts_engine="qwen3tts"), voices=VOICES)
    engine._series_dir = tmp_path / "series"
    out = tmp_path / "out.wav"

    engine.synthesize("hello", "Mara", out)

    # One from_pretrained instance per model ID (VoiceDesign + Base); the
    # guarded _load_models loads both in its single effective call.
    assert len(FakeQwen3TTSModel.instances) == 2
    by_id = {instance.model_id: instance for instance in FakeQwen3TTSModel.instances}
    assert set(by_id) == {QWEN_VOICEDESIGN_MODEL_ID, QWEN_BASE_MODEL_ID}
    # The VoiceDesign model designed the reference clip exactly once, from
    # the character's description.
    design = by_id[QWEN_VOICEDESIGN_MODEL_ID]
    assert len(design.design_calls) == 1
    assert design.design_calls[0]["instruct"].startswith("a warm young woman.")
    assert "emotion" in design.design_calls[0]["instruct"]
    # The Base model cloned the line against the designed reference clip.
    base = by_id[QWEN_BASE_MODEL_ID]
    assert len(base.clone_calls) == 1
    assert base.clone_calls[0]["text"] == "hello"
    assert base.clone_calls[0]["ref_text"] == QWEN_REFERENCE_TEXT
    assert base.clone_calls[0]["ref_audio"].endswith("Mara.wav")
    # A valid non-empty WAV was written at the sample rate with the
    # expected frame count.
    with wave.open(str(out), "rb") as wav:
        assert wav.getframerate() == SAMPLE_RATE
        assert wav.getnframes() == CLIP_FRAMES
