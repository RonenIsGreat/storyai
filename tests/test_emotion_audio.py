"""Tests for emotional audio: palette mapping, the emotion voice bank with its
identity check, clone-prompt reuse, the duration gate and emotion pauses."""

import json
import types
import wave
from pathlib import Path

import pytest

from storyai import main
from storyai.emotions import EMOTION_DIRECTIONS, REFERENCE_TEXT, to_intensity, to_palette
from storyai.state import RunState
from storyai.tts import (
    SAMPLE_RATE,
    Qwen3TtsEngine,
    _pause_before,
    _segment_fingerprint,
)

FRAMES = SAMPLE_RATE  # 1 second


class Item:
    def __init__(self, vector):
        self.ref_spk_embedding = vector


class FakeBase:
    """Base model with a speaker encoder and reusable clone prompts."""

    def __init__(self, long_first=0):
        self.prompts = []
        self.clones = []
        self.long_first = long_first

    def create_voice_clone_prompt(self, ref_audio, ref_text=None, x_vector_only_mode=False):
        if x_vector_only_mode:
            if isinstance(ref_audio, tuple):
                samples, _sr = ref_audio
                return [Item([1.0, float(samples[0]) * 10])]
            return [Item([1.0, 0.0])]
        self.prompts.append((ref_audio, ref_text))
        return [Item([1.0, 0.0])]

    def generate_voice_clone(self, text, language, voice_clone_prompt=None, ref_audio=None, ref_text=None):
        clip = self.prompts[-1][0] if voice_clone_prompt is not None and self.prompts else ref_audio
        self.clones.append({"text": text, "prompt": voice_clone_prompt is not None, "clip": clip})
        if self.long_first > 0:
            self.long_first -= 1
            return [[0.1] * (FRAMES * 60)], SAMPLE_RATE
        return [[0.1] * FRAMES], SAMPLE_RATE


class FakeDesign:
    """VoiceDesign: neutral identity clips, then emotion candidates by value."""

    def __init__(self, candidate_values):
        self.values = list(candidate_values)
        self.calls = []

    def generate_voice_design(self, text, language, instruct):
        self.calls.append({"text": text, "instruct": instruct})
        if "stable voice identity reference" in instruct:
            return [[0.0] * FRAMES], SAMPLE_RATE
        value = self.values[(len(self.calls) - 1) % len(self.values)]
        return [[value] * FRAMES], SAMPLE_RATE


VOICES = {
    "Sarah": {"qwen3_voice": "voices/sarah.wav", "description": "a sharp young woman"},
    "narrator": {"qwen3_voice": "voices/narrator.wav", "description": "calm man"},
}


def settings(**overrides):
    values = {
        "tts_emotions": tuple(EMOTION_DIRECTIONS),
        "candidates_per_emotion": 3,
        "identity_threshold": 0.7,
        "low_intensity": "emotion",
        "emotion_pauses": True,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def engine_for(tmp_path, base, design, **overrides):
    engine = Qwen3TtsEngine(settings(**overrides), voices=VOICES, model=base, voice_model=design)
    engine._series_dir = tmp_path / "series"
    return engine


# --- palette ------------------------------------------------------------------


def test_to_palette_maps_synonyms_and_unknowns():
    assert to_palette("Angry") == "angry"
    assert to_palette("furious") == "angry"
    assert to_palette("sarcastic, dry") == "sarcastic"
    assert to_palette("wistful") == "neutral"
    assert to_palette("angry", ("neutral", "tense")) == "neutral"
    assert to_intensity("HIGH") == "high"
    assert to_intensity("medium") == "low"


# --- emotion bank ---------------------------------------------------------------


def test_bank_keeps_the_candidate_closest_to_the_character(tmp_path):
    base = FakeBase()
    design = FakeDesign([0.09, 0.01, 0.05])  # similarity best for 0.01
    engine = engine_for(tmp_path, base, design)
    out = tmp_path / "line.wav"
    engine.synthesize_segment("Get out!", "Sarah", out, "angry", "high")

    clip = tmp_path / "series" / "voices" / "sarah" / "angry.wav"
    assert clip.is_file()
    with wave.open(str(clip), "rb") as wav:
        frames = wav.readframes(wav.getnframes())
    # 0.01 * 32767 ~= 328 -> the kept candidate is the second one.
    assert int.from_bytes(frames[:2], "little", signed=True) == round(0.01 * 32767)
    emotion_calls = [c for c in design.calls if "Performance:" in c["instruct"]]
    assert len(emotion_calls) == 3
    assert EMOTION_DIRECTIONS["angry"][0] in emotion_calls[0]["instruct"]
    assert emotion_calls[0]["text"] == EMOTION_DIRECTIONS["angry"][1]
    # The line was cloned from the angry clip with the angry transcript.
    assert base.prompts[-1] == (str(clip), EMOTION_DIRECTIONS["angry"][1])
    assert base.clones[-1]["prompt"] is True
    record = json.loads(clip.with_name("angry.wav.cache.json").read_text())
    assert "fingerprint" in record

    # A second angry line reuses the clip and its clone prompt.
    design_calls = len(design.calls)
    prompt_calls = len(base.prompts)
    engine.synthesize_segment("Move!", "Sarah", tmp_path / "line2.wav", "angry", "high")
    assert len(design.calls) == design_calls
    assert len(base.prompts) == prompt_calls


def test_bank_falls_back_to_neutral_when_no_candidate_sounds_like_the_character(tmp_path):
    base = FakeBase()
    design = FakeDesign([0.5, 0.6, 0.7])  # similarity ~0.2: below 0.7
    engine = engine_for(tmp_path, base, design)
    engine.synthesize_segment("No!", "Sarah", tmp_path / "a.wav", "scared", "high")
    bank = tmp_path / "series" / "voices" / "sarah"
    assert not (bank / "scared.wav").exists()
    fallback = json.loads((bank / "scared.fallback.json").read_text())
    assert fallback["best_similarity"] < 0.7
    neutral = tmp_path / "series" / "voices" / "sarah.wav"
    assert base.prompts[-1] == (str(neutral), REFERENCE_TEXT)

    # The fallback is remembered: a new engine doesn't redesign candidates.
    design2 = FakeDesign([0.01])
    engine2 = engine_for(tmp_path, FakeBase(), design2)
    engine2.synthesize_segment("Run!", "Sarah", tmp_path / "b.wav", "scared", "high")
    assert design2.calls == []


def test_neutral_and_low_intensity_lines_use_the_identity_clip(tmp_path):
    base = FakeBase()
    design = FakeDesign([0.01])
    engine = engine_for(tmp_path, base, design, low_intensity="neutral")
    engine.synthesize_segment("Hi.", "Sarah", tmp_path / "a.wav", "neutral")
    engine.synthesize_segment("Ugh.", "Sarah", tmp_path / "b.wav", "annoyed", "low")
    assert all("Performance:" not in c["instruct"] for c in design.calls)
    neutral = str(tmp_path / "series" / "voices" / "sarah.wav")
    assert {clip for clip, _ in base.prompts} == {neutral}


def test_emotions_outside_the_configured_palette_use_neutral(tmp_path):
    base = FakeBase()
    design = FakeDesign([0.01])
    engine = engine_for(tmp_path, base, design, tts_emotions=("neutral", "angry"))
    engine.synthesize_segment("Boo hoo.", "Sarah", tmp_path / "a.wav", "sad", "high")
    assert all("Performance:" not in c["instruct"] for c in design.calls)


def test_duration_gate_regenerates_from_the_neutral_clip(tmp_path):
    base = FakeBase(long_first=1)  # first clone is 60 s for a 2-word line
    design = FakeDesign([0.01])
    engine = engine_for(tmp_path, base, design)
    out = tmp_path / "a.wav"
    engine.synthesize_segment("Get down!", "Sarah", out, "shout", "high")
    assert len(base.clones) == 2
    assert base.clones[1]["clip"].endswith("sarah.wav")
    with wave.open(str(out), "rb") as wav:
        assert wav.getnframes() == FRAMES


def test_model_without_speaker_encoder_keeps_neutral(tmp_path):
    class PlainBase:
        def __init__(self):
            self.calls = []

        def generate_voice_clone(self, text, language, ref_audio, ref_text):
            self.calls.append((ref_audio, ref_text))
            return [[0.1] * FRAMES], SAMPLE_RATE

    base = PlainBase()
    engine = engine_for(tmp_path, base, FakeDesign([0.01]))
    engine.synthesize_segment("Hey!", "Sarah", tmp_path / "a.wav", "excited", "high")
    assert base.calls[-1] == (str(tmp_path / "series" / "voices" / "sarah.wav"), REFERENCE_TEXT)


# --- chapter assembly -----------------------------------------------------------


def test_pause_before_follows_the_emotions():
    angry = {"emotion": "angry"}
    sad = {"emotion": "sad"}
    calm = {"emotion": "neutral"}
    assert _pause_before(angry, angry, 300) < 300
    assert _pause_before(calm, angry, 300) == 300
    assert _pause_before(sad, calm, 300) > 300
    assert _pause_before(calm, calm, 300) == 300


def test_segment_fingerprint_tracks_emotion_but_not_for_neutral():
    voices = {"Sarah": {"qwen3_voice": "v.wav"}}
    plain = {"speaker": "Sarah", "text": "Hi."}
    neutral = dict(plain, emotion="neutral", intensity="high")
    angry = dict(plain, emotion="angry", intensity="high")
    angry_low = dict(angry, intensity="low")
    fp = lambda seg: _segment_fingerprint("Qwen3TtsEngine", seg, voices)  # noqa: E731
    assert fp(plain) == fp(neutral)
    assert len({fp(neutral), fp(angry), fp(angry_low)}) == 3


def test_chapter_synthesis_passes_intensity_and_shortens_heated_pauses(tmp_path):
    base = FakeBase()
    engine = engine_for(tmp_path, base, FakeDesign([0.01]), low_intensity="neutral")
    state = RunState(root=tmp_path / "output", num_books=1, chapters_per_book=1)
    script = {"segments": [
        {"speaker": "Sarah", "text": "Run!", "kind": "dialogue", "scene_break": True,
         "emotion": "angry", "intensity": "low"},
        {"speaker": "Sarah", "text": "Now!", "kind": "dialogue", "scene_break": False,
         "emotion": "angry", "intensity": "low"},
    ]}
    out = state.step_path("audio", 1, 1, "synth")
    engine.synthesize_chapter(script, VOICES, out, book=1, chapter=1, state=state)
    # Low intensity + low_intensity=neutral: both lines from the identity clip.
    neutral = str(tmp_path / "output" / "series" / "voices" / "sarah.wav")
    assert {clip for clip, _ in base.prompts} == {neutral}
    with wave.open(str(out), "rb") as wav:
        # Two 1 s lines plus the short 180 ms heated pause.
        assert wav.getnframes() == 2 * FRAMES + SAMPLE_RATE * 180 // 1000


# --- voice preview --------------------------------------------------------------


def test_preview_voices_writes_one_mp3_per_character(tmp_path, monkeypatch):
    state = RunState(root=tmp_path / "output", num_books=1, chapters_per_book=1)
    bible = {"characters": [{"name": "Sarah", "voice_description": "sharp"}]}
    from storyai.state import write_json

    write_json(state.step_path("plan", 0, 0, "bible"), bible)
    state.mark_done("plan", 0, 0, "bible")
    engine = Qwen3TtsEngine(settings(tts_emotions=("neutral", "angry")),
                            model=FakeBase(), voice_model=FakeDesign([0.01]))
    made = []
    monkeypatch.setattr(main, "assemble_chapter", lambda wav, mp3, run=None: (made.append(mp3), Path(mp3).write_bytes(b"x")))
    mp3s = main.preview_voices(None, state, engine=engine)
    names = sorted(p.name for p in mp3s)
    assert names == ["narrator.mp3", "sarah.mp3"]
    assert (tmp_path / "output" / "series" / "voices" / "sarah" / "angry.wav").is_file()
