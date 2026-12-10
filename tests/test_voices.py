"""Tests for Qwen3-TTS voice reference casting and engine construction."""

import json

import yaml

from storyai.config import Config
from storyai.state import RunState, write_json
from storyai.tts import Qwen3TtsEngine
from storyai.voices import cast_voices, create_engine


def make_config(tmp_path) -> Config:
    data = {
        "premise": "A lighthouse keeper discovers the light holds back something old.",
        "genre": "literary fantasy",
        "tone": "atmospheric",
        "audience": "adult readers",
        "num_books": 1,
        "book_length": {
            "target_words": 2700,
            "chapters": {"min": 3, "max": 3},
            "chapter_words": {"min": 450, "typical": 900, "max": 1800},
        },
        "pov": "third person limited",
        "llm_model_path": "C:/AI/Models/gemma-4-12B-it-Q6_K.gguf",
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return Config.load(path)


def make_state(tmp_path) -> RunState:
    return RunState(root=tmp_path / "output", config=make_config(tmp_path))


def test_cast_voices_saves_character_personas_and_narrator(tmp_path):
    state = make_state(tmp_path)
    bible = {
        "characters": [
            {"name": "Mara", "voice_description": "A warm, steady young woman."},
            {"name": "Old Fen", "voice_description": "An older man with a gravelly voice."},
        ]
    }

    voices = cast_voices(bible, state)

    assert voices == {
        "Mara": {
            "qwen3_voice": "voices/mara.wav",
            "description": "A warm, steady young woman.",
        },
        "Old Fen": {
            "qwen3_voice": "voices/old fen.wav",
            "description": "An older man with a gravelly voice.",
        },
        "narrator": {
            "qwen3_voice": "voices/narrator.wav",
            "description": (
                "adult male narrator with a calm, steady delivery and a "
                "naturally low-to-mid pitch"
            ),
        },
    }
    path = state.step_path("audio", 0, 0, "voices")
    assert json.loads(path.read_text(encoding="utf-8")) == voices
    assert state.is_done("audio", 0, 0, "voices")


def test_cast_voices_preserves_qwen_paths_and_refreshes_personas(tmp_path):
    state = make_state(tmp_path)
    path = state.step_path("audio", 0, 0, "voices")
    write_json(
        path,
        {"Mara": {"qwen3_voice": "voices/custom_mara.wav", "description": "old"}},
    )
    bible = {
        "characters": [
            {"name": "Mara", "voice_description": "A direct, low pitched woman."},
            {"name": "New Kid", "voice_description": "A playful child."},
        ]
    }

    voices = cast_voices(bible, state)

    assert voices["Mara"] == {
        "qwen3_voice": "voices/custom_mara.wav",
        "description": "A direct, low pitched woman.",
    }
    assert voices["New Kid"]["qwen3_voice"] == "voices/new kid.wav"
    assert state.is_done("audio", 0, 0, "voices")


def test_cast_voices_completed_step_returns_saved_mapping(tmp_path):
    state = make_state(tmp_path)
    first = cast_voices({"characters": [{"name": "Mara"}]}, state)
    saved = state.step_path("audio", 0, 0, "voices").read_bytes()

    assert cast_voices({"characters": []}, state) == first
    assert state.step_path("audio", 0, 0, "voices").read_bytes() == saved


def test_cast_voices_recovers_from_corrupt_existing_file(tmp_path):
    state = make_state(tmp_path)
    path = state.step_path("audio", 0, 0, "voices")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")

    voices = cast_voices({"characters": [{"name": "Mara"}]}, state)

    assert set(voices) == {"Mara", "narrator"}
    assert json.loads(path.read_text(encoding="utf-8")) == voices


def test_create_engine_always_selects_qwen3tts(tmp_path):
    assert isinstance(create_engine(make_config(tmp_path)), Qwen3TtsEngine)


def test_cast_voices_completed_step_adds_characters_new_to_the_bible(tmp_path):
    state = make_state(tmp_path)
    first = cast_voices({"characters": [{"name": "Mara"}]}, state)

    later = cast_voices(
        {"characters": [
            {"name": "Mara"},
            {"name": "The System", "voice_description": "Crisp synthetic voice."},
        ]},
        state,
    )

    assert later["Mara"] == first["Mara"]
    assert later["The System"] == {
        "qwen3_voice": "voices/the system.wav",
        "description": "Crisp synthetic voice.",
    }
    saved = json.loads(state.step_path("audio", 0, 0, "voices").read_text(encoding="utf-8"))
    assert saved == later
