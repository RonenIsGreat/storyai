"""Unit tests for storyai.voices (deterministic Kokoro preset casting).

``parse_description`` / ``score_preset`` are pure and tested directly.
``cast_voices`` is tested against a tmp output tree (fresh state, resume
guard, cross-book stability). The engine factory is tested with a fake
``storyai.tts`` module injected via ``mock.patch.dict(sys.modules, ...)``
so no real TTS code is needed.
"""

import json
import sys
import types
from unittest import mock

import pytest
import yaml

from storyai.config import Config
from storyai.state import RunState, write_json
from storyai.voices import (
    KOKORO_PRESETS,
    NARRATOR_PRESET,
    TtsEngine,
    cast_voices,
    create_engine,
    parse_description,
    score_preset,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def make_config(tmp_path, tts_engine="kokoro") -> Config:
    data = {
        "premise": "A lighthouse keeper discovers the light holds back something old.",
        "genre": "literary fantasy",
        "tone": "atmospheric",
        "audience": "adult readers",
        "num_books": 1,
        "chapters_per_book": 3,
        "words_per_chapter": 900,
        "pov": "third person limited",
        "llm_url": "http://localhost:5001/v1",
        "tts_engine": tts_engine,
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return Config.load(path)


def make_state(tmp_path) -> RunState:
    return RunState(root=tmp_path / "output", config=make_config(tmp_path))


def bible_with(characters):
    return {"world": "Veth", "rules": ["r"], "themes": ["duty"], "characters": characters}


FIXTURE_BIBLE = bible_with(
    [
        {"name": "Mara", "role": "protagonist", "voice_description": "a warm young woman, calm"},
        {"name": "Old Fen", "role": "mentor", "voice_description": "an elderly male, deep voice"},
        {"name": "Pip", "role": "sidekick", "voice_description": "someone with a raspy tone"},
    ]
)


# ---------------------------------------------------------------------------
# parse_description
# ---------------------------------------------------------------------------


def test_parse_description_young_man_deep():
    parsed = parse_description("a young man with a deep voice")
    assert parsed["gender"] == "male"
    assert parsed["age"] == "young"
    assert "deep" in parsed["styles"]


def test_parse_description_elderly_woman_calm():
    parsed = parse_description("an elderly woman, calm")
    assert parsed["gender"] == "female"
    assert parsed["age"] == "older"
    assert "calm" in parsed["styles"]


def test_parse_description_no_gender_words():
    parsed = parse_description("someone with a raspy tone")
    assert parsed["gender"] is None
    assert parsed["age"] is None
    assert "raspy" in parsed["styles"]


def test_parse_description_her_inside_word_never_matches():
    # "her" as a substring must not count as a female signal.
    parsed = parse_description("a young man, hereditary traits, deep")
    assert parsed["gender"] == "male"


# ---------------------------------------------------------------------------
# score_preset
# ---------------------------------------------------------------------------


def test_score_preset_gender_mismatch_ineligible():
    parsed = parse_description("a young woman, calm")
    meta = KOKORO_PRESETS["OLIVER"]  # male
    assert score_preset(meta, parsed) == -1


def test_score_preset_age_and_style_points():
    parsed = parse_description("a young man, bright")
    meta = KOKORO_PRESETS["OLIVER"]  # male/young/bright+youthful
    assert score_preset(meta, parsed) == 2 + 1  # age match + shared "bright"


# ---------------------------------------------------------------------------
# cast_voices
# ---------------------------------------------------------------------------


def test_cast_voices_deterministic_identical_descriptions(tmp_path):
    bible = bible_with(
        [
            {"name": "A", "role": "x", "voice_description": "a warm young woman, calm"},
            {"name": "B", "role": "y", "voice_description": "a warm young woman, calm"},
        ]
    )
    state = make_state(tmp_path)
    mapping = cast_voices(bible, state)

    # Identical descriptions must NOT collapse onto one shared real voice:
    # each character gets a distinct ``kokoro_voice`` (uniqueness), even
    # though the mapping itself stays deterministic.
    assert mapping["A"]["kokoro_voice"] != mapping["B"]["kokoro_voice"]

    # Two fresh-state runs give identical mappings.
    state2 = RunState(root=tmp_path / "output2", config=make_config(tmp_path))
    mapping2 = cast_voices(bible, state2)
    assert mapping == mapping2


def test_cast_voices_gender_never_mismatched(tmp_path):
    bible = bible_with(
        [
            {"name": "F1", "role": "x", "voice_description": "a warm young woman"},
            {"name": "F2", "role": "x", "voice_description": "an older female mentor, calm"},
            {"name": "M1", "role": "x", "voice_description": "a young man, bright"},
            {"name": "M2", "role": "x", "voice_description": "an elderly male, deep voice"},
        ]
    )
    state = make_state(tmp_path)
    mapping = cast_voices(bible, state)
    assert KOKORO_PRESETS[mapping["F1"]["preset"]]["gender"] == "female"
    assert KOKORO_PRESETS[mapping["F2"]["preset"]]["gender"] == "female"
    assert KOKORO_PRESETS[mapping["M1"]["preset"]]["gender"] == "male"
    assert KOKORO_PRESETS[mapping["M2"]["preset"]]["gender"] == "male"


def test_cast_voices_idempotent_second_run_unchanged(tmp_path):
    state = make_state(tmp_path)
    first = cast_voices(FIXTURE_BIBLE, state)
    path = state.step_path("audio", 0, 0, "voices")
    bytes_before = path.read_bytes()

    second = cast_voices(FIXTURE_BIBLE, state)

    assert second == first
    assert path.read_bytes() == bytes_before  # no re-scoring, file untouched


def test_cast_voices_narrator_always_present(tmp_path):
    state = make_state(tmp_path)
    mapping = cast_voices(FIXTURE_BIBLE, state)
    assert mapping["narrator"] == {
        "engine": "kokoro",
        "preset": NARRATOR_PRESET,
        "kokoro_voice": "am_michael",
        "qwen3_voice": "voices/narrator.wav",
        "description": "adult male narrator with a calm, steady delivery and a naturally low-to-mid pitch",
    }


def test_cast_voices_cross_book_stability_keeps_existing(tmp_path):
    state = make_state(tmp_path)
    path = state.step_path("audio", 0, 0, "voices")
    # Pre-existing voices.json from an earlier book (no state.json entry).
    write_json(
        path,
        {
            "Mara": {
                "engine": "kokoro",
                "preset": "AMY",
                "kokoro_voice": "af_heart",
                "description": "original description from book one",
            },
            "narrator": {
                "engine": "kokoro",
                "preset": NARRATOR_PRESET,
                "kokoro_voice": "am_michael",
                "description": "fixed neutral narrator",
            },
        },
    )

    new_bible = bible_with(
        [
            # Matching-gender description: no conflict, so the existing
            # entry must be kept (a gender mismatch would re-cast it).
            {"name": "Mara", "role": "protagonist", "voice_description": "a warm young woman, calm"},
            {"name": "New Kid", "role": "sidekick", "voice_description": "a bright young woman"},
        ]
    )
    mapping = cast_voices(new_bible, state)

    # Mara keeps her original preset despite the different description.
    assert mapping["Mara"]["preset"] == "AMY"
    assert mapping["Mara"]["description"] == "original description from book one"
    # The new character is scored fresh (female, young).
    assert KOKORO_PRESETS[mapping["New Kid"]["preset"]]["gender"] == "female"
    assert KOKORO_PRESETS[mapping["New Kid"]["preset"]]["age"] == "young"
    assert state.is_done("audio", 0, 0, "voices")


def test_cast_voices_no_two_characters_share_a_voice(tmp_path):
    """No two characters (including the narrator) share a real voice ID.

    Several descriptions that all score the same top presets must still
    yield pairwise-distinct ``kokoro_voice`` values: when a character's
    best preset's real voice is already taken, the next-best free one wins.
    """
    bible = bible_with(
        [
            {"name": "W1", "role": "x", "voice_description": "a warm young woman, calm"},
            {"name": "W2", "role": "x", "voice_description": "a warm young woman, calm"},
            {"name": "W3", "role": "x", "voice_description": "a warm young woman, calm"},
            {"name": "W4", "role": "x", "voice_description": "a warm young woman, calm"},
            {"name": "M1", "role": "x", "voice_description": "a young man, bright"},
            {"name": "M2", "role": "x", "voice_description": "a young man, bright"},
            {"name": "M3", "role": "x", "voice_description": "a young man, bright"},
        ]
    )
    state = make_state(tmp_path)
    mapping = cast_voices(bible, state)

    voices = [entry["kokoro_voice"] for entry in mapping.values()]
    assert len(voices) == len(set(voices)), voices
    # Every voice is a valid real Kokoro voice ID.
    assert set(voices) <= REAL_A_VOICES
    # The narrator keeps its fixed voice.
    assert mapping["narrator"]["kokoro_voice"] == "am_michael"


def test_cast_voices_gender_never_mismatched_even_when_existing(tmp_path):
    """An existing entry whose gender contradicts the new description is re-cast.

    Cross-book stability keeps existing entries, but a gender mismatch is a
    conflict: the character must be re-cast to a preset matching the
    current description's gender.
    """
    state = make_state(tmp_path)
    path = state.step_path("audio", 0, 0, "voices")
    # Pre-existing voices.json from an earlier book (no state.json entry):
    # Mara was cast as a female voice back then.
    write_json(
        path,
        {
            "Mara": {
                "engine": "kokoro",
                "preset": "AMY",
                "kokoro_voice": "af_heart",
                "description": "original description from book one",
            },
        },
    )

    new_bible = bible_with(
        [
            {"name": "Mara", "role": "protagonist", "voice_description": "an elderly male, deep voice"},
        ]
    )
    mapping = cast_voices(new_bible, state)

    # The conflicting existing entry is re-cast: the resulting preset is
    # male (matching the new description), not the kept female one.
    assert KOKORO_PRESETS[mapping["Mara"]["preset"]]["gender"] == "male"
    assert mapping["Mara"]["kokoro_voice"] == KOKORO_PRESETS[mapping["Mara"]["preset"]]["kokoro_voice"]
    assert state.is_done("audio", 0, 0, "voices")


def test_cast_voices_keeps_existing_when_no_conflict(tmp_path):
    """A matching-gender existing entry with a free voice ID is kept unchanged.

    Documents the cross-book stability rule that must survive the
    uniqueness/gender fix: no conflict means the entry is untouched.
    """
    state = make_state(tmp_path)
    path = state.step_path("audio", 0, 0, "voices")
    # Pre-existing voices.json from an earlier book (no state.json entry):
    # Mara was cast as a female voice back then.
    write_json(
        path,
        {
            "Mara": {
                "engine": "kokoro",
                "preset": "AMY",
                "kokoro_voice": "af_heart",
                "description": "original description from book one",
            },
        },
    )

    new_bible = bible_with(
        [
            {"name": "Mara", "role": "protagonist", "voice_description": "a warm young woman, calm"},
            {"name": "Old Fen", "role": "mentor", "voice_description": "an elderly male, deep voice"},
        ]
    )
    mapping = cast_voices(new_bible, state)

    # Mara's existing entry is kept verbatim (same preset, voice and
    # original description).
    assert mapping["Mara"] == {
        "engine": "kokoro",
        "preset": "AMY",
        "kokoro_voice": "af_heart",
        "description": "original description from book one",
    }
    # The new character is scored fresh (male, older).
    assert KOKORO_PRESETS[mapping["Old Fen"]["preset"]]["gender"] == "male"
    assert KOKORO_PRESETS[mapping["Old Fen"]["preset"]]["age"] == "older"
    assert state.is_done("audio", 0, 0, "voices")


# ---------------------------------------------------------------------------
# Real-voice mapping invariants
# ---------------------------------------------------------------------------


#: The 20 real American-English ("a") Kokoro voice IDs.
REAL_A_VOICES = {
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
}


def test_every_preset_maps_to_a_real_american_english_voice():
    """Every preset maps to a real American-English Kokoro voice ID.

    The voice ID format is ``a{f|m}_name``: prefix ``a`` = American English,
    second letter ``f``/``m`` = female/male.
    """
    voices = {meta["kokoro_voice"] for meta in KOKORO_PRESETS.values()}
    assert voices <= REAL_A_VOICES
    for name, meta in KOKORO_PRESETS.items():
        expected = "f" if meta["gender"] == "female" else "m"
        assert meta["kokoro_voice"][1] == expected, name
    assert KOKORO_PRESETS[NARRATOR_PRESET]["kokoro_voice"] == "am_michael"


def test_cast_voices_stale_entries_are_recast(tmp_path):
    """A voices.json entry lacking ``kokoro_voice`` is dropped and re-cast.

    The stale entry predates the real-voice fix; cast_voices must not keep
    it (it would have no valid voice to synthesize with) but re-score the
    character fresh. The step is NOT marked done, so the resume guard does
    not short-circuit and the stale file is actually re-processed.
    """
    state = make_state(tmp_path)
    path = state.step_path("audio", 0, 0, "voices")
    write_json(
        path,
        {
            "Mara": {
                "engine": "kokoro",
                "preset": "AMY",
                "description": "stale entry from before the kokoro_voice fix",
            },
        },
    )
    assert not state.is_done("audio", 0, 0, "voices")

    mapping = cast_voices(FIXTURE_BIBLE, state)

    # Mara got a fresh assignment with a valid real voice ID.
    assert mapping["Mara"]["kokoro_voice"] in REAL_A_VOICES
    assert mapping["Mara"]["kokoro_voice"] == KOKORO_PRESETS[mapping["Mara"]["preset"]]["kokoro_voice"]
    assert mapping["Mara"]["qwen3_voice"] == "voices/mara.wav"
    # The saved file matches and the step is now done.
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == mapping
    assert state.is_done("audio", 0, 0, "voices")


# ---------------------------------------------------------------------------
# Engine factory
# ---------------------------------------------------------------------------


def _fake_tts_module():
    fake = types.ModuleType("storyai.tts")

    class KokoroEngine(TtsEngine):
        def __init__(self, config):
            self.config = config

        def synthesize(self, text, voice_ref, out_path):
            pass

    class Qwen3TtsEngine(TtsEngine):
        def __init__(self, config):
            self.config = config

        def synthesize(self, text, voice_ref, out_path):
            pass

    fake.KokoroEngine = KokoroEngine
    fake.Qwen3TtsEngine = Qwen3TtsEngine
    return fake


def test_create_engine_selects_kokoro(tmp_path):
    config = make_config(tmp_path, tts_engine="kokoro")
    with mock.patch.dict(sys.modules, {"storyai.tts": _fake_tts_module()}):
        engine = create_engine(config)
    assert type(engine).__name__ == "KokoroEngine"
    assert isinstance(engine, TtsEngine)


def test_create_engine_selects_qwen3tts(tmp_path):
    config = make_config(tmp_path, tts_engine="qwen3tts")
    with mock.patch.dict(sys.modules, {"storyai.tts": _fake_tts_module()}):
        engine = create_engine(config)
    assert type(engine).__name__ == "Qwen3TtsEngine"


def test_create_engine_rejects_unknown_engine(tmp_path):
    from dataclasses import replace

    config = replace(make_config(tmp_path), tts_engine="bogus")
    with mock.patch.dict(sys.modules, {"storyai.tts": _fake_tts_module()}):
        with pytest.raises(ValueError, match="kokoro, qwen3tts"):
            create_engine(config)


# ---------------------------------------------------------------------------
# Done-When
# ---------------------------------------------------------------------------


def test_cast_voices_fixture_bible_produces_voices_json(tmp_path):
    state = make_state(tmp_path)
    mapping = cast_voices(FIXTURE_BIBLE, state)

    path = tmp_path / "output" / "series" / "voices.json"
    assert path.is_file()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == mapping
    assert state.is_done("audio", 0, 0, "voices")

    for name in ("Mara", "Old Fen", "Pip", "narrator"):
        entry = saved[name]
        assert entry["engine"] == "kokoro"
        assert entry["preset"] in KOKORO_PRESETS
        assert isinstance(entry["description"], str)
        assert entry["qwen3_voice"] == f"voices/{name.lower()}.wav"


# --- T-VF-012 tests ---


def test_cast_voices_corrupt_existing_file_recovers(tmp_path):
    """A corrupt (invalid-JSON) existing voices.json is treated as empty."""
    state = make_state(tmp_path)
    path = state.step_path("audio", 0, 0, "voices")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{not valid json", encoding="utf-8")

    # cast_voices is deterministic (no LLM); the corrupt file must not
    # crash the step — it is recovered as an empty existing mapping.
    mapping = cast_voices(FIXTURE_BIBLE, state)

    # All fixture characters plus the narrator are (re)assigned.
    assert set(mapping) == {"Mara", "Old Fen", "Pip", "narrator"}
    assert mapping["narrator"]["preset"] == NARRATOR_PRESET
    # The saved file is now valid JSON matching the returned mapping.
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == mapping
    assert state.is_done("audio", 0, 0, "voices")
