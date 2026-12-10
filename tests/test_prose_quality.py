"""Tests for the prose-quality changes: config knobs, sampling, scene prompt
character cards / lookahead / length range, and the metrics tool."""

import json
import sys
import types
from unittest.mock import Mock

import pytest
import yaml

from storyai import metrics
from storyai.config import Config, ConfigError
from storyai.llm import LLMClient
from storyai.state import RunState
from storyai.scene_prompt import _character_mentioned
from storyai.writer import Writer


BASE = {
    "premise": "An office worker wakes inside a deadly game show.",
    "genre": "LitRPG",
    "tone": "irreverent",
    "audience": "adults",
    "num_books": 1,
    "book_length": {
        "target_words": 1800,
        "chapters": {"min": 2, "max": 2},
        "chapter_words": {"min": 450, "typical": 900, "max": 1800},
    },
    "pov": "Strict first person, in Daniel Hayes's voice.",
    "llm_model_path": "C:/models/model.gguf",
    "review": {"enabled": False},
    "tts": {"label_emotions": False},
}


def write_config(tmp_path, **extra):
    data = dict(BASE, **extra)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


def bible():
    return {
        "world": "Earth, now a game.",
        "rules": ["Respawn costs memories"],
        "themes": ["spectacle"],
        "characters": [
            {
                "name": "Daniel Hayes",
                "role": "protagonist",
                "personality": "Deadpan, petty, quietly brave",
                "wants": "To go home",
                "voice_description": "TTS-ONLY raspy male voice",
            },
            {
                "name": "Sarah 'Slayer' Vance",
                "role": "rival/ally",
                "aliases": ["Sarah"],
                "personality": "Blunt, competitive",
                "speech_style": "Short orders, lots of insults",
                "voice_description": "TTS-ONLY sharp female voice",
            },
            {
                "name": "Old Fen",
                "role": "mentor",
                "voice_description": "Gravelly drawl",
            },
            {
                "name": "The System",
                "role": "game system announcer",
                "voice_description": "Bright synthetic voice",
            },
        ],
    }


def scene_json(text="I ran.", speaker="Daniel Hayes"):
    return json.dumps(
        {"blocks": [{"kind": "narration", "speaker": speaker, "text": text,
                     "break_before": True, "emotion": "neutral"}]}
    )


def make_writer(tmp_path, **config_extra):
    config = Config.load(write_config(tmp_path, **config_extra))
    state = RunState(root=tmp_path / "output", config=config)
    llm = Mock()
    llm.complete.return_value = scene_json()
    return Writer(config, state, llm), llm


BEATS = [
    "Sarah mocks Daniel's class while he finds a hidden path.",
    "Scavengers attack and Daniel turns their weapons into rubber chickens.",
    "Daniel walks past an old door.",
]


def outline():
    return {
        "number": 1,
        "title": "The Industrial Zone",
        "summary": "Daniel and Sarah enter the Industrial Zone.",
        "scenes": [{"summary": beat} for beat in BEATS],
    }


# --- config -----------------------------------------------------------------


def test_config_defaults_for_new_keys(tmp_path):
    config = Config.load(write_config(tmp_path))
    assert config.tense == "past tense"
    assert config.dialogue_share == 0.35
    assert config.draft_temperature == 0.8
    assert config.draft_min_p == 0.05
    assert config.draft_repeat_penalty == 1.05


def test_config_reads_and_round_trips_new_keys(tmp_path):
    path = write_config(
        tmp_path,
        tense="present tense",
        dialogue_share=0.4,
        sampling={"temperature": 0.7, "min_p": 0.1},
    )
    config = Config.load(path)
    assert config.tense == "present tense"
    assert config.dialogue_share == 0.4
    assert config.draft_temperature == 0.7
    assert config.draft_min_p == 0.1
    assert config.draft_repeat_penalty == 1.05
    out = tmp_path / "round.yaml"
    config.dump(out)
    assert Config.load(out) == config


@pytest.mark.parametrize(
    "extra",
    [
        {"dialogue_share": 1.5},
        {"dialogue_share": "lots"},
        {"tense": ""},
        {"sampling": {"temperature": 5}},
        {"sampling": {"top_k": 40}},
        {"sampling": "hot"},
    ],
)
def test_config_rejects_bad_new_keys(tmp_path, extra):
    with pytest.raises(ConfigError):
        Config.load(write_config(tmp_path, **extra))


# --- LLM sampling -----------------------------------------------------------


def _native_client(tmp_path, monkeypatch):
    model_path = tmp_path / "model.gguf"
    model_path.write_bytes(b"x")
    fake = types.ModuleType("llama_cpp")
    fake.llama_supports_gpu_offload = Mock(return_value=True)
    native = Mock()
    native.create_chat_completion.return_value = {
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]
    }
    fake.Llama = Mock(return_value=native)
    torch = types.ModuleType("torch")
    torch.cuda = Mock()
    torch.cuda.is_available.return_value = True
    monkeypatch.setitem(sys.modules, "llama_cpp", fake)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return LLMClient(model_path, context_size=4096), native


def test_complete_passes_min_p_and_repeat_penalty(tmp_path, monkeypatch):
    client, native = _native_client(tmp_path, monkeypatch)
    client.complete("hi", temperature=0.7, min_p=0.05, repeat_penalty=1.1)
    kwargs = native.create_chat_completion.call_args.kwargs
    assert kwargs["temperature"] == 0.7
    assert kwargs["min_p"] == 0.05
    assert kwargs["repeat_penalty"] == 1.1


def test_complete_omits_sampling_extras_by_default(tmp_path, monkeypatch):
    client, native = _native_client(tmp_path, monkeypatch)
    client.complete("hi")
    kwargs = native.create_chat_completion.call_args.kwargs
    assert "min_p" not in kwargs
    assert "repeat_penalty" not in kwargs


# --- character presence -------------------------------------------------------


def test_character_mentioned_by_name_part_alias_and_full_name():
    cast = bible()["characters"]
    daniel, sarah, fen, system = cast
    assert _character_mentioned(daniel, "Daniel ducks.")
    assert _character_mentioned(sarah, "Sarah laughs.")
    assert _character_mentioned(sarah, "The Slayer is here.")
    assert _character_mentioned(system, "the system announces a trial")
    # Generic name parts and lower-case words don't count.
    assert not _character_mentioned(fen, "an old door")
    assert not _character_mentioned(daniel, "a daniel-less room")
    assert not _character_mentioned(sarah, "Sarahs")


# --- scene prompt -------------------------------------------------------------


def prompts_for(tmp_path, **config_extra):
    writer, llm = make_writer(tmp_path, **config_extra)
    writer.write_chapter(1, 1, outline(), bible())
    return [call.args[0] for call in llm.complete.call_args_list], llm


def test_scene_prompt_sends_character_cards_not_tts_voice(tmp_path):
    prompts, _ = prompts_for(tmp_path)
    first = prompts[0]
    cards = first.split("CHARACTERS IN THIS SCENE\n", 1)[1].split("\n\nEARLIER CHAPTERS", 1)[0]
    assert "Sarah 'Slayer' Vance (rival/ally)" in cards
    assert "Talks like: Short orders, lots of insults" in cards
    assert "Daniel Hayes (protagonist)" in cards
    assert "Personality: Deadpan, petty, quietly brave" in cards
    assert "TTS-ONLY" not in cards
    assert "Old Fen" not in cards


def test_scene_prompt_always_includes_first_person_pov_character(tmp_path):
    writer, llm = make_writer(tmp_path)
    entry = dict(outline(), summary="", scenes=[{"summary": "Scavengers walk past an old door."}])
    writer.write_chapter(1, 1, entry, bible())
    cards = llm.complete.call_args.args[0].split("CHARACTERS IN THIS SCENE\n", 1)[1]
    cards = cards.split("\n\nEARLIER CHAPTERS", 1)[0]
    # Nobody is named in the scene, but the first-person narrator is always on.
    assert "Daniel Hayes (protagonist)" in cards
    assert "Old Fen" not in cards  # "an old door" is not Old Fen
    assert "Sarah" not in cards


def test_scene_prompt_has_chapter_position_next_beat_and_hook(tmp_path):
    prompts, _ = prompts_for(tmp_path)
    assert "Chapter 1: The Industrial Zone" in prompts[0]
    assert "What happens in this chapter: Daniel and Sarah enter the Industrial Zone." in prompts[0]
    assert "This is scene 1 of 3." in prompts[0]
    assert "The next scene will be: " + BEATS[1] in prompts[0]
    assert "This is scene 3 of 3." in prompts[2]
    assert "This is the last scene of the chapter." in prompts[2]
    assert "The next scene will be" not in prompts[2]


def test_scene_prompt_length_range_and_dialogue_target(tmp_path):
    prompts, _ = prompts_for(tmp_path, dialogue_share=0.4)
    # 900 words / 3 scenes = 300; range 60-130%.
    assert "Target length: about 300 words. Anywhere from 180 to 390 words is fine." in prompts[0]
    assert "never pad" in prompts[0]
    assert "Aim for about 40% of the words to be spoken" in prompts[0]
    assert "Tense: past tense" in prompts[0]


def test_scene_prompt_asks_for_speaker_markers_including_pov(tmp_path):
    prompts, _ = prompts_for(tmp_path)
    assert "Write the scene as plain prose" in prompts[0]
    assert "Use [Daniel Hayes] for Daniel Hayes's own spoken lines." in prompts[0]
    assert '[The System] "Achievement unlocked' in prompts[0]
    assert "write out exactly what the window says" in prompts[0]
    assert "Return ONLY a JSON object" not in prompts[0]


def test_scene_drafting_uses_config_sampling(tmp_path):
    _, llm = prompts_for(
        tmp_path, sampling={"temperature": 0.75, "min_p": 0.08, "repeat_penalty": 1.1}
    )
    kwargs = llm.complete.call_args_list[0].kwargs
    assert kwargs["temperature"] == 0.75
    assert kwargs["min_p"] == 0.08
    assert kwargs["repeat_penalty"] == 1.1


# --- metrics --------------------------------------------------------------------


def test_measure_text_counts_dialogue_and_tics():
    text = '"Run," Sarah said. I felt sick. It was like a bad dream. I wanted out. I saw it.'
    result = metrics.measure_text("ch", text, avoid=["bad dream"])
    assert result.words == 18
    assert result.dialogue_words == 1
    assert result.tics == {"I felt": 1, "I wanted": 1, "like a": 1}
    assert result.filter_hits == 2  # I felt, I saw
    assert result.avoid_hits == {"bad dream": 1}


def test_measure_blocks_uses_exact_dialogue_split():
    store = {
        "0": {"blocks": [
            {"kind": "narration", "text": "I felt the floor shake."},
            {"kind": "dialogue", "text": "Get down now"},
        ]}
    }
    result = metrics.measure_blocks("ch", store)
    assert result.words == 8
    assert result.dialogue_words == 3
    assert result.tics["I felt"] == 1


def test_metrics_cli_reports_folder(tmp_path, capsys):
    chapters = tmp_path / "chapters"
    chapters.mkdir()
    (chapters / "chapter_01.md").write_text('"Hi," I said. I felt fine.', encoding="utf-8")
    (chapters / "chapter_01.summary.md").write_text("ignored summary", encoding="utf-8")
    (chapters / "chapter_02.md").write_text("I wanted pizza like a fool.", encoding="utf-8")
    config_path = write_config(tmp_path, avoid_phrases=["pizza"])
    assert metrics.main([str(chapters), "--config", str(config_path)]) == 0
    out = capsys.readouterr().out
    assert "chapter_01" in out and "chapter_02" in out and "TOTAL" in out
    assert "summary" not in out
    assert "Dialogue target: 35%" in out
    assert "'pizza' x1" in out


def test_metrics_cli_errors_without_chapters(tmp_path, capsys):
    assert metrics.main([str(tmp_path)]) == 1
