"""Fixed names (canon), dead characters in chapter plans, and scare quotes."""

from types import SimpleNamespace

import pytest

from storyai.chapter_plan import dead_characters
from storyai.config import Config, ConfigError, _parse_canon
from storyai.dialogue_parse import CastIndex, parse_prose, text_preserved
from storyai.metrics import canon_misses, canon_text
from storyai.writer import Writer
from tests.test_adaptive_pipeline import BIBLE, CHAPTER_PLAN, ScriptedLLM, make, outline_of


# ---------------------------------------------------------------- canon

def test_canon_parses_and_renders():
    canon = _parse_canon([
        {"name": "Janitor", "never": ["Custodian"], "about": "Daniel's class"},
        {"name": "Paladin", "never": "Paragon"},
        "Mop of Destiny",
    ])
    assert canon == (
        ("Janitor", ("Custodian",), "Daniel's class"),
        ("Paladin", ("Paragon",), ""),
        ("Mop of Destiny", (), ""),
    )
    config = SimpleNamespace(canon=canon)
    assert canon_text(config) == (
        "Janitor (Daniel's class; never Custodian); Paladin (never Paragon); Mop of Destiny"
    )
    with pytest.raises(ConfigError):
        _parse_canon([{"never": ["x"]}])
    with pytest.raises(ConfigError):
        _parse_canon("Janitor")


def test_canon_misses_whole_words_only():
    config = SimpleNamespace(canon=(("Janitor", ("Custodian",), ""),))
    text = "The custodian waved. Custodians unite! A Custodian-class hero. custodian."
    assert canon_misses(config, text) == [("Custodian", "Janitor", 2)]


def test_scene_checks_flag_canon_words():
    config = SimpleNamespace(
        avoid_phrases=(), avoid_patterns=(), filter_max_per_1k=99.0, simile_max_per_1k=99.0,
        thought_run_max=0, feeling_repeat_max=0, cross_chapter_repeats=False,
        min_scene_dialogue=0.0, canon=(("Paladin", ("Paragon",), "Marcus's class"),),
    )
    blocks = [{"kind": "narration", "speaker": "Daniel", "text": "The Paragon posed.",
               "break_before": True}]
    issues = Writer._scene_checks(SimpleNamespace(config=config), blocks, {}, 100, 1)
    assert any("'Paragon' appears 1 time(s); the fixed name is 'Paladin'" in i for i in issues)


def test_canon_and_flash_attention_load_from_config(tmp_path):
    config, _ = make(
        tmp_path, None,
        canon=[{"name": "Janitor", "never": ["Custodian"]}], llm_flash_attn=True,
    )
    assert config.canon == (("Janitor", ("Custodian",), ""),)
    assert config.llm_flash_attn is True


# ---------------------------------------------------------------- dead characters

def test_dead_characters_from_ledger():
    ledger = {"characters": [
        {"name": "Marcus Thorne", "where": "Mechanical Nest (Deceased)", "condition": "Dead"},
        {"name": "Sarah", "where": "vault", "condition": "bruised"},
        {"name": "Old Bob", "condition": "killed by the drone"},
    ]}
    assert dead_characters(ledger) == ["Marcus Thorne", "Old Bob"]
    assert dead_characters(None) == [] and dead_characters({"characters": "x"}) == []


def test_chapter_plan_rejects_a_dead_character(tmp_path):
    llm = ScriptedLLM(complete_json=[("Plan the scenes of chapter 2", CHAPTER_PLAN)])
    config, state = make(tmp_path, llm)
    ledger = {"characters": [{"name": "Sarah", "condition": "dead"}]}
    with pytest.raises(ValueError, match="Sarah 'Slayer' Vance, who is dead"):
        Writer(config, state, llm).plan_chapter(1, 2, outline_of(3), BIBLE, ledger=ledger)
    prompt = llm.prompts("json")[0]
    assert "Dead (they never appear alive again" in prompt
    assert "Sarah 'Slayer' Vance" in prompt


def test_chapter_plan_prompt_lists_canon(tmp_path):
    llm = ScriptedLLM(complete_json=[("Plan the scenes of chapter 2", CHAPTER_PLAN)])
    config, state = make(tmp_path, llm, canon=[{"name": "Janitor", "never": ["Custodian"]}])
    Writer(config, state, llm).plan_chapter(1, 2, outline_of(3), BIBLE)
    assert "Fixed names, always exactly these words: Janitor (never Custodian)" in (
        llm.prompts("json")[0]
    )


# ---------------------------------------------------------------- scare quotes

CAST = CastIndex.from_characters(
    [{"name": "Daniel Hayes", "role": "protagonist"}, {"name": "Mina", "role": "ally"},
     {"name": "The System", "role": "game system"}],
    "Daniel Hayes",
)


@pytest.mark.parametrize("prose", [
    'The screen stayed in my vision, the "Janitor" status hovering there.',
    'I cleaned up after his "content." Then he left.',
    'He called it "a win-win" and grinned.',
])
def test_scare_quotes_stay_in_the_narration(prose):
    result = parse_prose(prose, CAST)
    assert [b["kind"] for b in result.blocks] == ["narration"]
    assert result.unresolved == [] and text_preserved(prose, result.blocks, CAST)


@pytest.mark.parametrize("prose, spoken", [
    ('I yelled "Run" and ducked.', "Run"),
    ('She looked at me. "Run"', "Run"),
    ('[Mina] "Move," she said.', "Move,"),
    ('I said, "fine" and left.', "fine"),
    ('The kid stared. "Why?"', "Why?"),
])
def test_speech_is_still_speech(prose, spoken):
    result = parse_prose(prose, CAST)
    assert spoken in [b["text"] for b in result.blocks if b["kind"] == "dialogue"]


def test_windows_need_a_marker_and_keep_their_speaker():
    result = parse_prose('[The System] "Quest complete." I groaned.', CAST)
    window = result.blocks[0]
    assert window["speaker"] == "The System" and window.get("window") is True
    # A labeller answer (no marker) never makes a window.
    unmarked = parse_prose('Then a voice. "Quest complete."', CAST)
    assert not any(b.get("window") for b in unmarked.blocks)
