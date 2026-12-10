"""Tests for adaptive planning, scene cards, prose drafting, review, emotion
labels and the rolling ledger (config, state, planner, writer, main)."""

import json
import os
from pathlib import Path

import pytest
import yaml

from storyai import main
from storyai.config import Config, ConfigError
from storyai.config import chapter_count_range
from storyai.planner import (
    Planner, normalize_targets, rebalance_targets, validate_adaptive_outline,
)
from storyai.progress import ProgressReporter
from storyai.state import RunState, write_json
from storyai.writer import LEDGER_KEYS, Writer, _apply_ledger_delta


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Review cycles beyond the scene checks are switched off where a test
# covers only the scene checks (see test_review_cycles.py for those).
BASE = {
    "premise": "Earth becomes a game show.",
    "genre": "LitRPG",
    "tone": "irreverent",
    "audience": "adults",
    "num_books": 2,
    "pov": "Strict first person, in Daniel Hayes's voice.",
    "llm_model_path": "C:/models/model.gguf",
    "book_length": {
        "target_words": 3000,
        "per_book": {2: 2000},
        "chapters": {"min": 2, "max": 4},
        "chapter_words": {"min": 500, "typical": 1000, "max": 1500},
    },
    "review": {"enabled": False},
    "tts": {"label_emotions": False},
}

BIBLE = {
    "world": "Earth, now a game.",
    "rules": ["Respawn costs memories"],
    "themes": ["spectacle"],
    "characters": [
        {"name": "Daniel Hayes", "role": "protagonist", "personality": "deadpan",
         "voice_description": "raspy"},
        {"name": "Sarah 'Slayer' Vance", "role": "rival", "aliases": ["Sarah"],
         "voice_description": "sharp"},
        {"name": "The System", "role": "game system announcer", "voice_description": "synthetic"},
    ],
}


def write_config(tmp_path, **overrides):
    data = json.loads(json.dumps(BASE))
    for key, value in overrides.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return path


class ScriptedLLM:
    """Answers by prompt substring; records every call."""

    def __init__(self, complete=(), complete_json=()):
        self.complete_rules = list(complete)
        self.json_rules = list(complete_json)
        self.calls = []

    def _answer(self, rules, prompt, kind):
        self.calls.append((kind, prompt))
        for needle, answer in rules:
            if needle in prompt:
                if isinstance(answer, list):
                    if len(answer) > 1:
                        return answer.pop(0)
                    return answer[0]
                return answer(prompt) if callable(answer) else answer
        raise AssertionError(f"unexpected {kind} prompt: {prompt[:120]!r}")

    def complete(self, prompt, **kwargs):
        return self._answer(self.complete_rules, prompt, "complete")

    def complete_json(self, prompt, schema_validator=None, **kwargs):
        answer = self._answer(self.json_rules, prompt, "json")
        answer = json.loads(json.dumps(answer))
        if schema_validator is not None:
            schema_validator(answer)
        return answer

    def prompts(self, kind, needle=""):
        return [p for k, p in self.calls if k == kind and needle in p]


def make(tmp_path, llm, **overrides):
    config = Config.load(write_config(tmp_path, **overrides))
    state = RunState(root=tmp_path / "output", config=config)
    return config, state


VOICE_SAMPLE = (
    'The kettle clicked off. "Tea?" the man asked. "Always," I said. '
    "He poured it wrong, as usual."
)

SCENE_PROSE = (
    "I stepped into the warehouse.\n\n"
    '[Sarah] "You call that a plan?" Sarah said.\n\n'
    '[Daniel Hayes] "I call it a start," I said.'
)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_book_length_switches_on_adaptive_planning(tmp_path):
    config = Config.load(write_config(tmp_path))
    assert config.adaptive_planning
    assert config.chapters_per_book == 4  # chapters.max, for range checks
    assert config.words_per_chapter == 1000  # chapter_words.typical
    assert config.min_chapters == 2 and config.max_chapters == 4
    assert config.target_words_for_book(1) == 3000
    assert config.target_words_for_book(2) == 2000
    assert config.total_words == 5000
    assert config.total_chapters == 3 + 2
    out = tmp_path / "round.yaml"
    config.dump(out)
    assert Config.load(out) == config


def test_legacy_config_is_not_adaptive(tmp_path):
    config = Config.load(write_config(
        tmp_path, book_length=None, chapters_per_book=3, words_per_chapter=900
    ))
    assert not config.adaptive_planning
    assert config.target_words_for_book(1) == 2700
    assert config.total_chapters == 6


def test_legacy_config_still_requires_counts(tmp_path):
    with pytest.raises(ConfigError, match="chapters_per_book"):
        Config.load(write_config(tmp_path, book_length=None))


@pytest.mark.parametrize(
    "book_length, message",
    [
        ({"chapters": {"min": 2, "max": 4}}, "target_words is required"),
        ({"target_words": 3000, "chapters": {"min": 5, "max": 2}}, "min must not exceed"),
        ({"target_words": 3000, "chapter_words": {"min": 900, "typical": 500}}, "min <= typical"),
        ({"target_words": 100000, "chapters": {"min": 2, "max": 3},
          "chapter_words": {"min": 500, "typical": 1000, "max": 1500}}, "cannot be split"),
        ({"target_words": 3000, "bogus": 1}, "unknown book_length"),
        # 1-3 chapters of exactly 1000 words cannot come within 0% of 1500.
        ({"target_words": 1500, "chapters": {"min": 1, "max": 3},
          "chapter_words": {"min": 1000, "typical": 1000, "max": 1000},
          "tolerance": 0}, "no chapter count"),
    ],
)
def test_book_length_errors(tmp_path, book_length, message):
    with pytest.raises(ConfigError, match=message):
        Config.load(write_config(tmp_path, book_length=book_length))


def test_review_and_tts_sections(tmp_path):
    config = Config.load(write_config(
        tmp_path,
        review={"enabled": True, "max_revisions": 2, "min_scene_dialogue": 0.3},
        tts={"emotions": ["angry", "sad"], "narration_emotions": ["neutral"],
             "low_intensity": "neutral", "identity_threshold": 0.8},
        planning={"outline_review": False},
    ))
    assert config.review_enabled and config.max_revisions == 2
    assert config.min_scene_dialogue == 0.3
    assert config.tts_emotions == ("neutral", "angry", "sad")  # neutral always kept
    assert config.narration_emotions == ("neutral",)
    assert config.low_intensity == "neutral"
    assert config.identity_threshold == 0.8
    assert config.outline_review is False


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"tts": {"emotions": ["grumpy"]}}, "unknown emotion"),
        ({"tts": {"emotions": ["angry"], "narration_emotions": ["sad"]}}, "subset"),
        ({"tts": {"low_intensity": "quiet"}}, "low_intensity"),
        ({"review": {"max_revisions": 9}}, "max_revisions"),
        ({"review": {"enabled": "yes"}}, "true or false"),
        ({"review": {"typo": 1}}, "unknown review"),
    ],
)
def test_section_errors(tmp_path, extra, message):
    with pytest.raises(ConfigError, match=message):
        Config.load(write_config(tmp_path, **extra))


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def test_book_chapter_count_reads_the_outline(tmp_path):
    config = Config.load(write_config(tmp_path))
    state = RunState(root=tmp_path / "output", config=config)
    assert state.book_chapter_count(1) == 4  # no outline yet: the max
    write_json(state.step_path("plan", 1, 0, "outline"), {"chapters": [{}, {}, {}]})
    assert state.book_chapter_count(1) == 3
    steps = state.all_steps({1: 3, 2: 2})
    assert ("write", 1, 3, "chapter") in steps
    assert ("write", 1, 4, "chapter") not in steps
    assert ("write", 2, 2, "chapter") in steps
    assert ("write", 2, 3, "chapter") not in steps


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

BOOK_PLAN = {
    "synopsis": "Daniel survives the first trial because he spots a glitch.",
    "acts": [{"name": n, "summary": f"{n} happens."} for n in ("Hook", "Midpoint", "Climax")],
    "reveals": ["Midpoint: admins watch Daniel"],
    "subplots": ["Sarah rivalry"],
}


def outline_of(n, words=1000):
    return {
        "chapters": [
            {"number": i + 1, "title": f"Ch {i + 1}", "summary": f"Things happen {i + 1}.",
             "purpose": "Moves the plot.", "type": "action", "target_words": words,
             "end_hook": "A door opens."}
            for i in range(n)
        ]
    }


def test_chapter_count_range_uses_tolerance(tmp_path):
    # 3000 words, chapters of 500-1000: 3 to 6 chapters fit exactly.
    assert chapter_count_range(3000, 1, 10, 500, 1000, 0.0) == (3, 6)
    # 10% tolerance lets 2700..3300 count: still 3 (2700/1000) to 6 (3300/500).
    assert chapter_count_range(3000, 1, 10, 500, 1000, 0.10) == (3, 6)
    # 20%: 2400..3600 -> 3 to 7 chapters.
    assert chapter_count_range(3000, 1, 10, 500, 1000, 0.20) == (3, 7)
    # Clipped to the configured chapter limits.
    assert chapter_count_range(3000, 4, 5, 500, 1000, 0.10) == (4, 5)
    # The config exposes it per book (per_book override for book 2).
    config = Config.load(write_config(
        tmp_path,
        book_length={"target_words": 3000, "per_book": {2: 1500},
                     "chapters": {"min": 1, "max": 10},
                     "chapter_words": {"min": 500, "typical": 750, "max": 1000}},
    ))
    assert config.chapter_count_range(1) == (3, 6)
    assert config.chapter_count_range(2) == (2, 3)


def test_rebalance_targets_keeps_plan_within_tolerance():
    # 1000 written + 2 x 1000 planned = 3000: on budget, unchanged.
    assert rebalance_targets([1000, 1000], 1000, 3000, 500, 1500, 0.10) == [1000, 1000]
    # 1250 + 2000 = 3250: 8% over, inside 10%, unchanged.
    assert rebalance_targets([1000, 1000], 1250, 3000, 500, 1500, 0.10) == [1000, 1000]


def test_rebalance_targets_never_raises_targets_when_short():
    # Chapter 1 ran short (400 of 1000): the plan stays, no padding pressure.
    assert rebalance_targets([1000, 1000], 400, 3000, 500, 1500, 0.10) == [1000, 1000]
    assert rebalance_targets([1000, 1000], 0, 3000, 500, 1500, 0.10) == [1000, 1000]


def test_rebalance_targets_shrinks_when_over_budget():
    # Chapter 1 ran long (1800 of 1000): 1200 left for two chapters.
    assert rebalance_targets([1000, 1000], 1800, 3000, 500, 1500, 0.10) == [600, 600]
    # Proportions kept, never below the chapter minimum, never above the plan.
    result = rebalance_targets([600, 1200], 2000, 3000, 500, 1500, 0.10)
    assert result == [500, 500]  # 1000 left, already at the floor
    result = rebalance_targets([800, 1400], 1500, 3000, 500, 1500, 0.10)
    assert all(500 <= new <= old for new, old in zip(result, [800, 1400]))
    assert result[1] > result[0]
    # Nothing to rebalance.
    assert rebalance_targets([], 500, 3000, 500, 1500, 0.10) == []


def test_rebalance_outline_changes_only_remaining_chapters(tmp_path):
    config = Config.load(write_config(tmp_path))  # 3000 words, 500-1500, 10%
    outline = outline_of(3)  # 3 x 1000
    # On budget, or short: same object back.
    assert main._rebalance_outline(config, outline, 1, 2, 1000) is outline
    assert main._rebalance_outline(config, outline, 1, 2, 400) is outline
    # Chapter 1 came in at 1800 words: chapters 2-3 shrink, chapter 1 untouched.
    result = main._rebalance_outline(config, outline, 1, 2, 1800)
    assert [c["target_words"] for c in result["chapters"]] == [1000, 600, 600]
    assert [c["target_words"] for c in outline["chapters"]] == [1000, 1000, 1000]


def test_outline_chapter_count_must_fit_the_budget(tmp_path):
    llm = ScriptedLLM()
    config, state = make(tmp_path, llm, book_length={
        "target_words": 3000, "chapters": {"min": 1, "max": 8},
        "chapter_words": {"min": 500, "typical": 750, "max": 1000},
    })
    planner = Planner(config, state, llm)
    assert "between 3 and 6" in planner._outline_rules(1)
    check = planner._outline_validator(1)
    check(outline_of(3))
    check(outline_of(6))
    with pytest.raises(ValueError):
        check(outline_of(2))  # at most 2000 words: too short for 3000
    with pytest.raises(ValueError):
        check(outline_of(7))  # at least 3500 words: too long


def test_normalize_targets_fits_budget_and_limits():
    result = normalize_targets([800, 800, 3000, 200], 4000, 500, 1500)
    assert all(500 <= value <= 1500 for value in result)
    assert abs(sum(result) - 4000) <= 100
    assert result[2] == max(result)


def test_validate_adaptive_outline_checks_count_and_fields():
    validate_adaptive_outline(outline_of(3), 2, 4)
    with pytest.raises(ValueError):
        validate_adaptive_outline(outline_of(5), 2, 4)
    bad = outline_of(3)
    bad["chapters"][1]["type"] = "montage"
    with pytest.raises(ValueError, match="type"):
        validate_adaptive_outline(bad, 2, 4)


def test_book_plan_and_reviewed_outline(tmp_path):
    llm = ScriptedLLM(complete_json=[
        ("Plan book 1", BOOK_PLAN),
        ("Review this chapter outline", {"issues": ["Chapter 2 repeats chapter 1."]}),
        ("Revise the chapter outline", outline_of(3, words=2000)),
        ("Write the chapter outline", outline_of(2)),
    ])
    config, state = make(tmp_path, llm)
    write_json(state.step_path("plan", 0, 0, "bible"), BIBLE)
    planner = Planner(config, state, llm)
    arc = {"goal": "survive", "climax": "boss", "change": "fame",
           "reveals": ["admins exist"], "withheld": ["why Earth"]}

    plan = planner.book_plan(1, arc)
    assert plan["synopsis"].startswith("Daniel")
    plan_prompt = llm.prompts("json", "Plan book 1")[0]
    assert "about 3,000 words" in plan_prompt
    assert "Reveal in this book: admins exist" in plan_prompt
    assert "raspy" not in plan_prompt  # compact bible: no TTS voice text

    outline = planner.adaptive_outline(1, arc, plan)
    assert len(outline["chapters"]) == 3
    assert [c["number"] for c in outline["chapters"]] == [1, 2, 3]
    # Targets fitted to the 3,000-word budget within 500..1500.
    targets = [c["target_words"] for c in outline["chapters"]]
    assert sum(targets) == 3000 and all(500 <= t <= 1500 for t in targets)
    assert outline["review_issues"] == ["Chapter 2 repeats chapter 1."]
    revise_prompt = llm.prompts("json", "Revise the chapter outline")[0]
    assert "Chapter 2 repeats chapter 1." in revise_prompt
    assert "between 2 and 4" in revise_prompt
    assert state.is_done("plan", 1, 0, "outline_draft")
    assert state.is_done("plan", 1, 0, "outline")

    calls = len(llm.calls)
    assert planner.adaptive_outline(1, arc, plan) == outline
    assert planner.book_plan(1, arc) == plan
    assert len(llm.calls) == calls  # resumed from disk


def test_outline_without_review_is_one_call(tmp_path):
    llm = ScriptedLLM(complete_json=[("Write the chapter outline", outline_of(2))])
    config, state = make(tmp_path, llm, planning={"outline_review": False})
    outline = Planner(config, state, llm).adaptive_outline(
        2, {"goal": "g", "climax": "c", "change": "x"}, BOOK_PLAN
    )
    assert len(llm.calls) == 1
    assert sum(c["target_words"] for c in outline["chapters"]) == 2000  # per_book override
    assert "review_issues" not in outline


# ---------------------------------------------------------------------------
# Writer: chapter plans, drafting, review, emotion labels, ledger
# ---------------------------------------------------------------------------

CHAPTER_PLAN = {
    "scenes": [
        {"kind": "scene", "summary": "Daniel and Sarah enter the warehouse.",
         "pov_goal": "find the exit", "opposition": "Sarah mocks him",
         "turn": "the floor gives way", "characters": ["Sarah", "Daniel", "Nobody"],
         "location": "warehouse", "interiority": "LOW", "target_words": 300,
         "ends_with": "falling"},
        {"kind": "Sequel", "summary": "Daniel decides to trust the glitch.",
         "pov_goal": "decide", "turn": "he jumps", "characters": [],
         "interiority": "weird", "target_words": "900"},
    ]
}


def test_plan_chapter_normalises_cards_and_resumes(tmp_path):
    llm = ScriptedLLM(complete_json=[("Plan the scenes of chapter 2", CHAPTER_PLAN)])
    config, state = make(tmp_path, llm)
    writer = Writer(config, state, llm)
    outline = outline_of(3)
    ledger = {"items": ["a rubber chicken"], "used_bits": ["the ring joke"]}
    plan = writer.plan_chapter(1, 2, outline, BIBLE, ledger=ledger,
                               prior_summaries={1: "Daniel woke up."})
    first, second = plan["scenes"]
    assert first["characters"] == ["Sarah 'Slayer' Vance", "Daniel Hayes"]
    assert first["interiority"] == "low"
    assert second["kind"] == "sequel" and second["interiority"] == "low"
    assert sum(c["target_words"] for c in plan["scenes"]) == pytest.approx(1000, abs=60)
    prompt = llm.prompts("json")[0]
    assert "Next chapter (set it up" in prompt and "Ch 3" in prompt
    assert "a rubber chicken" in prompt and "the ring joke" in prompt
    assert "Chapter 1: Daniel woke up." in prompt
    assert state.is_done("write", 1, 2, "plan")
    assert writer.plan_chapter(1, 2, outline, BIBLE) == plan
    assert len(llm.calls) == 1


def scene_entry():
    return dict(outline_of(1)["chapters"][0], scenes=[
        {"summary": "Daniel and Sarah argue.", "pov_goal": "win the argument",
         "turn": "Sarah walks off", "characters": ["Sarah 'Slayer' Vance"],
         "target_words": 400, "kind": "scene", "interiority": "low"},
        {"summary": "Daniel follows.", "pov_goal": "catch up", "turn": "a trap",
         "target_words": 600},
    ])


def test_write_chapter_drafts_prose_with_markers(tmp_path):
    llm = ScriptedLLM(complete=[("Write this scene:", SCENE_PROSE)])
    config, state = make(tmp_path, llm)
    writer = Writer(config, state, llm)
    text = writer.write_chapter(1, 1, scene_entry(), BIBLE,
                                ledger={"used_bits": ["the toaster joke"]})
    assert '"You call that a plan?" Sarah said.' in text
    assert "[Sarah]" not in text
    prompts = llm.prompts("complete")
    assert "Target length: about 400 words." in prompts[0]
    assert "Target length: about 600 words." in prompts[1]
    assert "- Goal: win the argument" in prompts[0]
    assert "Inner thoughts: Keep thoughts to a line or two" in prompts[0]
    assert "the toaster joke" in prompts[0]
    script = json.loads(state.step_path("dialogue", 1, 1, "script").read_text())
    speakers = [(s["kind"], s["speaker"]) for s in script["segments"][:4]]
    assert speakers == [
        ("narration", "Daniel Hayes"),
        ("dialogue", "Sarah 'Slayer' Vance"),
        ("narration", "Daniel Hayes"),
        ("dialogue", "Daniel Hayes"),
    ]
    store = json.loads(writer._blocks_path(1, 1).read_text())
    assert store["0"]["prose"].startswith("I stepped into the warehouse.")


def test_unmarked_lines_go_to_the_speaker_labeller(tmp_path):
    prose = 'I waited.\n\n"Took you long enough," came a voice from the dark.'
    llm = ScriptedLLM(
        complete=[("Write this scene:", prose)],
        complete_json=[("Who speaks each numbered line", {"speakers": [{"line": 1, "speaker": "Sarah"}]})],
    )
    config, state = make(tmp_path, llm)
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE)
    script = json.loads(state.step_path("dialogue", 1, 1, "script").read_text())
    assert script["segments"][1]["speaker"] == "Sarah 'Slayer' Vance"
    labeller = llm.prompts("json", "Who speaks")[0]
    assert "Took you long enough," in labeller


LONG_SCENE = SCENE_PROSE + "\n\n" + " ".join(
    f"Crate {i} wobbled near rail {i * 3} while dust number {i} drifted."
    for i in range(1, 9)
) + '\n\n[Sarah] "Keep up, office boy," she said. "Rail seven is loose."'


def test_review_revises_a_scene_that_fails_checks(tmp_path):
    bad = "I felt bad. I felt cold. I felt tired. Suddenly I felt sick. " * 12
    llm = ScriptedLLM(complete=[
        ("DRAFT TO REVISE", LONG_SCENE),
        ("Write this scene:", [bad, SCENE_PROSE]),
    ])
    config, state = make(
        tmp_path, llm,
        review={"enabled": True, "cut_pass": False, "chapter_min_score": 0, "continuity_audit": False, "llm_critique": False, "max_revisions": 1},
        avoid_phrases=["suddenly"],
    )
    writer = Writer(config, state, llm)
    writer.write_chapter(1, 1, scene_entry(), BIBLE)
    store = json.loads(writer._blocks_path(1, 1).read_text())
    review = store["0"]["review"]
    assert review["revisions"] == 1
    assert any("any variant of them: suddenly" in issue for issue in review["issues"])
    assert any("Thoughts stall the action" in issue for issue in review["issues"])
    assert any("filter phrases" in issue for issue in review["issues"])
    assert any("spoken" in issue for issue in review["issues"])
    # The revision fixed the banned phrase and filter words (fewer issues remain).
    assert len(review["remaining"]) < len(review["issues"])
    assert not any("banned" in issue or "filter" in issue for issue in review["remaining"])
    assert store["0"]["prose"] == LONG_SCENE
    revise = llm.prompts("complete", "DRAFT TO REVISE")[0]
    assert "Remove these banned phrases and any variant of them: suddenly" in revise


def test_review_keeps_the_draft_when_revision_is_worse(tmp_path):
    okay = SCENE_PROSE + " Suddenly it rained."
    worse = "Suddenly I felt odd. I felt bad. I felt cold. I felt sad. " * 12
    llm = ScriptedLLM(complete=[
        ("DRAFT TO REVISE", worse),
        ("Write this scene:", okay),
    ])
    config, state = make(
        tmp_path, llm,
        review={"enabled": True, "cut_pass": False, "chapter_min_score": 0, "continuity_audit": False, "llm_critique": False},
        avoid_phrases=["suddenly"],
    )
    writer = Writer(config, state, llm)
    writer.write_chapter(1, 1, scene_entry(), BIBLE)
    store = json.loads(writer._blocks_path(1, 1).read_text())
    assert store["0"]["prose"] == okay
    assert store["0"]["review"]["revisions"] == 0


def test_llm_critique_issues_trigger_revision(tmp_path):
    llm = ScriptedLLM(
        complete=[("DRAFT TO REVISE", SCENE_PROSE), ("Write this scene:", SCENE_PROSE)],
        complete_json=[("demanding fiction editor", {"issues": ["Sarah never pushes back."]})],
    )
    config, state = make(tmp_path, llm, review={"enabled": True, "cut_pass": False, "chapter_min_score": 0, "continuity_audit": False, "llm_critique": True})
    writer = Writer(config, state, llm)
    writer.write_chapter(1, 1, scene_entry(), BIBLE)
    revise = llm.prompts("complete", "DRAFT TO REVISE")
    assert revise and "Sarah never pushes back." in revise[0]


def test_emotion_labels_are_mapped_to_the_palette(tmp_path):
    labels = {"labels": [
        {"i": 0, "emotion": "angry", "intensity": "high"},  # narration: not allowed -> neutral
        {"i": 1, "emotion": "furious", "intensity": "high"},
        {"i": 2, "emotion": "tense"},
        {"i": 3, "emotion": "sarcastic, dry", "intensity": "low"},
    ]}
    llm = ScriptedLLM(
        complete=[("Write this scene:", SCENE_PROSE)],
        complete_json=[("Label how each numbered line", labels)],
    )
    config, state = make(tmp_path, llm, tts={"label_emotions": True})
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE)
    segments = json.loads(state.step_path("dialogue", 1, 1, "script").read_text())["segments"]
    assert [(s["emotion"], s["intensity"]) for s in segments[:4]] == [
        ("neutral", "high"),
        ("angry", "high"),
        ("tense", "low"),
        ("sarcastic", "low"),
    ]


def test_ledger_keeps_new_keys_and_trims_used_bits():
    previous = {key: [] for key in LEDGER_KEYS}
    previous["used_bits"] = [f"bit {i}" for i in range(39)]
    delta = {"add": {"used_bits": ["new 1", "new 2"], "open_threads": ["who?"]}, "remove": {}}
    ledger = _apply_ledger_delta(previous, delta)
    assert len(ledger["used_bits"]) == 40
    assert ledger["used_bits"][-1] == "new 2"
    assert ledger["open_threads"] == ["who?"]
    # Newer keys (characters, clues_revealed, setups_open) appear once used.
    assert set(ledger) == set(LEDGER_KEYS) - {"characters", "clues_revealed", "setups_open"}


# ---------------------------------------------------------------------------
# main: the adaptive pipeline end to end
# ---------------------------------------------------------------------------

LEDGER_DELTA = {"add": {"items": ["a rubber chicken"], "used_bits": ["chicken gag"]}, "remove": {}}


def test_adaptive_run_end_to_end(tmp_path, monkeypatch):
    arc = {"books": [
        {"book": "1", "goal": "g1", "climax": "c1", "change": "x1"},
        {"book": "2", "goal": "g2", "climax": "c2", "change": "x2"},
    ]}
    outlines = {1: outline_of(3), 2: outline_of(2)}

    def outline_answer(prompt):
        return outlines[1] if "book 1 of" in prompt else outlines[2]

    llm = ScriptedLLM(
        complete=[
            ("Write this scene:", SCENE_PROSE),
            ("Summarize the following chapter", "Daniel survived."),
            ("one-paragraph summary of the whole book", "Book summary."),
            ("narration voice", VOICE_SAMPLE),
        ],
        complete_json=[
            ("series bible", BIBLE),
            ("multi-book arc", arc),
            ("Plan book", BOOK_PLAN),
            ("Review this chapter outline", {"issues": []}),
            ("Write the chapter outline", outline_answer),
            ("Plan the scenes of chapter", CHAPTER_PLAN),
            ("Update the continuity ledger", LEDGER_DELTA),
            ("Choose the spoken title", {"title": "A Title"}),
        ],
    )
    config, state = make(tmp_path, llm)
    synth_calls = []
    finalized = []

    class Engine:
        def synthesize_chapter(self, script, voices, out_path, book, chapter, state):
            synth_calls.append((book, chapter))
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            Path(out_path).write_bytes(b"RIFF")
            state.mark_done("audio", book, chapter, "synth")
            return Path(out_path)

    def fake_assemble(raw, mp3, run=None):
        Path(mp3).write_bytes(b"MP3")

    def fake_finalize(state, book, title, final_root="final", num_chapters=None, meta=None):
        finalized.append((book, num_chapters))

    monkeypatch.setattr(main, "assemble_chapter", fake_assemble)
    monkeypatch.setattr(main, "finalize_book", fake_finalize)
    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        main.run_pipeline(config, state, llm, engine=Engine(),
                          reporter=ProgressReporter(root=state.root))
    finally:
        os.chdir(old)

    assert synth_calls == [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)]
    assert finalized == [(1, 3), (2, 2)]
    for book, count in ((1, 3), (2, 2)):
        for chapter in range(1, count + 1):
            assert state.is_done("write", book, chapter, "plan")
            assert state.is_done("write", book, chapter, "ledger_ch")
        assert state.is_done("write", book, 0, "ledger")
    # Chapter 2's scene plan was made after chapter 1's ledger fold.
    plan_prompts = llm.prompts("json", "Plan the scenes of chapter 2")
    assert "a rubber chicken" in plan_prompts[0]
    # Chapter 1 came in far under its 1000 words; later targets are not raised.
    assert "add up to about 1000 words" in plan_prompts[0]
    assert "add up to about 1000 words" in llm.prompts("json", "Plan the scenes of chapter 1")[0]
    # Book 2 chapter 1 starts from book 1's final ledger.
    book2_fold = [p for p in llm.prompts("json", "Update the continuity ledger")][3]
    assert "a rubber chicken" in book2_fold
    # A rerun makes no LLM calls.
    calls = len(llm.calls)
    os.chdir(tmp_path)
    try:
        main.run_pipeline(config, state, llm, engine=Engine(),
                          reporter=ProgressReporter(root=state.root))
    finally:
        os.chdir(old)
    assert len(llm.calls) == calls
