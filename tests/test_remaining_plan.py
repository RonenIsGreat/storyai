"""Tests for the re-plan's Phases 7-10: review checks (thought runs, repeated
feelings, banned-phrase variants, repeats across chapters, avoid_patterns),
voice sample and interiority, story structure (bible fields, set-ups and
payoffs, character state), fallback logging, audio pauses and volume,
dashboard quality rows and sampling per call type."""

import json
import types
import wave
from array import array

import pytest

from storyai.config import Config, ConfigError
from storyai.dialogue_parse import CastIndex, parse_prose
from storyai.llm import LLMClient
from storyai.metrics import (
    chapter_quality, measure_text, ngram_counts, repeated_feelings,
    repeats_from_earlier, review_patterns, thought_runs,
)
from storyai.planner import Planner, validate_arc
from storyai.progress import ProgressReporter, log_event
from storyai.state import RunState, write_json
from storyai.tts import PARAGRAPH_PAUSE_MS, SAMPLE_RATE, _apply_gain, _segment_gain_db
from storyai.ledger import _apply_ledger_delta, _validate_ledger
from storyai.writer import Writer
from tests.test_adaptive_pipeline import (
    BIBLE, BOOK_PLAN, CHAPTER_PLAN, ScriptedLLM, make, outline_of, scene_entry, write_config,
)
from tests.test_emotion_audio import FRAMES, VOICES, FakeBase, FakeDesign, engine_for


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_new_config_keys_load_and_round_trip(tmp_path):
    config = Config.load(write_config(
        tmp_path,
        voice_sample="I ran. Sarah laughed at me. Fair enough.",
        interiority="light",
        avoid_patterns={"just": {"pattern": r"\bjust\b", "max_per_1k": 4}},
        review={"enabled": False, "thought_run_max": 2, "feeling_repeat_max": 1,
                "cross_chapter_repeats": False},
        sampling={"temperature": 0.9, "dry_multiplier": 0.8,
                  "plan": {"temperature": 0.6}, "json": {"temperature": 0.1}},
        tts={"label_emotions": False, "whisper_gain_db": -6, "shout_gain_db": 2},
        trial={"chapters": 3},
    ))
    assert config.voice_sample.startswith("I ran.")
    assert config.interiority == "light"
    assert config.avoid_patterns == (("just", r"\bjust\b", 4.0),)
    assert (config.thought_run_max, config.feeling_repeat_max) == (2, 1)
    assert config.cross_chapter_repeats is False
    assert config.draft_dry_multiplier == 0.8
    assert (config.plan_temperature, config.plan_min_p, config.json_temperature) == (0.6, 0.05, 0.1)
    assert (config.whisper_gain_db, config.shout_gain_db) == (-6.0, 2.0)
    assert config.trial_chapters == 3 and config.trial_audio
    out = tmp_path / "round.yaml"
    config.dump(out)
    assert Config.load(out) == config


def test_new_config_keys_have_safe_defaults(tmp_path):
    config = Config.load(write_config(tmp_path))
    assert config.voice_sample == "" and config.interiority == ""
    assert config.avoid_patterns == () and not config.trial_active
    assert (config.plan_temperature, config.json_temperature) == (0.7, 0.2)
    assert config.draft_dry_multiplier == 0.0


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"interiority": "lots"}, "interiority"),
        ({"avoid_patterns": {"x": {"pattern": "(", "max_per_1k": 1}}}, "not a valid regex"),
        ({"avoid_patterns": {"x": {"max_per_1k": 1}}}, "pattern"),
        ({"avoid_patterns": ["x"]}, "avoid_patterns"),
        ({"sampling": {"plan": {"repeat_penalty": 1.1}}}, "unknown sampling.plan"),
        ({"sampling": {"top_k": 3}}, "unknown sampling"),
        ({"sampling": {"json": {"temperature": 3}}}, "sampling.json.temperature"),
        ({"voice_sample": "word " * 401}, "voice_sample"),
        ({"tts": {"shout_gain_db": 20}}, "shout_gain_db"),
        ({"review": {"thought_run_max": -1}}, "thought_run_max"),
    ],
)
def test_new_config_key_errors(tmp_path, extra, message):
    with pytest.raises(ConfigError, match=message):
        Config.load(write_config(tmp_path, **extra))


# ---------------------------------------------------------------------------
# Metrics used by review
# ---------------------------------------------------------------------------


def test_avoid_phrases_catch_variants_but_not_parts_of_words():
    text = "I let out a long, shaky breath. The orb absorbs light. Suddenly it rained."
    m = measure_text("x", text, ["let out a breath", "orbs", "suddenly"])
    assert m.avoid_hits == {"let out a breath": 1, "suddenly": 1}


def test_thought_runs_flag_long_runs_only():
    stretch = ("I wondered if she knew. Maybe she did. I felt sick. Why was I here? "
               "I opened the door.")
    runs = thought_runs([stretch], 3)
    assert len(runs) == 1 and runs[0].startswith("I wondered")
    assert thought_runs([stretch], 4) == []
    assert thought_runs(["I felt sick. I opened the door. Maybe."], 1) == []
    assert thought_runs([stretch], 0) == []  # 0 switches the check off


def test_repeated_feelings_counts_words_over_the_limit():
    assert repeated_feelings("I was scared. So scared. Scared stiff. Angry too.", 2) == {"scared": 3}
    assert repeated_feelings("scared scared scared", 0) == {}


def test_repeats_from_earlier_chapters():
    earlier = ngram_counts([
        "the glowing blue window popped up",
        "the glowing blue window popped up again",
        "a glowing blue window popped open",
    ])
    found = repeats_from_earlier("Then the glowing blue window popped up.", earlier)
    assert found[0] == ("glowing blue window popped", 3)
    # Phrases made only of common words are not reported.
    assert ngram_counts(["I don't know what it was"]).get("i don't know what") is None


def test_review_patterns_merge_config_patterns_over_defaults():
    config = types.SimpleNamespace(
        filter_max_per_1k=3.0, simile_max_per_1k=2.5,
        avoid_patterns=(("similes", r"\bas if\b", 1.0), ("just", r"\bjust\b", 3.0)),
    )
    patterns = {name: (pattern, limit) for name, pattern, limit in review_patterns(config)}
    assert set(patterns) == {"filter_words", "similes", "just"}
    assert patterns["similes"] == (r"\bas if\b", 1.0)


# ---------------------------------------------------------------------------
# Writer: review checks, voice sample, interiority, character state
# ---------------------------------------------------------------------------

BROODING = (
    "I wondered if she knew. Maybe she did. I felt scared. Why was I here? "
    "I was scared. Scared of everything.\n\n[Sarah] \"Move,\" Sarah said."
)
REVIEW_ONLY = {"enabled": True, "llm_critique": False, "max_revisions": 0,
               "cut_pass": False, "chapter_min_score": 0, "continuity_audit": False}


def test_review_flags_thought_runs_and_repeated_feelings(tmp_path):
    llm = ScriptedLLM(complete=[("Write this scene:", BROODING)])
    config, state = make(tmp_path, llm, review=REVIEW_ONLY)
    writer = Writer(config, state, llm)
    writer.write_chapter(1, 1, scene_entry(), BIBLE)
    issues = json.loads(writer._blocks_path(1, 1).read_text())["0"]["review"]["issues"]
    assert any(issue.startswith("Thoughts stall the action at: 'I wondered") for issue in issues)
    assert any("names the feeling 'scared' 3 times" in issue for issue in issues)


def test_review_flags_phrases_repeated_from_earlier_chapters(tmp_path):
    prose = 'The glowing blue window popped up again.\n\n[Sarah] "Move," Sarah said.'
    llm = ScriptedLLM(complete=[("Write this scene:", prose)])
    config, state = make(tmp_path, llm, review=REVIEW_ONLY)
    writer = Writer(config, state, llm)
    writer.write_chapter(1, 1, scene_entry(), BIBLE)
    first = json.loads(writer._blocks_path(1, 1).read_text())["0"]["review"]["issues"]
    assert not any("earlier chapters" in issue for issue in first)
    writer.write_chapter(1, 2, scene_entry(), BIBLE)
    second = json.loads(writer._blocks_path(1, 2).read_text())["0"]["review"]["issues"]
    assert any("already used 2 times in earlier chapters" in issue for issue in second)


def test_cross_chapter_check_can_be_switched_off(tmp_path):
    prose = 'The glowing blue window popped up again.\n\n[Sarah] "Move," Sarah said.'
    llm = ScriptedLLM(complete=[("Write this scene:", prose)])
    config, state = make(tmp_path, llm, review=dict(REVIEW_ONLY, cross_chapter_repeats=False))
    writer = Writer(config, state, llm)
    writer.write_chapter(1, 1, scene_entry(), BIBLE)
    writer.write_chapter(1, 2, scene_entry(), BIBLE)
    second = json.loads(writer._blocks_path(1, 2).read_text())["0"]["review"]["issues"]
    assert not any("earlier chapters" in issue for issue in second)


def test_avoid_patterns_from_config_are_checked(tmp_path):
    prose = " ".join(["I just ran and just jumped and just kept going."] * 20)
    prose += '\n\n[Sarah] "Move," Sarah said.'
    llm = ScriptedLLM(complete=[("Write this scene:", prose)])
    config, state = make(tmp_path, llm, review=REVIEW_ONLY,
                         avoid_patterns={"just": {"pattern": r"\bjust\b", "max_per_1k": 5}})
    writer = Writer(config, state, llm)
    writer.write_chapter(1, 1, scene_entry(), BIBLE)
    issues = json.loads(writer._blocks_path(1, 1).read_text())["0"]["review"]["issues"]
    assert any("Too many 'just' matches" in issue for issue in issues)


def test_voice_sample_goes_into_every_scene_prompt(tmp_path):
    llm = ScriptedLLM(complete=[("Write this scene:", 'I ran.\n\n[Sarah] "Go," Sarah said.')])
    config, state = make(tmp_path, llm, voice_sample="Look. I'm not a hero. I'm an accountant.")
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE)
    prompts = llm.prompts("complete", "Write this scene:")
    assert len(prompts) == 2
    assert all("VOICE SAMPLE" in p and "I'm an accountant." in p for p in prompts)


def test_no_voice_sample_section_without_one(tmp_path):
    llm = ScriptedLLM(complete=[("Write this scene:", 'I ran.\n\n[Sarah] "Go," Sarah said.')])
    config, state = make(tmp_path, llm)
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE)
    assert "VOICE SAMPLE" not in llm.prompts("complete", "Write this scene:")[0]


GOOD_SAMPLE = '"Tea?" the man asked. "Always," I said. ' + (
    "He poured it wrong, as usual, and I drank it anyway. " * 10
)
BROODY_SAMPLE = "I felt tired. I felt old. I felt sick. I felt done. " * 6 + '"Hi," I said.'


def test_voice_sample_is_generated_once_and_used_in_scene_prompts(tmp_path):
    llm = ScriptedLLM(complete=[
        ("narration voice", GOOD_SAMPLE),
        ("Write this scene:", 'I ran.\n\n[Sarah] "Go," Sarah said.'),
    ])
    config, state = make(tmp_path, llm)
    planner = Planner(config, state, llm)
    sample = planner.voice_sample(BIBLE)
    assert sample == GOOD_SAMPLE.strip()
    assert state.step_path("plan", 0, 0, "voice_sample").read_text(encoding="utf-8").strip() == sample
    prompt = llm.prompts("complete", "narration voice")[0]
    assert "Daniel Hayes" in prompt and "deadpan" in prompt  # the narrator's card
    assert planner.voice_sample(BIBLE) == sample
    assert len(llm.prompts("complete", "narration voice")) == 1  # resumed from disk
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE)
    assert "He poured it wrong" in llm.prompts("complete", "Write this scene:")[0]


def test_voice_sample_retries_with_its_problems_and_keeps_the_best(tmp_path):
    llm = ScriptedLLM(complete=[("narration voice", [BROODY_SAMPLE, GOOD_SAMPLE])])
    config, state = make(tmp_path, llm)
    assert Planner(config, state, llm).voice_sample(BIBLE) == GOOD_SAMPLE.strip()
    prompts = llm.prompts("complete", "narration voice")
    assert len(prompts) == 2
    assert "filter_words" in prompts[1] and "write a new one without them" in prompts[1]


def test_voice_sample_from_config_or_off_makes_no_call(tmp_path):
    llm = ScriptedLLM()
    config, state = make(tmp_path, llm, voice_sample="My own voice. \"Hi,\" I said.")
    assert Planner(config, state, llm).voice_sample(BIBLE).startswith("My own voice.")
    off, off_state = make(tmp_path, llm, voice_sample="off")
    assert Planner(off, off_state, llm).voice_sample(BIBLE) == ""
    assert llm.calls == []
    assert Config.load(write_config(tmp_path, voice_sample="AUTO")).voice_sample == ""


def test_light_interiority_caps_scene_cards_at_medium(tmp_path):
    plan = json.loads(json.dumps(CHAPTER_PLAN))
    plan["scenes"][0]["interiority"] = "high"
    llm = ScriptedLLM(complete_json=[("Plan the scenes of chapter", plan)])
    config, state = make(tmp_path, llm, interiority="light")
    result = Writer(config, state, llm).plan_chapter(1, 1, outline_of(2), BIBLE)
    assert result["scenes"][0]["interiority"] == "medium"
    assert 'never "high"' in llm.prompts("json", "Plan the scenes")[0]


def test_heavy_interiority_keeps_high_cards(tmp_path):
    plan = json.loads(json.dumps(CHAPTER_PLAN))
    plan["scenes"][0]["interiority"] = "high"
    llm = ScriptedLLM(complete_json=[("Plan the scenes of chapter", plan)])
    config, state = make(tmp_path, llm, interiority="heavy")
    result = Writer(config, state, llm).plan_chapter(1, 1, outline_of(2), BIBLE)
    assert result["scenes"][0]["interiority"] == "high"


def test_character_state_from_the_ledger_reaches_the_scene_prompt(tmp_path):
    llm = ScriptedLLM(complete=[("Write this scene:", 'I ran.\n\n[Sarah] "Go," Sarah said.')])
    config, state = make(tmp_path, llm)
    ledger = {"characters": [{"name": "Sarah 'Slayer' Vance", "where": "the roof",
                              "wants_now": "the key", "condition": "limping",
                              "stance": "annoyed"}]}
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE, ledger=ledger)
    prompt = llm.prompts("complete", "Write this scene:")[0]
    assert "Right now: where: the roof; wants: the key; condition: limping; stance: annoyed" in prompt


def test_ledger_new_keys_are_optional_on_load_and_kept_once_used():
    old = {key: [] for key in ("locations", "knowledge", "injuries", "items",
                               "relationships", "open_threads", "used_bits")}
    _validate_ledger(old)  # a ledger written before the new keys still loads
    state = {"name": "Sarah", "where": "camp"}
    ledger = _apply_ledger_delta(old, {"add": {"characters": [state],
                                               "setups_open": ["the cracked ring"]},
                                       "remove": {}})
    assert ledger["characters"] == [state]
    assert ledger["setups_open"] == ["the cracked ring"]
    assert "clues_revealed" not in ledger


# ---------------------------------------------------------------------------
# Planner: bible fields, set-ups and payoffs, sampling
# ---------------------------------------------------------------------------

ARC_WITH_SETUP = {"books": [
    {"book": "1", "goal": "g1", "climax": "c1", "change": "x1",
     "setups": [{"setup": "the cracked ring", "payoff": "it opens the admin door",
                 "pays_off_in": 2}]},
    {"book": "2", "goal": "g2", "climax": "c2", "change": "x2", "setups": []},
]}


def test_bible_prompt_asks_for_need_secret_and_relationships(tmp_path):
    llm = ScriptedLLM(complete_json=[("series bible", BIBLE)])
    config, state = make(tmp_path, llm)
    Planner(config, state, llm).series_bible()
    prompt = llm.prompts("json", "series bible")[0]
    for field in ('"need"', '"secret"', '"relationships"', '"want"'):
        assert field in prompt


def test_arc_setups_are_validated():
    validate_arc(json.loads(json.dumps(ARC_WITH_SETUP)), 2)
    bad = json.loads(json.dumps(ARC_WITH_SETUP))
    bad["books"][0]["setups"] = [{"payoff": "no setup text"}]
    with pytest.raises(ValueError, match="setups"):
        validate_arc(bad, 2)


def test_setups_are_planted_and_paid_off_in_the_right_books(tmp_path):
    llm = ScriptedLLM(complete_json=[("multi-book arc", ARC_WITH_SETUP)])
    config, state = make(tmp_path, llm)
    planner = Planner(config, state, llm)
    arc = planner.series_arc(BIBLE)
    assert '"setups"' in llm.prompts("json", "multi-book arc")[0]
    book1 = planner._arc_block(arc[0], 1)
    assert "Plant in this book (pays off later): the cracked ring (pays off in book 2)" in book1
    assert "Pay off in this book" not in book1
    book2 = planner._arc_block(arc[1], 2)
    assert ("Pay off in this book (planted earlier): the cracked ring -> "
            "it opens the admin door (planted in book 1)") in book2
    assert "This is the last book" in book2


class KwargsLLM(ScriptedLLM):
    """Records the keyword arguments of every JSON call."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.json_kwargs = []

    def complete_json(self, prompt, schema_validator=None, **kwargs):
        self.json_kwargs.append((prompt, kwargs))
        return super().complete_json(prompt, schema_validator, **kwargs)

    def kwargs_for(self, needle):
        return [kw for prompt, kw in self.json_kwargs if needle in prompt]


def test_planning_and_critique_calls_use_their_own_sampling(tmp_path):
    llm = KwargsLLM(complete_json=[
        ("Plan book 1", BOOK_PLAN),
        ("Review this chapter outline", {"issues": []}),
        ("Write the chapter outline", outline_of(3)),
    ])
    config, state = make(tmp_path, llm, sampling={"plan": {"temperature": 0.65, "min_p": 0.1},
                                                  "json": {"temperature": 0.15}})
    write_json(state.step_path("plan", 0, 0, "bible"), BIBLE)
    planner = Planner(config, state, llm)
    arc = {"goal": "g", "climax": "c", "change": "x"}
    plan = planner.book_plan(1, arc)
    planner.adaptive_outline(1, arc, plan)
    assert llm.kwargs_for("Plan book 1")[0] == {"max_tokens": 3072, "temperature": 0.65, "min_p": 0.1,
                                                "system": llm.kwargs_for("Plan book 1")[0]["system"]}
    assert llm.kwargs_for("Write the chapter outline")[0]["temperature"] == 0.65
    assert llm.kwargs_for("Review this chapter outline")[0]["temperature"] == 0.15


def test_unsupported_dry_sampler_is_dropped_with_one_warning(monkeypatch, capsys):
    monkeypatch.setattr(LLMClient, "_warned_unsupported", set())

    class Old:
        def create_chat_completion(self, messages, max_tokens, temperature, min_p=None):
            pass

    class New:
        def create_chat_completion(self, messages, max_tokens, temperature, min_p=None,
                                   dry_multiplier=0.0):
            pass

    sampling = {"min_p": 0.05, "dry_multiplier": 0.8}
    assert LLMClient._supported_sampling(Old(), sampling) == {"min_p": 0.05}
    assert LLMClient._supported_sampling(Old(), sampling) == {"min_p": 0.05}
    assert capsys.readouterr().out.count("does not support dry_multiplier") == 1
    assert LLMClient._supported_sampling(New(), sampling) == sampling


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def test_log_event_appends_one_line(tmp_path):
    log_event(tmp_path, "speaker", "no marker,\n prose tag gives 'Sarah'", 1, 2, 3)
    line = (tmp_path / "progress.log").read_text(encoding="utf-8").strip()
    assert " event=speaker book=1 chapter=2 scene=3 no marker, prose tag gives 'Sarah'" in line
    assert line.count("\n") == 0


def test_parse_notes_record_every_kind_of_speaker_guess():
    cast = CastIndex.from_characters(BIBLE["characters"], "Daniel Hayes")
    result = parse_prose('"You call that a plan?" Sarah said.', cast)
    assert any(note.startswith("no marker, prose tag gives") for note in result.notes)


def test_writer_logs_speaker_guesses_to_progress_log(tmp_path):
    prose = 'I stepped in.\n\n"You call that a plan?" Sarah said.'
    llm = ScriptedLLM(complete=[("Write this scene:", prose)])
    config, state = make(tmp_path, llm)
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE)
    log = (state.root / "progress.log").read_text(encoding="utf-8")
    assert "event=speaker book=1 chapter=1 scene=1 no marker, prose tag gives" in log


def test_emotion_clip_fallback_is_logged(tmp_path):
    engine = engine_for(tmp_path, FakeBase(), FakeDesign([0.5]))
    clip, _ = engine._emotion_clip(VOICES["Sarah"], "Sarah", "angry")
    assert clip.name == "sarah.wav"  # fell back to the neutral identity clip
    log = (tmp_path / "progress.log").read_text(encoding="utf-8")
    assert "event=emotion_fallback" in log and "emotion=angry" in log


# ---------------------------------------------------------------------------
# Audio: paragraph pauses and whisper/shout volume
# ---------------------------------------------------------------------------


def test_paragraph_pauses_follow_the_emotion(tmp_path):
    engine = engine_for(tmp_path, FakeBase(), FakeDesign([0.01]), low_intensity="neutral")
    state = RunState(root=tmp_path / "output", num_books=1, chapters_per_book=1)

    def seg(text, emotion, **flags):
        return dict({"speaker": "Sarah", "text": text, "kind": "dialogue",
                     "scene_break": False, "emotion": emotion, "intensity": "low"}, **flags)

    script = {"segments": [
        seg("Run!", "angry", scene_break=True),
        seg("Now!", "angry", paragraph_break=True),   # heated exchange: 180 ms
        seg("Fine.", "neutral", paragraph_break=True),  # new paragraph: 550 ms
        seg("Okay.", "neutral"),                        # same paragraph: 300 ms
    ]}
    out = state.step_path("audio", 1, 1, "synth")
    engine.synthesize_chapter(script, VOICES, out, book=1, chapter=1, state=state)
    with wave.open(str(out), "rb") as wav:
        pauses_ms = 180 + PARAGRAPH_PAUSE_MS + 300
        assert wav.getnframes() == 4 * FRAMES + SAMPLE_RATE * pauses_ms // 1000


def test_gain_scales_and_clips_pcm():
    frames = array("h", [1000, -1000, 32000]).tobytes()
    louder = array("h")
    louder.frombytes(_apply_gain(frames, 6.0))
    assert list(louder) == [1995, -1995, 32767]
    assert _apply_gain(frames, 0.0) == frames


def test_whisper_and_shout_use_the_configured_gain(tmp_path):
    engine = engine_for(tmp_path, FakeBase(), FakeDesign([0.01]), whisper_gain_db=-6.0)
    assert _segment_gain_db(engine, {"emotion": "whisper"}) == -6.0
    assert _segment_gain_db(engine, {"emotion": "shout"}) == 3.0  # default
    assert _segment_gain_db(engine, {"emotion": "angry"}) == 0.0


# ---------------------------------------------------------------------------
# Dashboard quality rows
# ---------------------------------------------------------------------------


class QuietConsole:
    def print(self, *args, **kwargs):
        pass


def test_reporter_keeps_one_quality_row_per_chapter(tmp_path):
    reporter = ProgressReporter(root=tmp_path, console=QuietConsole())
    reporter.add_chapter_quality(1, 2, {"words": 10})
    reporter.add_chapter_quality(1, 2, {"words": 12})
    reporter.add_chapter_quality(1, 3, {"words": 5})
    rows = reporter.snapshot()["quality"]
    assert rows == [{"words": 12, "book": 1, "chapter": 2}, {"words": 5, "book": 1, "chapter": 3}]


def test_chapter_quality_row(tmp_path):
    config = Config.load(write_config(tmp_path))
    store = {"0": {
        "blocks": [{"kind": "narration", "text": "I felt sick. I felt cold."},
                   {"kind": "dialogue", "text": "Go now"}],
        "review": {"revisions": 1, "speaker_notes": ["guess"]},
    }}
    row = chapter_quality("1.1", store, config)
    assert row["words"] == 8 and row["dialogue"] == 25.0
    assert row["filter_per_1k"] == 250.0 and row["filter_max"] == 3.0
    assert (row["revisions"], row["fallbacks"], row["dialogue_target"]) == (1, 1, 35)
