"""Phase 11: quoted critiques, cut pass, chapter quality bar, continuity audit,
whole-book revision, the scene index and the promise schedule."""

import json

import pytest

from storyai import main
from storyai import memory as scene_memory
from storyai.config import Config, ConfigError
from storyai.llm import LLMError
from storyai.progress import ProgressReporter
from storyai.revision import find_quote, quoted_issues
from storyai.state import write_json
from storyai.threads import ThreadBook
from storyai.writer import Writer
from tests.test_adaptive_pipeline import (
    BIBLE, CHAPTER_PLAN, SCENE_PROSE, ScriptedLLM, make, outline_of, scene_entry, write_config,
)

OFF = {"cut_pass": False, "chapter_min_score": 0, "continuity_audit": False,
       "llm_critique": False, "max_revisions": 0}


def review(**overrides):
    return {"enabled": True, **OFF, **overrides}


REWRITE = SCENE_PROSE.replace("I stepped into the warehouse.", "I kicked the warehouse door open.")


def store_of(writer, chapter=1):
    return json.loads(writer._blocks_path(1, chapter).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Quoted critiques
# ---------------------------------------------------------------------------


def test_find_quote_ignores_markers_case_and_curly_quotes():
    prose = '[Sarah] "You call that a plan?" Sarah said.\n\nI stepped into the  warehouse.'
    assert find_quote(prose, "i stepped into the warehouse")
    assert find_quote(prose, "“You call that a plan?” Sarah said.")
    assert not find_quote(prose, "I flew over the warehouse")
    assert not find_quote(prose, "warehouse")  # too short to identify a sentence


def test_quoted_issues_drop_invented_quotes_and_keep_one_general_issue():
    prose = "I stepped into the warehouse. It was dark and I was scared."
    issues = quoted_issues([
        {"quote": "It was dark and I was scared.", "problem": "Tells the fear."},
        {"quote": "The dragon roared at me.", "problem": "Invented."},
        {"quote": "", "problem": "The scene has no turn."},
        "Another general complaint.",
    ], prose)
    assert issues == ['"It was dark and I was scared.": Tells the fear.', "The scene has no turn."]


def test_critique_with_an_invented_quote_does_not_reach_the_revision(tmp_path):
    critique = {"issues": [
        {"quote": "I stepped into the warehouse.", "problem": "Flat opening."},
        {"quote": "Sarah punched the moon.", "problem": "Never happened."},
    ]}
    llm = ScriptedLLM(
        complete=[("CURRENT VERSION OF THIS SCENE", SCENE_PROSE), ("Write this scene:", SCENE_PROSE)],
        complete_json=[("demanding fiction editor", critique)],
    )
    config, state = make(tmp_path, llm, review=review(llm_critique=True, max_revisions=1))
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE)
    revise = llm.prompts("complete", "CURRENT VERSION OF THIS SCENE")[0]
    assert '"I stepped into the warehouse.": Flat opening.' in revise
    assert "punched the moon" not in revise
    assert '"quote" must copy, word for word' in llm.prompts("json", "demanding fiction editor")[0]


# ---------------------------------------------------------------------------
# Cut pass
# ---------------------------------------------------------------------------

FILLER = "The dust was dusty and old and grey and boring."
LONG_PROSE = (
    SCENE_PROSE + "\n\n"
    + " ".join(f"Crate {i} wobbled near rail {i} while the dust drifted down." for i in range(1, 21))
    + " " + FILLER
)


def test_cut_pass_removes_named_narration_only(tmp_path):
    cuts = {"cuts": [FILLER, '"You call that a plan?" Sarah said.', "A sentence that is not there."]}
    llm = ScriptedLLM(
        complete=[("Write this scene:", LONG_PROSE)],
        complete_json=[("cutting padding", cuts)],
    )
    config, state = make(tmp_path, llm, review=review(cut_pass=True))
    writer = Writer(config, state, llm)
    writer.write_chapter(1, 1, scene_entry(), BIBLE)
    record = store_of(writer)["0"]
    assert record["review"]["cuts"] == {"sentences": 1, "words": 10}
    assert FILLER not in record["prose"]
    assert "You call that a plan?" in record["prose"]  # spoken lines are never cut
    assert "Crate 20 wobbled" in record["prose"]


def test_cut_pass_skips_short_scenes(tmp_path):
    llm = ScriptedLLM(complete=[("Write this scene:", SCENE_PROSE)])
    config, state = make(tmp_path, llm, review=review(cut_pass=True))
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE)
    assert not llm.prompts("json", "cutting padding")  # under 200 words: no call


# ---------------------------------------------------------------------------
# Chapter cycle: quality bar and continuity audit
# ---------------------------------------------------------------------------


def test_quality_bar_redrafts_the_weakest_scene_until_it_passes(tmp_path):
    scores = [
        {"score": 4, "weakest_scene": 1, "problem": "The opening drags.",
         "quote": "I stepped into the warehouse."},
        {"score": 8, "weakest_scene": 2, "problem": "Fine."},
    ]
    llm = ScriptedLLM(
        complete=[("CURRENT VERSION OF THIS SCENE", REWRITE), ("Write this scene:", SCENE_PROSE)],
        complete_json=[("Score this chapter", scores)],
    )
    config, state = make(tmp_path, llm, review=review(chapter_min_score=6))
    writer = Writer(config, state, llm)
    writer.write_chapter(1, 1, scene_entry(), BIBLE)
    rewrite_prompt = llm.prompts("complete", "CURRENT VERSION OF THIS SCENE")[0]
    assert '"I stepped into the warehouse.": The opening drags.' in rewrite_prompt
    assert "The next scene is already written and starts like this" in rewrite_prompt
    assert store_of(writer)["0"]["prose"] == REWRITE
    assert "I kicked the warehouse door open." in state.step_path("write", 1, 1, "chapter").read_text()
    post = json.loads(state.step_path("write", 1, 1, "post").read_text())
    assert [r["score"] for r in post["quality"]["rounds"]] == [4, 8]
    assert post["quality"]["rounds"][0]["redrafted"] is True and post["quality"]["done"]
    assert state.is_done("write", 1, 1, "chapter")
    calls = len(llm.calls)
    writer.write_chapter(1, 1, scene_entry(), BIBLE)
    assert len(llm.calls) == calls


def test_quality_bar_stops_after_the_allowed_redrafts(tmp_path):
    low = {"score": 3, "weakest_scene": 2, "problem": "Still weak."}
    llm = ScriptedLLM(
        complete=[("CURRENT VERSION OF THIS SCENE", REWRITE), ("Write this scene:", SCENE_PROSE)],
        complete_json=[("Score this chapter", low)],
    )
    config, state = make(tmp_path, llm, review=review(chapter_min_score=6, chapter_redrafts=1))
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE)
    post = json.loads(state.step_path("write", 1, 1, "post").read_text())
    assert len(post["quality"]["rounds"]) == 2  # first score, one redraft, final score
    assert len(llm.prompts("complete", "CURRENT VERSION OF THIS SCENE")) == 1


def test_continuity_audit_fixes_only_verified_contradictions(tmp_path):
    audit = {"contradictions": [
        {"scene": 1, "quote": "I stepped into the warehouse.", "fact": "Daniel is locked in a cell",
         "fix": "Show how he got out."},
        {"scene": 2, "quote": "Daniel rode a horse into town.", "fact": "invented"},
    ]}
    llm = ScriptedLLM(
        complete=[("CURRENT VERSION OF THIS SCENE", REWRITE), ("Write this scene:", SCENE_PROSE)],
        complete_json=[("continuity errors", audit)],
    )
    config, state = make(tmp_path, llm, review=review(continuity_audit=True))
    ledger = {"locations": ["Daniel is locked in a cell"], "used_bits": ["x"]}
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE, ledger=ledger)
    prompt = llm.prompts("json", "continuity errors")[0]
    assert "Daniel is locked in a cell" in prompt and '"used_bits"' not in prompt
    rewrites = llm.prompts("complete", "CURRENT VERSION OF THIS SCENE")
    assert len(rewrites) == 1 and "contradicts the facts: Daniel is locked in a cell" in rewrites[0]
    post = json.loads(state.step_path("write", 1, 1, "post").read_text())
    assert post["audit"]["fixed"] == [1] and len(post["audit"]["contradictions"]) == 1


def test_no_audit_without_a_ledger(tmp_path):
    llm = ScriptedLLM(complete=[("Write this scene:", SCENE_PROSE)])
    config, state = make(tmp_path, llm, review=review(continuity_audit=True))
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE)
    assert not llm.prompts("json", "continuity errors")


# ---------------------------------------------------------------------------
# Whole-book revision
# ---------------------------------------------------------------------------


def test_book_revision_applies_targeted_scene_rewrites_once(tmp_path):
    issues = {"issues": [
        {"chapter": 2, "scene": 1, "problem": "Repeats chapter 1's argument.", "fix": "Vary it."},
        {"chapter": 9, "scene": 1, "problem": "No such chapter."},
    ]}
    llm = ScriptedLLM(
        complete=[("CURRENT VERSION OF THIS SCENE", REWRITE), ("Write this scene:", SCENE_PROSE)],
        complete_json=[("editor of a whole novel", issues)],
    )
    config, state = make(tmp_path, llm, review=review(book_revision=True))
    writer = Writer(config, state, llm)
    for chapter in (1, 2):
        write_json(state.step_path("write", 1, chapter, "plan"), {"scenes": scene_entry()["scenes"]})
        writer.write_chapter(1, chapter, scene_entry(), BIBLE)
        state.step_path("write", 1, chapter, "summary").write_text(f"Summary {chapter}.", encoding="utf-8")
    record = writer.revise_book(1, outline_of(2), BIBLE, {"used_bits": []}, threads_block="- T1: the key")
    prompt = llm.prompts("json", "editor of a whole novel")[0]
    assert "Summary 2." in prompt and "Scene 1: Daniel and Sarah argue." in prompt and "T1: the key" in prompt
    assert len(record["issues"]) == 1 and record["issues"][0]["applied"] is True
    assert "Repeats chapter 1's argument. Fix: Vary it." in llm.prompts("complete", "CURRENT VERSION")[0]
    assert store_of(writer, 2)["0"]["prose"] == REWRITE
    assert store_of(writer, 1)["0"]["prose"] == SCENE_PROSE
    calls = len(llm.calls)
    writer.revise_book(1, outline_of(2), BIBLE, {"used_bits": []})
    assert len(llm.calls) == calls  # resumed from book_review.json


def test_book_revision_off_makes_no_calls(tmp_path):
    llm = ScriptedLLM()
    config, state = make(tmp_path, llm, review=review(book_revision=False))
    assert Writer(config, state, llm).revise_book(1, outline_of(2), BIBLE, None) == {}
    assert llm.calls == []


# ---------------------------------------------------------------------------
# Safety nets: an unattended run must never make a book worse or stop
# because an editing step failed.
# ---------------------------------------------------------------------------


def failing(prompt):
    raise LLMError("the model returned broken JSON three times")


def test_quality_bar_keeps_the_old_scene_when_the_rewrite_is_worse(tmp_path):
    scores = [{"score": 3, "weakest_scene": 1, "problem": "The opening drags."},
              {"score": 7, "weakest_scene": 1, "problem": "Fine."}]
    llm = ScriptedLLM(
        complete=[("CURRENT VERSION OF THIS SCENE", "I left."),  # less than half as long
                  ("Write this scene:", SCENE_PROSE)],
        complete_json=[("Score this chapter", scores)],
    )
    config, state = make(tmp_path, llm, review=review(chapter_min_score=6))
    writer = Writer(config, state, llm)
    writer.write_chapter(1, 1, scene_entry(), BIBLE)
    assert len(llm.prompts("complete", "CURRENT VERSION OF THIS SCENE")) >= 1
    assert store_of(writer)["0"]["prose"] == SCENE_PROSE
    assert "kept the old scene" in (state.root / "progress.log").read_text(encoding="utf-8")
    assert state.is_done("write", 1, 1, "chapter")


@pytest.mark.parametrize("cycle, needle, event", [
    ({"chapter_min_score": 6}, "Score this chapter", "event=quality"),
    ({"continuity_audit": True}, "continuity errors", "event=audit"),
])
def test_a_failing_chapter_check_is_skipped_not_fatal(tmp_path, cycle, needle, event):
    llm = ScriptedLLM(complete=[("Write this scene:", SCENE_PROSE)],
                      complete_json=[(needle, failing)])
    config, state = make(tmp_path, llm, review=review(**cycle))
    ledger = {"locations": ["Daniel is in the warehouse"], "used_bits": []}
    writer = Writer(config, state, llm)
    writer.write_chapter(1, 1, scene_entry(), BIBLE, ledger=ledger)
    assert state.is_done("write", 1, 1, "chapter")
    assert store_of(writer)["0"]["prose"] == SCENE_PROSE
    log = (state.root / "progress.log").read_text(encoding="utf-8")
    assert event in log and "skipped" in log


def test_book_revision_failure_is_skipped_not_fatal(tmp_path):
    llm = ScriptedLLM(complete=[("Write this scene:", SCENE_PROSE)],
                      complete_json=[("editor of a whole novel", failing)])
    config, state = make(tmp_path, llm, review=review(book_revision=True))
    writer = Writer(config, state, llm)
    for chapter in (1, 2):
        writer.write_chapter(1, chapter, scene_entry(), BIBLE)
        state.step_path("write", 1, chapter, "summary").write_text("Summary.", encoding="utf-8")
    record = writer.revise_book(1, outline_of(2), BIBLE, {"used_bits": []})
    assert record["issues"] == []
    assert not llm.prompts("complete", "CURRENT VERSION")
    assert store_of(writer, 2)["0"]["prose"] == SCENE_PROSE


# ---------------------------------------------------------------------------
# Scene index
# ---------------------------------------------------------------------------


def test_scene_index_finds_related_earlier_scenes(tmp_path):
    _, state = make(tmp_path, None)
    scene_memory.record_chapter(state, 1, 1, [
        {"summary": "Daniel and Sarah argue in the warehouse about the key.",
         "characters": ["Sarah 'Slayer' Vance"], "location": "warehouse"},
        {"summary": "A goblin sells soup.", "characters": [], "location": "market"},
    ])
    scene_memory.record_chapter(state, 1, 4, [
        {"summary": "Sarah argues again.", "characters": ["Sarah 'Slayer' Vance"]},
    ])
    entries = scene_memory.load_index(state)
    card = {"summary": "Sarah wants the key back.", "characters": ["Sarah 'Slayer' Vance"],
            "location": "warehouse"}
    found = scene_memory.related(entries, card, 1, 5, limit=3)
    assert [(e["chapter"], e["scene"]) for e in found] == [(1, 1)]  # chapter 4 is too recent
    scene_memory.record_chapter(state, 1, 1, [{"summary": "Replaced.", "characters": []}])
    assert [e["summary"] for e in scene_memory.load_index(state) if e["chapter"] == 1] == ["Replaced."]


def test_related_scenes_reach_the_scene_prompt(tmp_path):
    llm = ScriptedLLM(complete=[("Write this scene:", SCENE_PROSE)])
    config, state = make(tmp_path, llm)
    scene_memory.record_chapter(state, 1, 1, [
        {"summary": "Daniel and Sarah argue about the warehouse map.",
         "characters": ["Sarah 'Slayer' Vance"], "location": "warehouse"},
    ])
    Writer(config, state, llm).write_chapter(1, 3, scene_entry(), BIBLE)
    prompt = llm.prompts("complete", "Write this scene:")[0]
    assert "EARLIER SCENES THAT CONNECT TO THIS ONE" in prompt
    assert "Book 1, chapter 1, scene 1 (warehouse): Daniel and Sarah argue about the warehouse map." in prompt


# ---------------------------------------------------------------------------
# Promise schedule
# ---------------------------------------------------------------------------


def test_thread_book_tracks_threads_from_arc_and_ledger(tmp_path):
    _, state = make(tmp_path, None)
    threads = ThreadBook(state)
    threads.add_arc_setups(1, {"setups": [{"setup": "the cracked ring", "payoff": "opens the door",
                                           "pays_off_in": 1}]})
    threads.add_arc_setups(1, {"setups": [{"setup": "again"}]})  # once per book
    threads.schedule(1, 1, 10, final_book=False, max_age=3)
    threads.sync_from_ledger({"open_threads": ["who sent the box?"]}, 1, 1)
    threads.sync_from_ledger({"open_threads": ["who sent the box?", "dup"]}, 1, 1)  # idempotent
    assert [(t["id"], t["source"]) for t in threads.threads] == [("T1", "arc"), ("T2", "ledger")]
    threads.save()

    reloaded = ThreadBook(state)
    for chapter in (2, 3):
        reloaded.schedule(1, chapter, 10, final_book=False, max_age=3)
        reloaded.sync_from_ledger({"open_threads": ["who sent the box?"]}, 1, chapter)
    block, required = reloaded.schedule(1, 4, 10, final_book=False, max_age=3)
    assert set(required) == {"T1", "T2"}  # both untouched for 3 chapters
    assert "T2: who sent the box? [OVERDUE: untouched for 3 chapters" in block

    reloaded.touch([{"advances": ["T2"], "resolves": ["t1"]}], 1, 4)
    assert reloaded.threads[0]["status"] == "resolved"  # arc set-up resolved by the plan
    reloaded.sync_from_ledger({"open_threads": []}, 1, 4)
    assert reloaded.threads[1]["status"] == "resolved"  # ledger thread dropped by the fold
    assert reloaded.schedule(1, 5, 10, final_book=False, max_age=3) == ("", [])


def test_last_chapters_must_resolve_due_threads(tmp_path):
    _, state = make(tmp_path, None)
    threads = ThreadBook(state)
    threads.add_arc_setups(1, {"setups": [{"setup": "later", "pays_off_in": 2},
                                          {"setup": "now", "pays_off_in": 1}]})
    block, required = threads.schedule(1, 9, 10, final_book=False, max_age=0)
    assert required == ["T2"] and "T2: now [MUST RESOLVE NOW" in block
    threads.sync_from_ledger({"open_threads": ["loose end"]}, 1, 9)
    _, required = threads.schedule(2, 10, 10, final_book=True, max_age=0)
    assert set(required) == {"T1", "T2", "T3"}  # series finale: everything


class RetryingLLM(ScriptedLLM):
    """Like LLMClient.complete_json: retries a failed validator, then LLMError."""

    def complete_json(self, prompt, schema_validator=None, **kwargs):
        for _attempt in range(2):
            answer = self._answer(self.json_rules, prompt, "json")
            answer = json.loads(json.dumps(answer))
            try:
                if schema_validator is not None:
                    schema_validator(answer)
                return answer
            except ValueError:
                continue
        raise LLMError("validator kept failing")


def plan_with(**threads):
    plan = json.loads(json.dumps(CHAPTER_PLAN))
    plan["scenes"][0].update(threads)
    return plan


def test_chapter_plan_must_pick_up_required_threads(tmp_path):
    llm = RetryingLLM(complete_json=[("Plan the scenes", [plan_with(), plan_with(advances="T3 and t4")])])
    config, state = make(tmp_path, llm)
    plan = Writer(config, state, llm).plan_chapter(
        1, 1, outline_of(2), BIBLE, threads_block="- T3: the box [OVERDUE]", required_threads=["T3"],
    )
    assert plan["scenes"][0]["advances"] == ["T3", "T4"]
    assert plan["scenes"][1]["resolves"] == []
    assert "T3: the box [OVERDUE]" in llm.prompts("json", "Plan the scenes")[0]


def test_chapter_plan_falls_back_when_threads_cannot_be_placed(tmp_path):
    llm = RetryingLLM(complete_json=[("Plan the scenes", plan_with())])
    config, state = make(tmp_path, llm)
    plan = Writer(config, state, llm).plan_chapter(1, 1, outline_of(2), BIBLE, required_threads=["T9"])
    assert len(plan["scenes"]) == 2
    assert "event=threads book=1 chapter=1 chapter plan could not place required threads T9" in (
        state.root / "progress.log").read_text(encoding="utf-8")


def test_pipeline_records_scene_index_and_threads(tmp_path, monkeypatch):
    from tests.test_trial import Engine, scripted_llm

    import os
    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        llm = scripted_llm()
        config, state = make(tmp_path, llm, trial={"chapters": 2, "audio": False})
        main.run_pipeline(config, state, llm, engine=Engine(),
                          reporter=ProgressReporter(root=state.root))
    finally:
        os.chdir(old)
    entries = scene_memory.load_index(state)
    assert {(e["book"], e["chapter"]) for e in entries} == {(1, 1), (1, 2)}
    threads = json.loads(state.step_path("series", 0, 0, "threads").read_text())
    assert threads["synced"] == ["1:1", "1:2"] and threads["touched"] == ["1:1", "1:2"]
    assert threads["clock"] == 2  # one series-wide position per chapter


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_review_cycle_settings_load_and_round_trip(tmp_path):
    config = Config.load(write_config(
        tmp_path,
        review={"enabled": True, "cut_pass": False, "cut_max_share": 0.2, "chapter_min_score": 7,
                "chapter_redrafts": 1, "continuity_audit": False, "book_revision": False,
                "book_revision_max_fixes": 2},
        planning={"outline_review": True, "related_scenes": 5, "thread_max_age": 6},
    ))
    assert (config.cut_pass, config.cut_max_share, config.chapter_min_score) == (False, 0.2, 7)
    assert (config.chapter_redrafts, config.continuity_audit, config.book_revision) == (1, False, False)
    assert (config.book_revision_max_fixes, config.related_scenes, config.thread_max_age) == (2, 5, 6)
    out = tmp_path / "round.yaml"
    config.dump(out)
    assert Config.load(out) == config


@pytest.mark.parametrize("extra, message", [
    ({"review": {"cut_max_share": 0.9}}, "cut_max_share"),
    ({"review": {"chapter_min_score": 11}}, "chapter_min_score"),
    ({"planning": {"related_scenes": -1}}, "related_scenes"),
    ({"planning": {"memory": 3}}, "unknown planning"),
])
def test_review_cycle_setting_errors(tmp_path, extra, message):
    with pytest.raises(ConfigError, match=message):
        Config.load(write_config(tmp_path, **extra))
