"""Trial runs (first N chapters of book 1), continuing them, and the
carry-over of a finalized book's summary and ledger into the next book."""

import argparse
import os
from pathlib import Path

import pytest

from storyai import main
from storyai.progress import ProgressReporter
from tests.test_adaptive_pipeline import (
    BIBLE, BOOK_PLAN, CHAPTER_PLAN, LEDGER_DELTA, SCENE_PROSE, VOICE_SAMPLE, ScriptedLLM, make,
    outline_of,
)

ARC = {"books": [
    {"book": "1", "goal": "g1", "climax": "c1", "change": "x1"},
    {"book": "2", "goal": "g2", "climax": "c2", "change": "x2"},
]}


def scripted_llm():
    outlines = {1: outline_of(3), 2: outline_of(2)}
    return ScriptedLLM(
        complete=[
            ("Write this scene:", SCENE_PROSE),
            ("Summarize the following chapter", "Daniel survived."),
            ("one-paragraph summary of the whole book", "Book one summary."),
            ("narration voice", VOICE_SAMPLE),
        ],
        complete_json=[
            ("series bible", BIBLE),
            ("multi-book arc", ARC),
            ("Plan book", BOOK_PLAN),
            ("Review this chapter outline", {"issues": []}),
            ("Write the chapter outline",
             lambda p: outlines[1] if "book 1 of" in p else outlines[2]),
            ("Plan the scenes of chapter", CHAPTER_PLAN),
            ("Update the continuity ledger", LEDGER_DELTA),
            ("Choose the spoken title", {"title": "A Title"}),
        ],
    )


class Engine:
    def __init__(self):
        self.calls = []

    def synthesize_chapter(self, script, voices, out_path, book, chapter, state):
        self.calls.append((book, chapter))
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(b"RIFF")
        state.mark_done("audio", book, chapter, "synth")
        return Path(out_path)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    def fake_assemble(raw, mp3, run=None):
        Path(mp3).write_bytes(b"MP3")

    monkeypatch.setattr(main, "assemble_chapter", fake_assemble)
    old = os.getcwd()
    os.chdir(tmp_path)
    yield tmp_path
    os.chdir(old)


def run(config, state, llm, engine):
    main.run_pipeline(config, state, llm, engine=engine,
                      reporter=ProgressReporter(root=state.root))


def test_trial_writes_and_voices_only_the_first_chapters(workdir, capsys):
    llm = scripted_llm()
    config, state = make(workdir, llm, trial={"chapters": 2})
    engine = Engine()
    run(config, state, llm, engine)

    # The whole book is planned, but only chapters 1-2 are written and voiced.
    assert state.is_done("plan", 1, 0, "outline")
    assert [state.is_done("write", 1, c, "chapter") for c in (1, 2, 3)] == [True, True, False]
    assert engine.calls == [(1, 1), (1, 2)]
    assert state.is_done("audio", 1, 2, "mp3")
    # No book summary, no finalize, no book 2.
    assert not state.is_done("write", 1, 0, "book_summary")
    assert not state.is_done("audio", 1, 0, "finalized")
    assert not llm.prompts("json", "Plan book 2")
    out = capsys.readouterr().out
    assert "Trial run finished: book 1, chapters 1-2 with audio." in out
    assert "run --full" in out


def test_trial_sends_chapter_quality_to_the_dashboard(workdir):
    llm = scripted_llm()
    config, state = make(workdir, llm, trial={"chapters": 2, "audio": False})
    reporter = ProgressReporter(root=state.root)
    main.run_pipeline(config, state, llm, engine=Engine(), reporter=reporter)
    rows = reporter.snapshot()["quality"]
    assert [(r["book"], r["chapter"]) for r in rows] == [(1, 1), (1, 2)]
    assert all(r["words"] > 0 and "dialogue" in r for r in rows)


def test_trial_without_audio_stops_after_writing(workdir, capsys):
    llm = scripted_llm()
    config, state = make(workdir, llm, trial={"chapters": 1, "audio": False})
    engine = Engine()
    run(config, state, llm, engine)
    assert state.is_done("write", 1, 1, "chapter")
    assert engine.calls == []
    assert "writing only, no audio" in capsys.readouterr().out


def test_trial_continues_into_a_full_run(workdir):
    llm = scripted_llm()
    config, state = make(workdir, llm, trial={"chapters": 2})
    engine = Engine()
    run(config, state, llm, engine)
    scene_calls = len(llm.prompts("complete", "Write this scene:"))

    # Continue: same output folder, trial removed.
    full, state = make(workdir, llm)
    run(full, state, llm, engine)

    # Chapters 1-2 were reused: only chapter 3 of book 1 and book 2 were drafted.
    chapter_plan_prompts = llm.prompts("json", "Plan the scenes of chapter 1")
    assert len(chapter_plan_prompts) == 2  # book 1 ch 1 (trial) + book 2 ch 1
    assert len(llm.prompts("complete", "Write this scene:")) > scene_calls
    # Audio for chapters 1-2 was not synthesized again.
    assert engine.calls.count((1, 1)) == 1 and engine.calls.count((1, 2)) == 1
    assert (1, 3) in engine.calls and (2, 2) in engine.calls
    assert state.is_done("audio", 1, 0, "finalized")
    assert state.is_done("audio", 2, 0, "finalized")
    assert (workdir / "final").is_dir()


def test_finalized_book_still_feeds_the_next_book(workdir):
    llm = scripted_llm()
    config, state = make(workdir, llm)
    run(config, state, llm, Engine())

    # Book 1's work tree is gone, but its summary and ledger were kept.
    assert not (state.root / "book_01").exists()
    assert state.step_path("series", 1, 0, "book_summary").read_text(encoding="utf-8")
    assert state.step_path("series", 1, 0, "ledger").is_file()
    # Book 2 was planned with book 1's summary and started from its ledger.
    assert "Book one summary." in llm.prompts("json", "Plan book 2")[0]
    book2_first_fold = llm.prompts("json", "Update the continuity ledger")[3]
    assert "a rubber chicken" in book2_first_fold


def test_rerun_after_finalize_skips_finished_books(workdir):
    llm = scripted_llm()
    config, state = make(workdir, llm)
    engine = Engine()
    run(config, state, llm, engine)
    calls, synth = len(llm.calls), len(engine.calls)
    run(config, state, llm, engine)
    assert len(llm.calls) == calls
    assert len(engine.calls) == synth


def test_run_options_override_the_trial_section(tmp_path):
    config, _ = make(tmp_path, None, trial={"chapters": 3})
    ns = argparse.Namespace
    assert main._apply_run_options(config, ns(full=True)).trial_active is False
    assert main._apply_run_options(config, ns(chapters=5)).trial_chapters == 5
    quiet = main._apply_run_options(config, ns(no_audio=True))
    assert quiet.trial_chapters == 3 and quiet.trial_audio is False
    plain, _ = make(tmp_path, None)
    assert main._apply_run_options(plain, ns(chapters=2)).trial_chapters == 2
    with pytest.raises(ValueError, match="trial runs"):
        main._apply_run_options(plain, ns(no_audio=True))
    assert main._progress_totals(main._apply_run_options(plain, ns(chapters=2)))[:2] == (1, 2)


def test_trial_config_validation(tmp_path):
    from storyai.config import Config, ConfigError
    from tests.test_adaptive_pipeline import write_config

    config = Config.load(write_config(tmp_path, trial={"chapters": 2, "audio": False}))
    assert config.trial_active and config.trial_chapters == 2 and not config.trial_audio
    assert Config.load(write_config(tmp_path, trial={"chapters": 0})).trial_active is False
    for bad, message in (({"chapters": -1}, "trial.chapters"),
                         ({"audio": "no"}, "true or false"),
                         ({"chapter": 2}, "unknown trial")):
        with pytest.raises(ConfigError, match=message):
            Config.load(write_config(tmp_path, trial=bad))


def test_trial_makes_the_cover_for_an_early_look(workdir, capsys):
    llm = scripted_llm()
    config, state = make(workdir, llm, trial={"chapters": 1, "audio": False}, author="Ronen Rossin")
    run(config, state, llm, Engine())
    cover = state.step_path("audio", 1, 0, "cover")
    assert cover.is_file()
    assert f"Cover:    {cover}" in capsys.readouterr().out
    # The full run reuses it rather than making a new one.
    before = cover.read_bytes()
    full, state = make(workdir, llm, author="Ronen Rossin")
    run(full, state, llm, Engine())
    book = workdir / "final" / "Ronen Rossin" / "A Title" / "Book 1 - A Title"
    assert (book / "cover.jpg").read_bytes() == before


def test_full_run_writes_an_audiobookshelf_library(workdir, monkeypatch):
    from storyai import finalize

    tagged = []

    def fake_tag(src, dst, tags, cover=None, run=None):
        tagged.append((dst.name, tags))
        dst.write_bytes(src.read_bytes())
        return dst

    monkeypatch.setattr(finalize, "tag_mp3", fake_tag)
    llm = scripted_llm()
    config, state = make(workdir, llm, author="Ronen Rossin")
    run(config, state, llm, Engine())

    series = workdir / "final" / "Ronen Rossin" / "A Title"
    assert sorted(p.name for p in series.iterdir()) == ["Book 1 - A Title", "Book 2 - A Title"]
    book1 = series / "Book 1 - A Title"
    assert sorted(p.name for p in book1.iterdir()) == [
        "01 - Ch 1.mp3", "02 - Ch 2.mp3", "03 - Ch 3.mp3",
        "A Title.epub", "A Title.md",
        "cover.jpg", "metadata.opf", "reader.txt", "report.md",
    ]
    assert "## Chapter 1: Ch 1" in (book1 / "A Title.md").read_text(encoding="utf-8")
    assert (workdir / "output" / "archive" / "book_01.zip").is_file()
    assert (workdir / "output" / "series" / "report_book_01.md").is_file()
    names = [name for name, _ in tagged]
    assert names == ["01 - Ch 1.mp3", "02 - Ch 2.mp3", "03 - Ch 3.mp3", "01 - Ch 1.mp3", "02 - Ch 2.mp3"]
    tags = tagged[3][1]
    assert tags["album"] == "A Title" and tags["artist"] == "Ronen Rossin"
    assert tags["series"] == "A Title" and tags["series-part"] == "2" and tags["track"] == "1/2"
    assert not list((workdir / "output").glob("book_0*"))  # work trees removed
    assert not list((workdir / "output" / "series").glob("finalizing_*"))
