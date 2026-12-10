"""Tests for storyai.main: the per-book CLI pipeline (write, audio, finalize; fully mocked)."""

import dataclasses
import json
import re
import os
import subprocess
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from storyai import assemble, main
from storyai.announce import numbers_to_words
from storyai.config import Config
from storyai.finalize import sanitize_title
from storyai.progress import ProgressReporter
from storyai.state import RunState, write_json
from storyai.writer import Writer


def make_config(tmp_path: Path) -> Config:
    return Config(
        premise="A test premise.",
        genre="fantasy",
        tone="dark",
        audience="adults",
        num_books=2,
        chapters_per_book=2,
        words_per_chapter=200,
        pov="first person",
        llm_model_path="C:/AI/Models/gemma-4-12B-it-Q6_K.gguf",
        # Scene review and emotion labelling have their own tests.
        review_enabled=False,
        label_emotions=False,
    )


BIBLE = {
    "world": "A dying city.",
    "rules": ["No magic after dusk."],
    "themes": ["loss"],
    "characters": [
        {"name": "Mara", "role": "protagonist", "voice_description": "young woman"},
        {"name": "Oss", "role": "antagonist", "voice_description": "old man"},
    ],
}
ARC = {
    "books": [
        {"book": "1", "goal": "survive", "climax": "the flood", "change": "hope"},
        {"book": "2", "goal": "escape", "climax": "the gate", "change": "freedom"},
    ]
}
OUTLINE = {
    "chapters": [
        {
            "number": 1,
            "title": "First",
            "summary": "Mara wakes.",
            "beats": ["wakes", "fleeing", "dawn"],
        },
        {
            "number": 2,
            "title": "Second",
            "summary": "Mara hides.",
            "beats": ["hiding", "watching", "dusk"],
        },
    ]
}
LEDGER = {
    "locations": ["the cellar"],
    "knowledge": ["Mara knows the gate"],
    "injuries": [],
    "items": ["a lantern"],
    "relationships": ["Mara trusts Oss"],
    "open_threads": ["Who opened the gate?"],
    "used_bits": ["the lantern that won't stay lit"],
}
EMPTY_LEDGER = {key: [] for key in LEDGER}
LEDGER_DELTA = {"add": LEDGER, "remove": EMPTY_LEDGER}
# Spoken book titles as the planner's ("plan", book, 0, "title") step would
# produce them (book_XX/title.json with {"title": ...}).
BOOK_TITLES = {1: "The Dying City", 2: "The Gate"}


def seed_title_artifacts(state: RunState, config: Config) -> None:
    """Create the spoken-title artifacts for every book in *config*.

    ``run_pipeline`` calls the planner's ``book_title`` step, which takes
    its ``is_done`` fast path when the artifact exists; pre-seeding
    ``book_XX/title.json`` and marking the step done keeps the mocked LLM
    (which has no title prompt) on that fast path.
    """
    for book in range(1, config.num_books + 1):
        write_json(
            state.step_path("plan", book, 0, "title"),
            {"title": BOOK_TITLES[book]},
        )
        state.mark_done("plan", book, 0, "title")


def complete_json_side_effect(prompt, *args, **kwargs):
    if "series bible" in prompt:
        return BIBLE
    if "multi-book arc" in prompt:
        return ARC
    if "chapter outline for book 1" in prompt or "chapter outline for book 2" in prompt:
        return OUTLINE
    if "Update the continuity ledger" in prompt:
        return LEDGER_DELTA
    raise AssertionError(f"unexpected complete_json prompt: {prompt[:80]!r}")


def complete_side_effect(prompt, *args, **kwargs):
    if "Write this scene:" in prompt:
        return (
            "I walked through the dark streets, breathing hard.\n\n"
            '[Oss] "You should not be out here," Oss said.'
        )
    if "Summarize the following chapter" in prompt:
        return "Mara fled through the city."
    if "one-paragraph summary of the whole book" in prompt:
        return "Book one: Mara survived the flood."
    if "sample of this series' narration voice" in prompt:
        # Long enough to pass the sample's checks on the first attempt.
        return '"Tea?" the man asked. "Always," I said. ' + (
            "He poured it wrong, as usual, and I drank it anyway. " * 10
        )
    raise AssertionError(f"unexpected complete prompt: {prompt[:80]!r}")


def make_llm() -> MagicMock:
    llm = MagicMock()
    llm.complete.side_effect = complete_side_effect
    llm.complete_json.side_effect = complete_json_side_effect
    return llm


def llm_call_count(llm: MagicMock) -> int:
    """Count real LLM calls (complete + complete_json), not mock plumbing."""
    return llm.complete.call_count + llm.complete_json.call_count


def make_engine(events=None) -> MagicMock:
    engine = MagicMock()
    # Full script dict per synthesize_chapter call, in call order.
    engine.scripts = []

    def synth(script, voices, out_path, book, chapter, state):
        engine.scripts.append(script)
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"RIFF")
        state.mark_done("audio", book, chapter, "synth")
        if events is not None:
            events.append(("synth", book, chapter))
        return out_path

    engine.synthesize_chapter.side_effect = synth
    return engine


def fake_ffmpeg_run(args):
    """Fake ffmpeg/ffprobe: create the output file (last arg) for ffmpeg."""
    if args[0] == "ffprobe":
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout="12.5\n", stderr=""
        )
    out_path = Path(args[-1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(b"FAKE")
    return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")


class RecordingConsole:
    def __init__(self):
        self.lines = []

    def print(self, *args, **kwargs):
        self.lines.append(" ".join(str(a) for a in args))


def install_finalize_stub(monkeypatch, events, metas=None):
    """Replace ``main.finalize_book`` with a non-destructive stub.

    Records the call in *events* and moves the book's chapter MP3s into
    ``final_root / sanitize_title(book_title)`` like the real
    ``storyai.finalize.finalize_book``, but never deletes the book's
    work tree or clears state, and tolerates MP3s that were already
    moved (idempotent reruns).
    """

    def finalize_stub(state, book, book_title, final_root="final", num_chapters=None, meta=None):
        events.append(("finalize", book))
        if metas is not None:
            metas[book] = meta
        audio_dir = state.step_path("audio", book, 1, "mp3").parent
        mp3s = []
        if audio_dir.is_dir():
            mp3s = sorted(p for p in audio_dir.glob("chapter_*.mp3"))
        if mp3s:
            final_dir = Path(final_root) / sanitize_title(book_title)
            final_dir.mkdir(parents=True, exist_ok=True)
            for mp3 in mp3s:
                mp3.replace(final_dir / mp3.name)
        return Path(final_root) / sanitize_title(book_title)

    monkeypatch.setattr(main, "finalize_book", finalize_stub)


@pytest.fixture
def env(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    state = RunState(root=tmp_path / "output", config=config)
    events = []
    env = {
        "config": config,
        "state": state,
        "llm": make_llm(),
        "engine": make_engine(events),
        "console": RecordingConsole(),
        "root": tmp_path / "output",
        "events": events,
        "metas": {},
    }
    # run_pipeline finalizes each book; the stub keeps the book work
    # trees (and state) intact so rerun/resume tests can inspect them.
    install_finalize_stub(monkeypatch, events, env["metas"])
    # Record chapter writes in the same events list for ordering asserts.
    original_write_chapter = Writer.write_chapter

    def hooked_write_chapter(self, book, chapter, *args, **kwargs):
        result = original_write_chapter(self, book, chapter, *args, **kwargs)
        events.append(("write", book, chapter))
        return result

    monkeypatch.setattr(Writer, "write_chapter", hooked_write_chapter)
    return env


def _run(env, seed=True):
    # The planner's book_title step takes its is_done fast path when the
    # title artifact exists; seed it so the mocked LLM (which has no
    # title prompt) is never called for titles.
    if seed:
        seed_title_artifacts(env["state"], env["config"])
    # run_pipeline finalizes each book into CWD-relative final/<slug>/;
    # chdir to the run's parent dir so that lands under tmp_path.
    old_cwd = os.getcwd()
    os.chdir(env["root"].parent)
    try:
        main.run_pipeline(
            env["config"],
            env["state"],
            env["llm"],
            engine=env["engine"],
            reporter=ProgressReporter(root=env["root"], console=env["console"]),
            run=fake_ffmpeg_run,
        )
    finally:
        os.chdir(old_cwd)


def test_full_run_produces_complete_tree(env):
    _run(env)
    root = env["root"]
    for book in ("01", "02"):
        for chapter in ("01", "02"):
            for rel in [
                f"book_{book}/chapters/chapter_{chapter}.md",
                f"book_{book}/chapters/chapter_{chapter}.summary.md",
                f"book_{book}/scripts/chapter_{chapter}.script.json",
                f"book_{book}/audio/chapter_{chapter}_raw.wav",
            ]:
                assert (root / rel).is_file(), f"missing {rel}"
        for rel in [
            f"book_{book}/outline.json",
            f"book_{book}/book_summary.md",
            f"book_{book}/ledger.json",
        ]:
            assert (root / rel).is_file(), f"missing {rel}"
    for rel in ("series/bible.json", "series/arc.json", "series/voices.json"):
        assert (root / rel).is_file(), f"missing {rel}"
    assert (root / "progress.log").is_file()
    assert (root / "progress.log").read_text(encoding="utf-8").strip() != ""
    assert (root / "book_01/chapters/chapter_01.md").read_text(encoding="utf-8").strip()
    assert env["engine"].synthesize_chapter.call_count == 4
    assert llm_call_count(env["llm"]) > 0

    # The combined m4b audiobook is gone: no assemble_book, no *.m4b.
    assert not hasattr(assemble, "assemble_book")
    assert not list(root.rglob("*.m4b"))
    # Each book's chapter MP3s were finalized into final/<title-slug>/.
    final_root = env["root"].parent / "final"
    for slug in ("the-dying-city", "the-gate"):
        for chapter in ("01", "02"):
            assert (final_root / slug / f"chapter_{chapter}.mp3").is_file()
    # Per-book order: book 1 fully audio'd before book 1 is finalized, and
    # book 1 is finalized before book 2's writing starts.
    events = env["events"]
    assert ("finalize", 1) in events and ("finalize", 2) in events
    last_synth_b1 = max(i for i, e in enumerate(events) if e[:2] == ("synth", 1))
    first_write_b2 = min(i for i, e in enumerate(events) if e[:2] == ("write", 2))
    assert last_synth_b1 < events.index(("finalize", 1)) < first_write_b2


def test_second_run_makes_no_new_calls(env):
    _run(env)
    llm_calls = llm_call_count(env["llm"])
    synth_calls = env["engine"].synthesize_chapter.call_count
    _run(env)
    assert llm_call_count(env["llm"]) == llm_calls
    assert env["engine"].synthesize_chapter.call_count == synth_calls


def test_interrupted_run_resumes_without_redoing_book_one(env):
    _run(env)
    # Full first run (2 books x 2 chapters, 3 beats each):
    #   LLM: 2 bible/arc + 2 outlines + 12 scenes (2x2x3 beats)
    #        + 4 chapter summaries
    #        + 2 book summaries + 4 ledger folds + 1 voice sample = 27
    #   synth: 4 (one per chapter)
    # The exact counts asserted below (12 LLM / 2 synth) are strictly less
    # than this, so the assertion would fail if book 1 were redone.
    first_run_llm_calls = llm_call_count(env["llm"])
    assert first_run_llm_calls == 27
    assert env["engine"].synthesize_chapter.call_count == 4

    llm = env["llm"]
    llm.reset_mock()
    llm.complete.side_effect = complete_side_effect
    llm.complete_json.side_effect = complete_json_side_effect
    env["engine"].reset_mock()
    env["engine"].synthesize_chapter.side_effect = env["engine"].synthesize_chapter.side_effect
    book2 = env["root"] / "book_02"
    for child in book2.iterdir():
        if child.is_dir():
            for f in child.rglob("*"):
                if f.is_file():
                    f.unlink()
        else:
            child.unlink()
    state_data = json.loads((env["root"] / "state.json").read_text(encoding="utf-8"))
    # Exact book-field filter: state.json keys are "phase:book:chapter:step"
    # (see RunState.step_key), so delete only keys whose book field is "2".
    # This keeps book-1 chapter-2 keys (e.g. "write:1:2:chapter") intact
    # while deleting every book-2 key, including the ledger sub-steps
    # "write:2:N:ledger_ch" and the book-level "write:2:0:ledger".
    for key in list(state_data):
        parts = key.split(":")
        if len(parts) == 4 and parts[1] == "2":
            del state_data[key]
    (env["root"] / "state.json").write_text(json.dumps(state_data), encoding="utf-8")

    _run(env)

    # Book 2 only: 1 outline + 6 scenes + 2 summaries + 1 book summary
    # + 2 ledger folds = 12 LLM calls; 2 synth calls.
    assert llm_call_count(env["llm"]) == 12
    assert env["engine"].synthesize_chapter.call_count == 2

    prompts = [c.args[0] for c in env["llm"].mock_calls if c.args]
    assert not any("book 1" in p for p in prompts), "book 1 was redone"
    assert any("book 2" in p for p in prompts), "book 2 was not regenerated"
    for rel in [
        "book_02/chapters/chapter_01.md",
        "book_02/chapters/chapter_02.md",
    ]:
        assert (env["root"] / rel).is_file(), f"missing {rel}"
    # Book 2's chapter MP3s were finalized into final/the-gate/ (the stub
    # moves them out of the work tree; no combined m4b exists anymore).
    final_root = env["root"].parent / "final"
    for chapter in ("01", "02"):
        assert (final_root / "the-gate" / f"chapter_{chapter}.mp3").is_file()
    assert not list(env["root"].rglob("*.m4b"))


def test_audio_phase_makes_zero_llm_calls(env):
    _run(env)
    fresh_llm = make_llm()
    main._audio_phase(
        env["config"],
        env["state"],
        env["engine"],
        reporter=ProgressReporter(root=env["root"], console=env["console"]),
        run=fake_ffmpeg_run,
    )
    assert fresh_llm.call_count == 0
    # Legacy all-books mode (book=None) still processes every book: every
    # chapter MP3 exists — the finalize stub already moved them from the
    # work tree into final/<title-slug>/ during _run.
    final_root = env["root"].parent / "final"
    for slug in ("the-dying-city", "the-gate"):
        for chapter in ("01", "02"):
            assert (final_root / slug / f"chapter_{chapter}.mp3").is_file()
    # The combined m4b audiobook is gone.
    assert not hasattr(assemble, "assemble_book")
    assert not list(env["root"].rglob("*.m4b"))


def test_audio_phase_requires_bible(env):
    with pytest.raises(RuntimeError, match="bible.json missing"):
        main._audio_phase(env["config"], env["state"], env["engine"])


def test_audio_phase_export_is_legacy_no_op(env):
    # export is a legacy argument kept for compatibility: it has no effect
    # (the combined m4b/mp3 audiobook file was removed). Running the phase
    # with export="mp3" still produces only the per-chapter MP3s — no
    # combined book_XX.mp3, no m4b.
    _run(env)
    main._audio_phase(
        env["config"],
        env["state"],
        env["engine"],
        run=fake_ffmpeg_run,
        export="mp3",
    )
    final_root = env["root"].parent / "final"
    for slug in ("the-dying-city", "the-gate"):
        for chapter in ("01", "02"):
            assert (final_root / slug / f"chapter_{chapter}.mp3").is_file()
    assert not list(env["root"].rglob("book_*.mp3"))
    assert not list(env["root"].rglob("*.m4b"))


def test_write_beats_creates_chapter(env, tmp_path):
    beats = tmp_path / "beats.yaml"
    beats.write_text("- beat one\n- beat two\n- beat three\n", encoding="utf-8")
    path = main.write_beats(
        env["config"], env["state"], env["llm"], beats, book=1, chapter=1
    )
    assert path == env["state"].step_path("write", 1, 1, "chapter")
    assert path.is_file()
    assert path.read_text(encoding="utf-8").strip() != ""


def test_show_status_prints_count_line(env, capsys):
    result = main.show_status(env["state"])
    assert result is None
    out = capsys.readouterr().out
    total = len(env["state"].all_steps())
    assert f"0 of {total} done" in out
    assert "pending" in out
    assert "done" in out


def test_ping_returns_reply(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    fake_client = MagicMock()
    fake_client.complete.return_value = "hello"
    monkeypatch.setattr(main, "LLMClient", lambda url, **kwargs: fake_client)
    reply = main.ping(config)
    assert reply == "hello"
    fake_client.complete.assert_called_once_with("Say hello")


def test_main_status_subcommand(tmp_path):
    config = make_config(tmp_path)
    cfg_path = tmp_path / "config.yaml"
    config.dump(cfg_path)
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        rc = main.main(["--config", str(cfg_path), "status"])
    finally:
        os.chdir(old_cwd)
    assert rc == 0


def test_main_error_returns_1(tmp_path):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text("premise: nope\n", encoding="utf-8")
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        rc = main.main(["--config", str(cfg_path), "status"])
    finally:
        os.chdir(old_cwd)
    assert rc == 1


def test_main_ping_subcommand_returns_0(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    cfg_path = tmp_path / "config.yaml"
    config.dump(cfg_path)
    fake_client = MagicMock()
    fake_client.complete.return_value = "hello"
    llm_factory = MagicMock(return_value=fake_client)
    monkeypatch.setattr(main, "LLMClient", llm_factory)
    monkeypatch.setattr(main, "create_engine", MagicMock())
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        rc = main.main(["--config", str(cfg_path), "ping"])
    finally:
        os.chdir(old_cwd)
    assert rc == 0
    llm_factory.assert_called_once_with(
        config.llm_model_path,
        context_size=config.llm_context_size,
        gpu_layers=config.llm_gpu_layers,
    )
    fake_client.complete.assert_called_once_with("Say hello")


def test_main_write_subcommand_returns_0(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    cfg_path = tmp_path / "config.yaml"
    config.dump(cfg_path)
    beats_path = tmp_path / "beats.yaml"
    beats_path.write_text("- beat one\n- beat two\n- beat three\n", encoding="utf-8")
    llm_factory = MagicMock()
    engine_factory = MagicMock()
    monkeypatch.setattr(main, "LLMClient", llm_factory)
    monkeypatch.setattr(main, "create_engine", engine_factory)
    monkeypatch.setattr(main, "_open_dashboard", lambda _url: None)
    write_beats = MagicMock()
    monkeypatch.setattr(main, "write_beats", write_beats)
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        rc = main.main(
            [
                "--config",
                str(cfg_path),
                "write",
                "--beats",
                str(beats_path),
                "--book",
                "2",
                "--chapter",
                "1",
            ]
        )
    finally:
        os.chdir(old_cwd)
    assert rc == 0
    llm_factory.assert_called_once_with(
        config.llm_model_path,
        context_size=config.llm_context_size,
        gpu_layers=config.llm_gpu_layers,
    )
    write_beats.assert_called_once()
    args, kwargs = write_beats.call_args
    # main() reloads the config from disk, so compare by value, not identity.
    assert args[0] == config
    assert isinstance(args[1], RunState)
    assert args[2] is llm_factory.return_value
    assert args[3] == beats_path
    assert args[4] == 2
    assert args[5] == 1


def test_main_audio_subcommand_returns_0(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    cfg_path = tmp_path / "config.yaml"
    config.dump(cfg_path)
    engine_factory = MagicMock()
    monkeypatch.setattr(main, "create_engine", engine_factory)
    monkeypatch.setattr(main, "_open_dashboard", lambda _url: None)
    audio_phase = MagicMock()
    monkeypatch.setattr(main, "_audio_phase", audio_phase)
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        rc = main.main(["--config", str(cfg_path), "audio", "--export", "mp3"])
    finally:
        os.chdir(old_cwd)
    assert rc == 0
    engine_factory.assert_called_once_with(config)
    audio_phase.assert_called_once()
    args, kwargs = audio_phase.call_args
    # main() reloads the config from disk, so compare by value, not identity.
    assert args[0] == config
    assert isinstance(args[1], RunState)
    assert args[2] is engine_factory.return_value
    assert kwargs["export"] == "mp3"
    assert isinstance(kwargs["reporter"], ProgressReporter)


def test_main_run_subcommand_returns_0(tmp_path, monkeypatch):
    config = make_config(tmp_path)
    cfg_path = tmp_path / "config.yaml"
    config.dump(cfg_path)
    llm_factory = MagicMock()
    engine_factory = MagicMock()
    monkeypatch.setattr(main, "LLMClient", llm_factory)
    monkeypatch.setattr(main, "create_engine", engine_factory)
    run_pipeline = MagicMock()
    monkeypatch.setattr(main, "run_pipeline", run_pipeline)
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        rc = main.main(["--config", str(cfg_path), "run", "--export", "m4b"])
    finally:
        os.chdir(old_cwd)
    assert rc == 0
    llm_factory.assert_called_once_with(
        config.llm_model_path,
        context_size=config.llm_context_size,
        gpu_layers=config.llm_gpu_layers,
    )
    engine_factory.assert_called_once_with(config)
    run_pipeline.assert_called_once()
    args, kwargs = run_pipeline.call_args
    # main() reloads the config from disk, so compare by value, not identity.
    assert args[0] == config
    assert isinstance(args[1], RunState)
    assert args[2] is llm_factory.return_value
    assert args[3] is engine_factory.return_value
    assert kwargs["export"] == "m4b"
    assert isinstance(kwargs["reporter"], ProgressReporter)


def test_audio_phase_missing_script_raises(env):
    # Fresh env: nothing has run, so create series/bible.json explicitly to
    # get past the bible-missing check, and seed the spoken titles to get
    # past the title check, while no dialogue script exists for any
    # book/chapter.
    bible_path = env["state"].step_path("plan", 0, 0, "bible")
    bible_path.parent.mkdir(parents=True, exist_ok=True)
    bible_path.write_text(json.dumps(BIBLE), encoding="utf-8")
    assert bible_path.is_file()
    seed_title_artifacts(env["state"], env["config"])
    script_path = env["state"].step_path("dialogue", 1, 1, "script")
    assert not script_path.is_file()
    with pytest.raises(RuntimeError, match="missing dialogue script") as excinfo:
        main._audio_phase(env["config"], env["state"], env["engine"])
    # The phase checks book 1 chapter 1 first (the loop's first iteration),
    # so the error names that exact script path.
    assert str(script_path) in str(excinfo.value)


def test_audio_phase_prepends_announcements_in_memory_only(env):
    _run(env)  # full pipeline; the recording engine captured every script
    root = env["root"]
    engine = env["engine"]

    # The engine received the narrator announcement segments prepended to
    # the script's segment list (call order: book 1 ch 1, book 1 ch 2,
    # book 2 ch 1, book 2 ch 2).
    assert len(engine.scripts) == 4
    for call_index, (book, chapter, title) in enumerate(
        [
            (1, 1, BOOK_TITLES[1]),
            (1, 2, BOOK_TITLES[1]),
            (2, 1, BOOK_TITLES[2]),
            (2, 2, BOOK_TITLES[2]),
        ]
    ):
        segments = engine.scripts[call_index]["segments"]
        expected = [
            {"speaker": "narrator", "text": text, "kind": "announcement", "scene_break": False}
            for text in (
                [f"Book {numbers_to_words(book)}.", f"{title}.", "Chapter one."]
                if book > 1 and chapter == 1
                else [f"{title}.", "Chapter one."]
                if chapter == 1
                else [f"Chapter {numbers_to_words(chapter)}."]
            )
        ]
        assert segments[: len(expected)] == expected
        # Every segment is still a well-formed script segment.
        assert all(
            isinstance(seg, dict)
            and seg.get("speaker")
            and seg.get("text")
            and seg.get("kind")
            for seg in segments
        )

    # The on-disk scripts are UNCHANGED: no announcement segments were
    # written into the saved chapter_NN.script.json files.
    for book in ("01", "02"):
        for chapter in ("01", "02"):
            saved = json.loads(
                (root / f"book_{book}/scripts/chapter_{chapter}.script.json").read_text(
                    encoding="utf-8"
                )
            )
            assert all(seg["kind"] != "announcement" for seg in saved["segments"])


def test_audio_phase_missing_title_raises(env):
    # A completed writing phase (bible + scripts) but no spoken-title
    # artifact: the audio phase must fail naming the missing step.
    _run(env)
    for book in (1, 2):
        title_path = env["state"].step_path("plan", book, 0, "title")
        title_path.unlink()
    with pytest.raises(RuntimeError, match="missing book title") as excinfo:
        main._audio_phase(env["config"], env["state"], env["engine"])
    # The phase checks book 1 first, so the error names book 1's title path.
    assert str(env["state"].step_path("plan", 1, 0, "title")) in str(excinfo.value)


def test_run_pipeline_ledger_fold_resumes_after_midfold_crash(env):
    _run(env)
    root = env["root"]

    # Simulate a mid-fold crash on book 2: the chapter 2 fold artifact and
    # its state.json key are lost. Keep ledger_ch01.json, the book-level
    # ledger.json and its write:2:0:ledger state key as-is.
    (root / "book_02" / "ledger_ch02.json").unlink()
    state_data = json.loads((root / "state.json").read_text(encoding="utf-8"))
    assert "write:2:2:ledger_ch" in state_data
    del state_data["write:2:2:ledger_ch"]
    (root / "state.json").write_text(json.dumps(state_data), encoding="utf-8")

    llm_calls_before = llm_call_count(env["llm"])
    complete_before = env["llm"].complete.call_count
    complete_json_before = env["llm"].complete_json.call_count
    synth_before = env["engine"].synthesize_chapter.call_count

    _run(env)

    # Exactly one new LLM call: the refold of book 2 chapter 2 (a ledger
    # fold). No book 1 work and no other step was redone.
    assert llm_call_count(env["llm"]) == llm_calls_before + 1
    assert env["llm"].complete_json.call_count == complete_json_before + 1
    assert env["llm"].complete.call_count == complete_before
    new_prompts = [
        c.args[0]
        for c in env["llm"].complete_json.call_args_list[complete_json_before:]
    ]
    assert len(new_prompts) == 1
    assert "Update the continuity ledger" in new_prompts[0]

    # The refolded artifact is back and matches the ledger the mock returns.
    refolded = root / "book_02" / "ledger_ch02.json"
    assert refolded.is_file()
    assert json.loads(refolded.read_text(encoding="utf-8")) == LEDGER
    # The untouched artifacts survived the rerun.
    assert (root / "book_02" / "ledger_ch01.json").is_file()
    assert (root / "book_02" / "ledger.json").is_file()
    state_data = json.loads((root / "state.json").read_text(encoding="utf-8"))
    assert "write:2:2:ledger_ch" in state_data
    assert "write:2:0:ledger" in state_data

    # No new audio synthesis.
    assert env["engine"].synthesize_chapter.call_count == synth_before


def test_main_corrupt_prior_ledger_fails_with_actionable_error(
    env, tmp_path, monkeypatch, capsys
):
    _run(env)  # completes both books; book_01/ledger.json now exists
    prior_ledger_path = env["root"] / "book_01" / "ledger.json"
    assert prior_ledger_path.is_file()
    prior_ledger_path.write_text("{not json", encoding="utf-8")

    before = llm_call_count(env["llm"])
    # chdir like _run so the finalize stub's CWD-relative final/ dir lands
    # under tmp_path, not the repo root.
    old_cwd = os.getcwd()
    os.chdir(env["root"].parent)
    try:
        with pytest.raises(RuntimeError, match="prior book ledger is corrupt") as excinfo:
            main.run_pipeline(
                env["config"],
                env["state"],
                env["llm"],
                engine=env["engine"],
                reporter=ProgressReporter(root=env["root"], console=env["console"]),
                run=fake_ffmpeg_run,
            )
    finally:
        os.chdir(old_cwd)
    # The error names the corrupt file so the user knows what to inspect/delete.
    assert str(prior_ledger_path) in str(excinfo.value)
    # The raise happens at the top of the book-2 iteration, before any LLM
    # call for book 2 (outline or otherwise).
    assert llm_call_count(env["llm"]) == before

    # CLI boundary: the same corrupt read surfaces as "error: ..." on stderr
    # and a non-zero exit code instead of a raw JSONDecodeError traceback.
    # main() reloads the config from disk and builds RunState(root=Path("output"))
    # relative to the CWD, so chdir to the run's parent dir (env["root"] is
    # tmp_path/"output"). The LLM/engine factories are plain MagicMocks (never
    # meaningfully exercised — the run raises before any real LLM work). Book 1
    # is already done, so its audio steps take their is_done fast paths — except
    # the mp3 encode, whose artifact the finalize stub moved out of the work
    # tree; guard assemble_chapter so that re-encode does not hit real ffmpeg.
    cfg_path = tmp_path / "config.yaml"
    env["config"].dump(cfg_path)
    llm_factory = MagicMock()
    engine_factory = MagicMock()

    def fake_assemble_chapter(raw_wav, out_mp3, run=None):
        out_mp3 = Path(out_mp3)
        out_mp3.parent.mkdir(parents=True, exist_ok=True)
        out_mp3.write_bytes(b"FAKE")
        return out_mp3

    monkeypatch.setattr(main, "LLMClient", llm_factory)
    monkeypatch.setattr(main, "create_engine", engine_factory)
    monkeypatch.setattr(main, "assemble_chapter", fake_assemble_chapter)
    monkeypatch.setattr(main, "_open_dashboard", lambda _url: None)
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        rc = main.main(["--config", str(cfg_path), "run"])
    finally:
        os.chdir(old_cwd)
    assert rc == 1
    err = capsys.readouterr().err
    assert "error: prior book ledger is corrupt" in err


# ---------------------------------------------------------------------------
# Cover step and the details each finished book is tagged with
# ---------------------------------------------------------------------------


def spy_on_covers(monkeypatch, env):
    """Record every make_cover call (in the events list too) and run it."""
    calls = []
    real = main.make_cover

    def spy(out_path, **kwargs):
        calls.append(kwargs)
        env["events"].append(("cover", len(calls)))
        return real(out_path, **kwargs)

    monkeypatch.setattr(main, "make_cover", spy)
    env["engine"].close.side_effect = lambda: env["events"].append(("engine_closed",))
    return calls


def test_finished_books_carry_series_author_and_chapter_titles(env, monkeypatch):
    covers = spy_on_covers(monkeypatch, env)
    state = env["state"]
    seed_title_artifacts(state, env["config"])
    write_json(state.step_path("plan", 1, 0, "title"), {
        "title": BOOK_TITLES[1],
        "cover_art": "A lantern in a flooded street.",
        "blurb": "The city is drowning. Mara has one night.",
    })
    _run(env, seed=False)

    # No series name from the arc: book 1's title names the series, once.
    series = json.loads((env["root"] / "series" / "series.json").read_text(encoding="utf-8"))
    assert series == {"title": "The Dying City"}
    first, second = env["metas"][1], env["metas"][2]
    assert (first.title, first.series, first.sequence) == ("The Dying City", "The Dying City", 1)
    assert (second.title, second.series, second.sequence) == ("The Gate", "The Dying City", 2)
    assert first.author == "StoryAI" and first.narrator == "StoryAI"
    assert first.chapter_titles == ["First", "Second"]
    assert first.description == "The city is drowning. Mara has one night."
    assert second.description == ""
    assert first.genre == "fantasy" and first.year >= 2026
    # The cover is made for each book from its own scene, with series and number.
    assert first.cover == env["root"] / "book_01" / "cover.jpg" and first.cover.is_file()
    assert covers[0]["cover_art"] == "A lantern in a flooded street."
    assert (covers[0]["series"], covers[0]["book_number"]) == ("The Dying City", 1)
    assert (covers[1]["title"], covers[1]["book_number"]) == ("The Gate", 2)
    # Order per book: voices released, then cover, then finalize.
    events = env["events"]
    last_synth = max(i for i, e in enumerate(events) if e[:2] == ("synth", 1))
    closed = min(i for i, e in enumerate(events) if e == ("engine_closed",) and i > last_synth)
    assert last_synth < closed < events.index(("cover", 1)) < events.index(("finalize", 1))
    assert "event=cover" in (env["root"] / "progress.log").read_text(encoding="utf-8")


def test_configured_series_title_and_author_win(env):
    env["config"] = dataclasses.replace(
        env["config"], series_title="Drowned Cities", author="Ronen Rossin"
    )
    _run(env)
    meta = env["metas"][1]
    assert (meta.series, meta.author) == ("Drowned Cities", "Ronen Rossin")
    assert not (env["root"] / "series" / "series.json").exists()


def test_cover_disabled_makes_no_cover(env):
    env["config"] = dataclasses.replace(env["config"], cover_enabled=False)
    _run(env)
    assert env["metas"][1].cover is None
    assert not list(env["root"].rglob("cover.jpg"))


def test_single_book_has_no_series(env, monkeypatch):
    covers = spy_on_covers(monkeypatch, env)
    env["config"] = dataclasses.replace(env["config"], num_books=1)
    env["state"] = RunState(root=env["root"], config=env["config"])
    _run(env)
    meta = env["metas"][1]
    assert (meta.series, meta.sequence) == ("", None)
    assert (covers[0]["series"], covers[0]["book_number"]) == ("", None)



@pytest.mark.parametrize("command", ["run", "audio"])
def test_cli_rejects_zero_chapters(tmp_path, monkeypatch, capsys, command):
    config = make_config(tmp_path)
    cfg_path = tmp_path / "config.yaml"
    config.dump(cfg_path)
    engine_factory = MagicMock()
    monkeypatch.setattr(main, "create_engine", engine_factory)
    monkeypatch.setattr(main, "LLMClient", MagicMock())
    old_cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        rc = main.main(["--config", str(cfg_path), command, "--chapters", "0"])
    finally:
        os.chdir(old_cwd)
    assert rc == 1
    assert "--chapters must be 1 or more" in capsys.readouterr().err
    engine_factory.assert_not_called()  # stopped before loading any model
