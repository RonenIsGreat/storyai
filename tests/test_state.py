"""Unit tests for storyai.state (atomic writes, run state, resume)."""

import json

import pytest

from storyai.state import RunState, atomic_write, write_json


# ----------------------------------------------------------------------
# atomic_write
# ----------------------------------------------------------------------


def test_atomic_write_writes_content_and_leaves_no_tmp(tmp_path):
    target = tmp_path / "sub" / "artifact.json"
    atomic_write(target, "hello world")

    assert target.read_text(encoding="utf-8") == "hello world"
    # No temp file remains on success (neither the .tmp nor anywhere up the tree).
    leftovers = [p for p in target.parent.iterdir() if p.name.endswith(".tmp")]
    assert leftovers == []


def test_atomic_write_replaces_existing_content(tmp_path):
    target = tmp_path / "artifact.txt"
    atomic_write(target, "first")
    atomic_write(target, "second")

    assert target.read_text(encoding="utf-8") == "second"


def test_atomic_write_accepts_bytes(tmp_path):
    target = tmp_path / "blob.bin"
    atomic_write(target, b"\x00\x01\xff")

    assert target.read_bytes() == b"\x00\x01\xff"


def test_write_json_round_trips(tmp_path):
    target = tmp_path / "data.json"
    obj = {"books": 3, "chapters": [1, 2, 3], "note": "héllo"}
    write_json(target, obj)

    assert json.loads(target.read_text(encoding="utf-8")) == obj
    # Pretty-printed (indent=2), so not a single line.
    assert "\n  " in target.read_text(encoding="utf-8")


# ----------------------------------------------------------------------
# RunState: is_done / mark_done
# ----------------------------------------------------------------------


def test_is_done_false_before_mark_done_true_after(tmp_path):
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)
    step = ("write", 1, 3, "chapter")
    path = state.step_path(*step)

    # No artifact, no state entry.
    assert state.is_done(*step) is False

    # Artifact exists but state.json does not mention it yet.
    atomic_write(path, "# Chapter 3\n")
    assert state.is_done(*step) is False

    # Record completion -> done.
    state.mark_done(*step)
    assert state.is_done(*step) is True

    # state.json records the step key with a timestamp.
    recorded = json.loads(state.state_file.read_text(encoding="utf-8"))
    assert set(recorded) == {"write:1:3:chapter"}
    assert isinstance(recorded["write:1:3:chapter"], str)


def test_artifact_without_state_entry_is_not_done(tmp_path):
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)
    step = ("plan", 1, 0, "outline")
    atomic_write(state.step_path(*step), "{}")

    # Artifact alone could be a half-finished leftover: not done.
    assert state.is_done(*step) is False
    assert state.completed_steps() == []


def test_resume_simulation_delete_later_artifact(tmp_path):
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)
    step_a = ("write", 1, 1, "chapter")
    step_b = ("write", 1, 2, "chapter")

    for step in (step_a, step_b):
        atomic_write(state.step_path(*step), f"# {step[3]}\n")
        state.mark_done(*step)

    assert state.is_done(*step_a) is True
    assert state.is_done(*step_b) is True

    # Simulate a crash / deleted output: the later artifact is gone.
    state.step_path(*step_b).unlink()

    # Earlier step stays done; the later one re-opens for redo.
    assert state.is_done(*step_a) is True
    assert state.is_done(*step_b) is False
    assert state.next_incomplete([step_a, step_b]) == step_b


def test_completed_steps_and_next_incomplete(tmp_path):
    state = RunState(root=tmp_path, num_books=2, chapters_per_book=2)
    # is_done needs artifact + state entry, so create both for done steps.
    for step in (("plan", 0, 0, "bible"), ("plan", 0, 0, "arc")):
        atomic_write(state.step_path(*step), "{}")
        state.mark_done(*step)

    assert state.completed_steps() == ["plan:0:0:arc", "plan:0:0:bible"]

    pending = [
        ("plan", 0, 0, "bible"),
        ("plan", 0, 0, "arc"),
        ("audio", 0, 0, "voices"),
        ("plan", 1, 0, "outline"),
    ]
    assert state.next_incomplete(pending) == ("audio", 0, 0, "voices")
    atomic_write(state.step_path("audio", 0, 0, "voices"), "{}")
    state.mark_done("audio", 0, 0, "voices")
    assert state.next_incomplete(pending) == ("plan", 1, 0, "outline")


def test_mark_done_is_atomic_and_idempotent(tmp_path):
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)
    state.mark_done("plan", 0, 0, "bible")
    state.mark_done("plan", 0, 0, "bible")

    # Still exactly one entry, still valid JSON, no .tmp left behind.
    recorded = json.loads(state.state_file.read_text(encoding="utf-8"))
    assert list(recorded) == ["plan:0:0:bible"]
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())


def test_clear_book_removes_only_that_books_keys(tmp_path):
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)
    # Series-level (book=0) and book 2 keys must survive a book 1 clear.
    for key in (
        "plan:0:0:bible",
        "audio:0:0:voices",
        "write:1:1:chapter",
        "write:1:24:ledger_ch",
        "audio:1:0:finalized",
        "write:2:1:chapter",
        "audio:2:0:finalized",
    ):
        state.mark_done(*RunState.parse_step_key(key))

    state.clear_book(1)

    recorded = json.loads(state.state_file.read_text(encoding="utf-8"))
    assert set(recorded) == {
        "plan:0:0:bible",
        "audio:0:0:voices",
        "write:2:1:chapter",
        "audio:2:0:finalized",
    }
    # Atomic rewrite: still valid JSON, no .tmp left behind.
    assert not any(p.name.endswith(".tmp") for p in tmp_path.iterdir())


def test_clear_book_without_state_file_is_a_noop(tmp_path):
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)

    state.clear_book(1)

    assert not state.state_file.exists()
    assert state.completed_steps() == []


# ----------------------------------------------------------------------
# Step paths and registry
# ----------------------------------------------------------------------


def test_step_path_zero_padding(tmp_path):
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)

    assert state.step_path("write", 1, 3, "chapter") == (
        tmp_path / "book_01" / "chapters" / "chapter_03.md"
    )
    assert state.step_path("write", 1, 3, "summary") == (
        tmp_path / "book_01" / "chapters" / "chapter_03.summary.md"
    )
    assert state.step_path("dialogue", 1, 3, "script") == (
        tmp_path / "book_01" / "scripts" / "chapter_03.script.json"
    )
    assert state.step_path("audio", 1, 3, "synth") == (
        tmp_path / "book_01" / "audio" / "chapter_03_raw.wav"
    )
    assert state.step_path("audio", 1, 3, "mp3") == (
        tmp_path / "book_01" / "audio" / "chapter_03.mp3"
    )


def test_step_path_series_and_book_level(tmp_path):
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)

    assert state.step_path("plan", 0, 0, "bible") == tmp_path / "series" / "bible.json"
    assert state.step_path("plan", 0, 0, "arc") == tmp_path / "series" / "arc.json"
    assert state.step_path("audio", 0, 0, "voices") == tmp_path / "series" / "voices.json"
    assert state.step_path("plan", 2, 0, "outline") == tmp_path / "book_02" / "outline.json"
    assert state.step_path("write", 2, 0, "book_summary") == (
        tmp_path / "book_02" / "book_summary.md"
    )
    assert state.step_path("write", 2, 0, "ledger") == tmp_path / "book_02" / "ledger.json"
    assert state.step_path("audio", 2, 0, "finalized") == (
        tmp_path / "series" / "finalized_book_02.json"
    )


def test_step_path_accepts_config_like_object(tmp_path):
    class FakeConfig:
        num_books = 3
        chapters_per_book = 24

    state = RunState(root=tmp_path, config=FakeConfig())
    assert state.num_books == 3
    assert state.chapters_per_book == 24
    assert state.step_path("write", 1, 1, "chapter") == (
        tmp_path / "book_01" / "chapters" / "chapter_01.md"
    )


def test_unknown_step_raises(tmp_path):
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)
    with pytest.raises(KeyError, match="unknown step"):
        state.step_path("write", 1, 1, "nope")


def test_out_of_range_counts_rejected(tmp_path):
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)
    with pytest.raises(ValueError, match="book 4 out of range"):
        state.step_path("write", 4, 1, "chapter")
    with pytest.raises(ValueError, match="chapter 25 out of range"):
        state.step_path("write", 1, 25, "chapter")
    # Book-level steps require book >= 1.
    with pytest.raises(ValueError, match="requires book >= 1"):
        state.step_path("plan", 0, 0, "outline")


def test_all_steps_full_run_order(tmp_path):
    state = RunState(root=tmp_path, num_books=2, chapters_per_book=2)
    steps = state.all_steps()

    # 3 series steps + per book (outline + title + 2*6 chapter steps + 3 book steps).
    # The per-chapter sequence is (chapter, summary, script, ledger_ch, synth, mp3);
    # ledger_ch is the TD-1 fold sub-step.
    assert len(steps) == 3 + 2 * (2 + 12 + 3)
    assert steps[0] == ("plan", 0, 0, "bible")
    assert steps[1] == ("plan", 0, 0, "arc")
    assert steps[2] == ("audio", 0, 0, "voices")
    assert steps[3] == ("plan", 1, 0, "outline")
    assert steps[4] == ("plan", 1, 0, "title")
    assert steps[5] == ("write", 1, 1, "chapter")
    assert steps[6] == ("write", 1, 1, "summary")
    assert steps[7] == ("dialogue", 1, 1, "script")
    assert steps[8] == ("write", 1, 1, "ledger_ch")
    # Last book ends with its finalization receipt.
    assert steps[-1] == ("audio", 2, 0, "finalized")

    # Every enumerated step resolves to a path under the root.
    for step in steps:
        assert state.step_path(*step).is_relative_to(tmp_path)


def test_all_steps_uses_finalized_not_m4b(tmp_path):
    state = RunState(root=tmp_path, num_books=2, chapters_per_book=2)
    steps = state.all_steps()

    # Each book ends with its finalization receipt, never the m4b step.
    for book in (1, 2):
        assert ("audio", book, 0, "finalized") in steps
        assert ("audio", book, 0, "m4b") not in steps
    # The receipt is a series-level artifact (sibling of bible.json).
    assert state.step_path("audio", 1, 0, "finalized") == (
        tmp_path / "series" / "finalized_book_01.json"
    )


# --- T-VF-014 tests ---


def test_load_state_corrupt_json_raises(tmp_path):
    """A state.json that is not valid JSON raises ValueError (pinned message)."""
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)
    artifact = state.step_path("write", 1, 1, "chapter")
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("chapter text", encoding="utf-8")
    state.state_file.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValueError, match="corrupt state file"):
        state.is_done("write", 1, 1, "chapter")


def test_load_state_non_dict_raises(tmp_path):
    """A state.json whose root is a JSON array raises ValueError (pinned message)."""
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)
    artifact = state.step_path("write", 1, 1, "chapter")
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text("chapter text", encoding="utf-8")
    state.state_file.write_text("[1, 2, 3]", encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a JSON object"):
        state.is_done("write", 1, 1, "chapter")


# --- T-VF-017 tests ---


def test_step_path_invalid_numbers_raise_type_error(tmp_path):
    """bool, negative, and float book/chapter values raise TypeError."""
    state = RunState(root=tmp_path, num_books=3, chapters_per_book=24)
    for bad in (True, -1, 1.5):
        with pytest.raises(TypeError, match="must be a non-negative int"):
            state.step_path("write", bad, 1, "chapter")
        with pytest.raises(TypeError, match="must be a non-negative int"):
            state.step_path("write", 1, bad, "chapter")


# --- T5 tests ---


def test_parse_step_key_round_trips():
    """parse_step_key is the inverse of step_key: the original 4-tuple comes
    back with book/chapter as ints."""
    for step in (
        ("write", 1, 3, "chapter"),
        ("audio", 2, 1, "synth"),
        ("plan", 0, 0, "bible"),
    ):
        key = RunState.step_key(*step)
        assert RunState.parse_step_key(key) == step
        # Parsed book/chapter are real ints (not strings).
        phase, book, chapter, name = RunState.parse_step_key(key)
        assert isinstance(book, int) and not isinstance(book, bool)
        assert isinstance(chapter, int) and not isinstance(chapter, bool)
