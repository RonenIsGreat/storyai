"""Unit tests for storyai.finalize (sanitize_title, finalize_book).

All filesystem activity happens under ``tmp_path``: the output tree is
``tmp_path/output`` and the final root is ``tmp_path/final``. No real
ffmpeg is involved — the chapter MP3s are dummy files.
"""

import json

import pytest

from storyai.assemble import AssemblyError
from storyai.finalize import finalize_book, sanitize_title
from storyai.state import RunState

BOOK_TITLE = "The Long Road Home"
SLUG = "the-long-road-home"


# ---------------------------------------------------------------------------
# sanitize_title
# ---------------------------------------------------------------------------


def test_sanitize_title_basic():
    assert sanitize_title("The Long Road Home") == "the-long-road-home"


def test_sanitize_title_collapses_non_alphanumerics():
    # Punctuation runs collapse into a single '-'; digits survive.
    assert sanitize_title("A Song! For You & Me (2nd ed.)") == "a-song-for-you-me-2nd-ed"


def test_sanitize_title_strips_edge_dashes():
    assert sanitize_title("  --Hello, World--  ") == "hello-world"


def test_sanitize_title_caps_at_60_chars():
    assert len(sanitize_title("x" * 100)) == 60
    assert sanitize_title("x" * 100) == "x" * 60


def test_sanitize_title_falls_back_to_book_when_empty():
    for title in ("", "---", "!!!", "  "):
        assert sanitize_title(title) == "book"


# ---------------------------------------------------------------------------
# finalize_book
# ---------------------------------------------------------------------------


def make_state(tmp_path, num_books=2, chapters_per_book=3) -> RunState:
    """RunState over ``tmp_path/output`` with a book_01 work tree."""
    state = RunState(
        root=tmp_path / "output", num_books=num_books, chapters_per_book=chapters_per_book
    )
    return state


def make_book_tree(state: RunState, book: int = 1) -> None:
    """Create the book's work tree with its chapter MP3s (dummy content)."""
    audio_dir = state.step_path("audio", book, 1, "mp3").parent
    audio_dir.mkdir(parents=True)
    for i in range(1, state.chapters_per_book + 1):
        (audio_dir / f"chapter_{i:02d}.mp3").write_bytes(b"\x00" * 16)
    # A non-mp3 leftover that must be removed with the work tree.
    (state.root / f"book_{book:02d}" / "ledger.json").write_text("{}", encoding="utf-8")


def mark_audio_steps_done(state: RunState, book: int = 1) -> None:
    """Record the book's audio step keys in state.json (artifacts exist)."""
    for chapter in range(1, state.chapters_per_book + 1):
        state.mark_done("audio", book, chapter, "mp3")
    state.mark_done("write", book, 0, "ledger")


def test_finalize_book_moves_mp3s_and_cleans_up(tmp_path):
    state = make_state(tmp_path)
    make_book_tree(state)
    mark_audio_steps_done(state)

    final_dir = finalize_book(state, 1, BOOK_TITLE, final_root=tmp_path / "final")

    # MP3s live under final/<slug>/ with their original names.
    assert final_dir == tmp_path / "final" / SLUG
    assert sorted(p.name for p in final_dir.iterdir()) == [
        "chapter_01.mp3",
        "chapter_02.mp3",
        "chapter_03.mp3",
    ]
    # The work tree is gone (mp3s moved out, leftovers deleted).
    assert not (state.root / "book_01").exists()

    # state.json: no book-1 keys left EXCEPT the series-level receipt key.
    recorded = json.loads(state.state_file.read_text(encoding="utf-8"))
    assert set(recorded) == {"audio:1:0:finalized"}
    assert isinstance(recorded["audio:1:0:finalized"], str)

    # The receipt lives at series level and lists the 3 chapters.
    receipt_path = state.step_path("audio", 1, 0, "finalized")
    assert receipt_path == state.root / "series" / "finalized_book_01.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["final"] == str(final_dir)
    assert receipt["chapters"] == 3
    assert receipt["book_title"] == BOOK_TITLE
    assert isinstance(receipt["finalized_at"], str)

    # The receipt is a done step (artifact + state key).
    assert state.is_done("audio", 1, 0, "finalized")


def test_finalize_book_idempotent_second_call_returns_same_path(tmp_path):
    state = make_state(tmp_path)
    make_book_tree(state)
    mark_audio_steps_done(state)

    first = finalize_book(state, 1, BOOK_TITLE, final_root=tmp_path / "final")
    mp3_bytes = {p.name: p.read_bytes() for p in first.iterdir()}

    # Simulate a rerun on a fresh RunState object (resume from disk).
    state2 = make_state(tmp_path)
    second = finalize_book(state2, 1, BOOK_TITLE, final_root=tmp_path / "final")

    # Fast path: same path, nothing re-moved or duplicated.
    assert second == first
    assert sorted(p.name for p in second.iterdir()) == sorted(mp3_bytes)
    assert all(p.read_bytes() == mp3_bytes[p.name] for p in second.iterdir())
    # Exactly one receipt, still the only book-1 key in state.json.
    recorded = json.loads(state.state_file.read_text(encoding="utf-8"))
    assert set(recorded) == {"audio:1:0:finalized"}


def test_finalize_book_missing_chapter_raises_before_any_move(tmp_path):
    state = make_state(tmp_path)
    make_book_tree(state)
    (state.step_path("audio", 1, 2, "mp3")).unlink()

    with pytest.raises(AssemblyError) as excinfo:
        finalize_book(state, 1, BOOK_TITLE, final_root=tmp_path / "final")

    # Names the missing file; nothing was moved or cleaned up.
    assert "chapter_02.mp3" in str(excinfo.value)
    assert (state.step_path("audio", 1, 1, "mp3")).is_file()
    assert (state.step_path("audio", 1, 3, "mp3")).is_file()
    assert (state.root / "book_01").exists()
    assert not (tmp_path / "final").exists()
    assert not state.state_file.exists()


def test_finalize_book_missing_all_chapters_lists_them(tmp_path):
    state = make_state(tmp_path)
    # Work tree exists but has no chapter MP3s at all.
    (state.root / "book_01" / "audio").mkdir(parents=True)

    with pytest.raises(AssemblyError) as excinfo:
        finalize_book(state, 1, BOOK_TITLE, final_root=tmp_path / "final")

    for name in ("chapter_01.mp3", "chapter_02.mp3", "chapter_03.mp3"):
        assert name in str(excinfo.value)


def test_finalize_book_collision_appends_suffix(tmp_path):
    state = make_state(tmp_path)
    make_book_tree(state)
    mark_audio_steps_done(state)
    # Pre-existing directory with the same slug.
    existing = tmp_path / "final" / SLUG
    existing.mkdir(parents=True)
    (existing / "old.mp3").write_bytes(b"old")

    final_dir = finalize_book(state, 1, BOOK_TITLE, final_root=tmp_path / "final")

    assert final_dir == tmp_path / "final" / f"{SLUG}-2"
    assert sorted(p.name for p in final_dir.iterdir()) == [
        "chapter_01.mp3",
        "chapter_02.mp3",
        "chapter_03.mp3",
    ]
    # The pre-existing directory is untouched.
    assert (existing / "old.mp3").read_bytes() == b"old"
    # The receipt points at the suffixed dir.
    receipt = json.loads(state.step_path("audio", 1, 0, "finalized").read_text(encoding="utf-8"))
    assert receipt["final"] == str(final_dir)


def test_finalize_book_slug_fallback_for_blank_title(tmp_path):
    state = make_state(tmp_path)
    make_book_tree(state)

    final_dir = finalize_book(state, 1, "!!!", final_root=tmp_path / "final")

    assert final_dir == tmp_path / "final" / "book"
    receipt = json.loads(state.step_path("audio", 1, 0, "finalized").read_text(encoding="utf-8"))
    assert receipt["book_title"] == "!!!"
