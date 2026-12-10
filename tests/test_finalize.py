"""Unit tests for storyai.finalize.finalize_book (generic behaviour).

All filesystem activity happens under ``tmp_path``: the output tree is
``tmp_path/output`` and the library is ``tmp_path/final``. No real ffmpeg is
involved: the chapter MP3s are dummy files and tagging is a plain copy. The
library layout, tags and metadata are covered in ``test_audiobookshelf.py``.
"""

import json
import shutil

import pytest

from storyai.assemble import AssemblyError
from storyai.finalize import BookMeta, archive_path, finalize_book
from storyai.state import RunState

BOOK_TITLE = "The Long Road Home"
AUTHOR = "Ronen Rossin"
MP3S = ["01 - Chapter 1.mp3", "02 - Chapter 2.mp3", "03 - Chapter 3.mp3"]


def copy_tag(src, dst, tags, cover=None):
    shutil.copyfile(src, dst)
    return dst


def finalize(state, tmp_path, title=BOOK_TITLE):
    return finalize_book(
        state, 1, title, final_root=tmp_path / "final",
        meta=BookMeta(title=title, author=AUTHOR), tagger=copy_tag,
    )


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


def library_files(final_dir):
    return sorted(p.name for p in final_dir.iterdir() if p.suffix == ".mp3")


def test_finalize_book_moves_mp3s_and_cleans_up(tmp_path):
    state = make_state(tmp_path)
    make_book_tree(state)
    mark_audio_steps_done(state)

    final_dir = finalize(state, tmp_path)

    assert final_dir == tmp_path / "final" / AUTHOR / BOOK_TITLE
    assert library_files(final_dir) == MP3S
    assert (final_dir / "metadata.opf").is_file()
    # The work tree is archived, then gone.
    assert archive_path(state, 1).is_file()
    assert not (state.root / "book_01").exists()

    # state.json: no book-1 keys left EXCEPT the series-level receipt key.
    recorded = json.loads(state.state_file.read_text(encoding="utf-8"))
    assert set(recorded) == {"audio:1:0:finalized"}

    # The receipt lives at series level and lists the 3 chapters.
    receipt_path = state.step_path("audio", 1, 0, "finalized")
    assert receipt_path == state.root / "series" / "finalized_book_01.json"
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["final"] == str(final_dir)
    assert receipt["chapters"] == 3
    assert receipt["book_title"] == BOOK_TITLE
    assert isinstance(receipt["finalized_at"], str)
    assert state.is_done("audio", 1, 0, "finalized")


def test_finalize_book_idempotent_second_call_returns_same_path(tmp_path):
    state = make_state(tmp_path)
    make_book_tree(state)
    mark_audio_steps_done(state)

    first = finalize(state, tmp_path)
    mp3_bytes = {p.name: p.read_bytes() for p in first.iterdir()}

    # Simulate a rerun on a fresh RunState object (resume from disk).
    second = finalize(make_state(tmp_path), tmp_path)

    # Fast path: same path, nothing re-moved or duplicated.
    assert second == first
    assert {p.name: p.read_bytes() for p in second.iterdir()} == mp3_bytes
    recorded = json.loads(state.state_file.read_text(encoding="utf-8"))
    assert set(recorded) == {"audio:1:0:finalized"}


def test_finalize_book_missing_chapter_raises_before_any_move(tmp_path):
    state = make_state(tmp_path)
    make_book_tree(state)
    (state.step_path("audio", 1, 2, "mp3")).unlink()

    with pytest.raises(AssemblyError) as excinfo:
        finalize(state, tmp_path)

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
        finalize(state, tmp_path)

    for name in ("chapter_01.mp3", "chapter_02.mp3", "chapter_03.mp3"):
        assert name in str(excinfo.value)


def test_finalize_book_collision_appends_suffix(tmp_path):
    state = make_state(tmp_path)
    make_book_tree(state)
    mark_audio_steps_done(state)
    # A folder of the same name already exists in the library.
    existing = tmp_path / "final" / AUTHOR / BOOK_TITLE
    existing.mkdir(parents=True)
    (existing / "old.mp3").write_bytes(b"old")

    final_dir = finalize(state, tmp_path)

    assert final_dir == tmp_path / "final" / AUTHOR / f"{BOOK_TITLE} (2)"
    assert library_files(final_dir) == MP3S
    # The pre-existing folder is untouched; the receipt points at the new one.
    assert (existing / "old.mp3").read_bytes() == b"old"
    receipt = json.loads(state.step_path("audio", 1, 0, "finalized").read_text(encoding="utf-8"))
    assert receipt["final"] == str(final_dir)


def test_finalize_book_name_fallback_for_blank_title(tmp_path):
    state = make_state(tmp_path)
    make_book_tree(state)

    final_dir = finalize(state, tmp_path, title="???")

    assert final_dir == tmp_path / "final" / AUTHOR / "Book"
    receipt = json.loads(state.step_path("audio", 1, 0, "finalized").read_text(encoding="utf-8"))
    assert receipt["book_title"] == "???"
