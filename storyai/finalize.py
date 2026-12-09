"""Per-book finalization: move the finished audiobook out of the work tree.

Once a book's chapter MP3s all exist, :func:`finalize_book` moves them
into ``final/<slug>/`` (one directory per book, named from the book
title), deletes the book's work tree (``output/book_XX``), resets the
book's step keys in ``state.json``, and writes a series-level receipt
(``series/finalized_book_XX.json``) recording the final location. The
receipt lives at series level — a sibling of ``bible.json`` — so it
survives the book-dir cleanup, exactly like the other book=0 series
steps.

The receipt is the commit point: it is written only AFTER the move and
the cleanup, so a crash mid-way leaves the book un-finalized and
re-runnable. A rerun of an already-finalized book takes the fast path
and returns the receipt's stored final path without touching anything.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from .assemble import AssemblyError
from .state import RunState, write_json

#: Fallback slug when the title sanitizes to nothing.
_FALLBACK_SLUG = "book"
#: Maximum slug length; longer titles are truncated.
_MAX_SLUG_LEN = 60


def sanitize_title(title: str) -> str:
    """Turn a book title into a safe directory slug.

    Lowercases, replaces runs of non-alphanumerics with ``-``, strips
    leading/trailing ``-``, caps at 60 chars and falls back to ``"book"``
    if the result is empty.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:_MAX_SLUG_LEN].strip("-")
    return slug or _FALLBACK_SLUG


def finalize_book(
    state: RunState,
    book: int,
    book_title: str,
    final_root: Path | str = "final",
    num_chapters: int | None = None,
) -> Path:
    """Finalize *book*: move its chapter MP3s to ``final/<slug>/`` and reset it.

    Steps, in order:

    1. If the book is already finalized (receipt artifact + state key),
       return the receipt's stored final path — idempotent resume.
    2. Verify every ``chapter_01..NN.mp3`` exists under the book's
       ``audio/`` dir (NN = *num_chapters*, else the book's outline
       chapter count, else ``state.chapters_per_book``); a missing
       file raises :class:`AssemblyError` listing ALL missing files,
       before anything is moved.
    3. Create ``final/<slug>/`` (``final_root`` defaults to ``"final"``);
       on a name collision append ``-2``, ``-3``, ... until free.
    4. Move each chapter MP3 into the final dir.
    5. Copy the book summary and final ledger to ``series/`` (the next
       book is planned from them), then delete the book's work tree
       (``output/book_XX``).
    6. Clear the book's step keys from state.json (series-level keys,
       book=0, are untouched).
    7. Write the series-level receipt and mark the step done — the
       commit point. Returns the final dir.
    """
    receipt_path = state.step_path("audio", book, 0, "finalized")
    if state.is_done("audio", book, 0, "finalized"):
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        return Path(receipt["final"])

    if num_chapters is None:
        num_chapters = state.book_chapter_count(book)
    if num_chapters is None:
        raise ValueError("finalize_book needs chapters_per_book to be known")
    audio_dir = state.step_path("audio", book, 1, "mp3").parent
    missing = [
        f"chapter_{i:02d}.mp3"
        for i in range(1, num_chapters + 1)
        if not (audio_dir / f"chapter_{i:02d}.mp3").is_file()
    ]
    if missing:
        raise AssemblyError(
            f"missing chapter MP3(s) for book {book:02d}: {', '.join(missing)}"
        )

    slug = sanitize_title(book_title)
    final_dir = Path(final_root) / slug
    suffix = 2
    while final_dir.exists():
        final_dir = final_dir.parent / f"{slug}-{suffix}"
        suffix += 1
    final_dir.mkdir(parents=True)

    for i in range(1, num_chapters + 1):
        shutil.move(str(audio_dir / f"chapter_{i:02d}.mp3"), str(final_dir / f"chapter_{i:02d}.mp3"))

    # The next book is planned from this book's summary and final ledger:
    # keep copies under series/ before the work tree goes.
    for step in ("book_summary", "ledger"):
        source = state.step_path("write", book, 0, step)
        if source.is_file():
            kept = state.step_path("series", book, 0, step)
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, kept)

    shutil.rmtree(state.root / f"book_{book:02d}")

    state.clear_book(book)

    receipt = {
        "final": str(final_dir),
        "chapters": num_chapters,
        "book_title": book_title,
        "finalized_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(receipt_path, receipt)
    state.mark_done("audio", book, 0, "finalized")
    return final_dir
