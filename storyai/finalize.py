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
import os
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path

from dataclasses import dataclass, field
from typing import Callable, List, Optional
from xml.sax.saxutils import escape

from .assemble import AssemblyError, tag_mp3
from .manuscript import export_manuscript
from .progress import log_event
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


@dataclass
class BookMeta:
    """What a finished audiobook is called and tagged with (Audiobookshelf)."""

    title: str
    author: str
    series: str = ""
    sequence: Optional[int] = None
    narrator: str = ""
    chapter_titles: List[str] = field(default_factory=list)
    description: str = ""
    genre: str = ""
    year: Optional[int] = None
    language: str = "English"
    cover: Optional[Path] = None


#: Characters Windows (and most players) do not allow in file names.
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def safe_name(text: str, fallback: str = "Untitled", limit: int = 80) -> str:
    """A readable file or folder name: unsafe characters removed, no
    trailing dots or spaces, at most *limit* characters."""
    name = " ".join(_UNSAFE.sub(" ", str(text or "")).split())[:limit].rstrip(" .")
    return name or fallback


def library_dir(final_root: Path | str, meta: BookMeta) -> Path:
    """``<root>/<Author>/<Series>/Book N - <Title>`` (Audiobookshelf layout)."""
    book = safe_name(meta.title, "Book")
    if meta.sequence is not None:
        book = f"Book {meta.sequence} - {book}"
    parts = [safe_name(meta.author, "Unknown Author")]
    if meta.series:
        parts.append(safe_name(meta.series, "Series"))
    return Path(final_root).joinpath(*parts, book)


def chapter_file_name(number: int, total: int, title: str) -> str:
    """``01 - Chapter title.mp3`` (zero-padded so files sort in order)."""
    width = max(2, len(str(total)))
    label = safe_name(title, f"Chapter {number}") if title else f"Chapter {number}"
    return f"{number:0{width}d} - {label}.mp3"


def chapter_tags(meta: BookMeta, number: int, total: int) -> dict:
    """ID3 tags for chapter *number*: the book (album), author, narrator,
    series and position, track number and the chapter's own title."""
    title = meta.chapter_titles[number - 1] if number <= len(meta.chapter_titles) else ""
    tags = {
        "title": f"Chapter {number}: {title}" if title else f"Chapter {number}",
        "album": meta.title,
        "artist": meta.author,
        "album_artist": meta.author,
        "composer": meta.narrator,
        "track": f"{number}/{total}",
        "genre": meta.genre,
        "date": str(meta.year) if meta.year else "",
        "language": meta.language,
        "description": meta.description,
    }
    if meta.series:
        tags["series"] = meta.series
        if meta.sequence is not None:
            tags["series-part"] = str(meta.sequence)
    return tags


def opf_document(meta: BookMeta) -> str:
    """A small OPF (Calibre style) with title, author, narrator, series and
    position, description, genre, language and year."""
    lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<package xmlns="http://www.idpf.org/2007/opf" version="2.0" unique-identifier="id">',
        '  <metadata xmlns:dc="http://purl.org/dc/elements/1.1/" xmlns:opf="http://www.idpf.org/2007/opf">',
        f"    <dc:title>{escape(meta.title)}</dc:title>",
        f'    <dc:creator opf:role="aut">{escape(meta.author)}</dc:creator>',
    ]
    if meta.narrator:
        lines.append(f'    <dc:contributor opf:role="nrt">{escape(meta.narrator)}</dc:contributor>')
    if meta.description:
        lines.append(f"    <dc:description>{escape(meta.description)}</dc:description>")
    for genre in [g.strip() for g in meta.genre.split(",") if g.strip()]:
        lines.append(f"    <dc:subject>{escape(genre)}</dc:subject>")
    if meta.language:
        lines.append(f"    <dc:language>{escape(meta.language)}</dc:language>")
    if meta.year:
        lines.append(f"    <dc:date>{meta.year}</dc:date>")
    if meta.series:
        lines.append(f'    <meta name="calibre:series" content="{escape(meta.series, {chr(34): "&quot;"})}"/>')
        if meta.sequence is not None:
            lines.append(f'    <meta name="calibre:series_index" content="{meta.sequence}"/>')
    lines += ["  </metadata>", "</package>", ""]
    return "\n".join(lines)


def _write_library_book(
    state: RunState,
    book: int,
    audio_dir: Path,
    num_chapters: int,
    final_root: Path | str,
    meta: BookMeta,
    tagger: Optional[Callable[..., Path]],
) -> Path:
    """Write the book as ``<Author>/<Series>/Book N - <Title>/``.

    Each chapter becomes ``NN - <chapter title>.mp3`` tagged with
    :func:`chapter_tags` and the cover embedded; the folder also gets
    ``cover.jpg``, ``desc.txt``, ``reader.txt`` and ``metadata.opf``. If
    tagging a file fails (no ffmpeg, say), it is copied untagged and the
    problem is logged, so the book is never lost.

    The book is built in ``output/book_XX/library/`` and moved into the
    library in one step, so the library never shows a half-written book.
    The chosen folder is recorded first (``series/finalizing_book_XX.json``):
    if the run stops after the move, the rerun replaces that same folder
    instead of adding a second copy of the book.
    """
    staging = state.root / f"book_{book:02d}" / "library"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    cover = Path(meta.cover) if meta.cover and Path(meta.cover).is_file() else None
    tag = tagger or (lambda src, dst, tags, art: tag_mp3(src, dst, tags, art))
    for number in range(1, num_chapters + 1):
        source = audio_dir / f"chapter_{number:02d}.mp3"
        title = meta.chapter_titles[number - 1] if number <= len(meta.chapter_titles) else ""
        target = staging / chapter_file_name(number, num_chapters, title)
        try:
            tag(source, target, chapter_tags(meta, number, num_chapters), cover)
        except (AssemblyError, OSError) as exc:
            log_event(state.root, "finalize", f"could not tag {source.name}, copied it untagged: {exc}"[:300], book)
            shutil.copyfile(source, target)
    if cover is not None:
        shutil.copyfile(cover, staging / "cover.jpg")
    if meta.description:
        (staging / "desc.txt").write_text(meta.description + "\n", encoding="utf-8")
    if meta.narrator:
        (staging / "reader.txt").write_text(meta.narrator + "\n", encoding="utf-8")
    (staging / "metadata.opf").write_text(opf_document(meta), encoding="utf-8")
    # The book's text (Markdown + EPUB) and the run report, before the work
    # tree that holds them is archived.
    export_manuscript(state, book, num_chapters, meta, staging, safe_name(meta.title, "Book"))
    report = state.root / f"book_{book:02d}" / "report.md"
    if report.is_file():
        shutil.copyfile(report, staging / "report.md")

    pending = _pending_path(state, book)
    final_dir = None
    if pending.is_file():
        try:
            final_dir = Path(json.loads(pending.read_text(encoding="utf-8"))["final"])
        except (OSError, ValueError, KeyError, TypeError):
            final_dir = None
        if final_dir is not None and final_dir.exists():
            shutil.rmtree(final_dir)  # our own folder from the interrupted run
    if final_dir is None:
        final_dir = base = library_dir(final_root, meta)
        suffix = 2
        while final_dir.exists():
            final_dir = base.parent / f"{base.name} ({suffix})"
            suffix += 1
        write_json(pending, {"final": str(final_dir)})
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(staging), str(final_dir))
    return final_dir


#: Work-tree parts not archived: audio caches (the MP3s are in the library)
#: and the library staging folder.
_ARCHIVE_SKIP_DIRS = {"audio", "library"}
_ARCHIVE_SKIP_SUFFIXES = {".wav", ".mp3", ".tmp"}


def archive_path(state: RunState, book: int) -> Path:
    return state.root / "archive" / f"book_{book:02d}.zip"


def archive_work_tree(state: RunState, book: int) -> bool:
    """Zip ``output/book_XX`` (text, plans, reviews, scripts; no audio) to
    ``output/archive/book_XX.zip`` so the book can be re-read, re-voiced or
    inspected after the work tree is deleted.

    Written to a temporary file and renamed, so an existing archive is always
    complete; one that already exists is kept (a rerun after an interrupted
    cleanup must not replace it with a partial tree). Returns ``False`` if
    the archive could not be written.
    """
    target = archive_path(state, book)
    if target.is_file():
        return True
    work = state.root / f"book_{book:02d}"
    tmp = target.with_name(target.name + ".tmp")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as archive:
            for folder, dirs, files in os.walk(work):
                rel_folder = Path(folder).relative_to(work)
                if rel_folder == Path("."):
                    dirs[:] = [d for d in dirs if d not in _ARCHIVE_SKIP_DIRS]
                for name in files:
                    if Path(name).suffix.lower() in _ARCHIVE_SKIP_SUFFIXES:
                        continue
                    archive.write(Path(folder) / name, str(rel_folder / name))
        tmp.replace(target)
    except OSError as exc:
        log_event(state.root, "finalize", f"archive failed: {exc}"[:300], book)
        try:
            tmp.unlink()
        except OSError:
            pass
        return False
    return True


def _pending_path(state: RunState, book: int) -> Path:
    return state.root / "series" / f"finalizing_book_{book:02d}.json"


def finalize_book(
    state: RunState,
    book: int,
    book_title: str,
    final_root: Path | str = "final",
    num_chapters: int | None = None,
    meta: Optional[BookMeta] = None,
    tagger: Optional[Callable[..., Path]] = None,
) -> Path:
    """Finalize *book*: move its chapter MP3s out of the work tree and reset it.

    With *meta* the book goes into an Audiobookshelf library layout (see
    :func:`_write_library_book`); without it, into ``final/<slug>/`` as
    plain ``chapter_NN.mp3`` files.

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
    moved = _moved_final_dir(state, book) if meta is not None else None
    if moved is not None and not all(
        (audio_dir / f"chapter_{i:02d}.mp3").is_file() for i in range(1, num_chapters + 1)
    ):
        # The book reached the library and its work tree was (partly)
        # deleted before the run stopped: only the bookkeeping is left.
        return _commit_finalized(state, book, book_title, moved, num_chapters)
    missing = [
        f"chapter_{i:02d}.mp3"
        for i in range(1, num_chapters + 1)
        if not (audio_dir / f"chapter_{i:02d}.mp3").is_file()
    ]
    if missing:
        raise AssemblyError(
            f"missing chapter MP3(s) for book {book:02d}: {', '.join(missing)}"
        )

    if meta is None:
        slug = sanitize_title(book_title)
        final_dir = Path(final_root) / slug
        suffix = 2
        while final_dir.exists():
            final_dir = final_dir.parent / f"{slug}-{suffix}"
            suffix += 1
        final_dir.mkdir(parents=True)
        for i in range(1, num_chapters + 1):
            shutil.move(str(audio_dir / f"chapter_{i:02d}.mp3"), str(final_dir / f"chapter_{i:02d}.mp3"))
    else:
        final_dir = _write_library_book(state, book, audio_dir, num_chapters, final_root, meta, tagger)

    # The next book is planned from this book's summary and final ledger:
    # keep copies under series/ before the work tree goes.
    for step in ("book_summary", "ledger"):
        source = state.step_path("write", book, 0, step)
        if source.is_file():
            kept = state.step_path("series", book, 0, step)
            kept.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, kept)

    return _commit_finalized(state, book, book_title, final_dir, num_chapters)


def _moved_final_dir(state: RunState, book: int) -> Optional[Path]:
    """The library folder an interrupted finalize already moved the book to."""
    pending = _pending_path(state, book)
    if not pending.is_file():
        return None
    try:
        final_dir = Path(json.loads(pending.read_text(encoding="utf-8"))["final"])
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return final_dir if final_dir.is_dir() else None


def _commit_finalized(
    state: RunState, book: int, book_title: str, final_dir: Path, num_chapters: int
) -> Path:
    """Remove what is left of the work tree, reset the book's state and write
    the receipt (the commit point)."""
    work = state.root / f"book_{book:02d}"
    if work.exists():
        if archive_work_tree(state, book):
            shutil.rmtree(work)
        else:
            log_event(state.root, "finalize",
                      f"could not archive {work}; it was left in place", book)
    state.clear_book(book)
    receipt_path = state.step_path("audio", book, 0, "finalized")
    receipt = {
        "final": str(final_dir),
        "chapters": num_chapters,
        "book_title": book_title,
        "finalized_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    write_json(receipt_path, receipt)
    state.mark_done("audio", book, 0, "finalized")
    _pending_path(state, book).unlink(missing_ok=True)
    return final_dir
