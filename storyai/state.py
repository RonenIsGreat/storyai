"""Run state and resume support for StoryAI.

The pipeline is built around a persistent output tree::

    output/
        series/
            bible.json
            arc.json
            voices.json
        book_XX/
            outline.json
            book_summary.md
            ledger.json
            ledger_chNN.json
            chapters/
                chapter_NN.md
                chapter_NN.summary.md
            scripts/
                chapter_NN.script.json
            audio/
                chapter_NN_raw.wav
                chapter_NN.mp3

Every step writes its artifact atomically (:func:`atomic_write`: write to
a ``.tmp`` file in the same directory, fsync, ``os.replace``) and records
completion in ``output/state.json`` (a JSON object mapping step keys such
as ``"write:1:3:chapter"`` to an ISO timestamp).

A step counts as done only when **both** conditions hold:

1. its artifact file exists, and
2. its step key is recorded in ``state.json``.

Both are required on purpose: an artifact alone could be a half-finished
leftover from a run that crashed before ``state.json`` was updated (or
from before ``state.json`` existed at all). Deleting a later artifact
therefore correctly re-opens that step on resume, while earlier completed
steps stay done.

Book and chapter numbers are zero-padded to two digits in all paths
(``book_01``, ``chapter_03``).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

#: Step templates keyed by (phase, step). ``{book}`` / ``{chapter}`` are
#: zero-padded to two digits. Series-level steps use book=chapter=0.
_STEP_TEMPLATES: Dict[Tuple[str, str], str] = {
    ("plan", "bible"): "series/bible.json",
    ("plan", "arc"): "series/arc.json",
    ("plan", "voice_sample"): "series/voice_sample.md",
    ("plan", "series"): "series/series.json",
    ("audio", "voices"): "series/voices.json",
    ("plan", "book_plan"): "book_{book:02d}/book_plan.json",
    ("plan", "outline_draft"): "book_{book:02d}/outline_draft.json",
    ("plan", "outline"): "book_{book:02d}/outline.json",
    ("plan", "title"): "book_{book:02d}/title.json",
    ("write", "plan"): "book_{book:02d}/chapters/chapter_{chapter:02d}.plan.json",
    ("write", "chapter"): "book_{book:02d}/chapters/chapter_{chapter:02d}.md",
    ("write", "summary"): "book_{book:02d}/chapters/chapter_{chapter:02d}.summary.md",
    ("dialogue", "script"): "book_{book:02d}/scripts/chapter_{chapter:02d}.script.json",
    ("audio", "synth"): "book_{book:02d}/audio/chapter_{chapter:02d}_raw.wav",
    ("audio", "mp3"): "book_{book:02d}/audio/chapter_{chapter:02d}.mp3",
    ("write", "book_summary"): "book_{book:02d}/book_summary.md",
    ("write", "ledger"): "book_{book:02d}/ledger.json",
    ("write", "ledger_ch"): "book_{book:02d}/ledger_ch{chapter:02d}.json",
    ("audio", "finalized"): "series/finalized_book_{book:02d}.json",
    ("audio", "cover"): "book_{book:02d}/cover.jpg",
    # Copies kept by finalize, so the next book still sees them after the
    # book's work tree is deleted.
    ("series", "book_summary"): "series/book_{book:02d}_summary.md",
    ("series", "ledger"): "series/book_{book:02d}_ledger.json",
    # Series-wide memory (survives finalize): scene index and promise schedule.
    ("series", "scene_index"): "series/scene_index.json",
    ("series", "threads"): "series/threads.json",
    # Review cycle records: per chapter (audit, quality bar) and per book.
    ("write", "post"): "book_{book:02d}/chapters/chapter_{chapter:02d}.post.json",
    ("write", "book_review"): "book_{book:02d}/book_review.json",
}


def atomic_write(path: Path | str, data: bytes | str) -> None:
    """Atomically write *data* to *path* (utf-8 text or raw bytes).

    Writes to ``<path>.tmp`` in the same directory, flushes and fsyncs,
    then ``os.replace`` over *path* so readers never see a partial file.
    On success no ``.tmp`` file remains; on failure the temp file is
    removed and the original exception re-raised. Parent directories are
    created on demand.
    """
    path = Path(path)
    if isinstance(data, str):
        data = data.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            fh.write(data)
            fh.flush()
            try:
                os.fsync(fh.fileno())
            except OSError:
                # Not fatal on filesystems without real fsync support.
                pass
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def write_json(path: Path | str, obj: Any) -> None:
    """Atomically write *obj* as pretty JSON (indent=2, utf-8) to *path*."""
    atomic_write(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


class RunState:
    """Tracks completed steps over the ``output/`` tree.

    Accepts either a Config-like object (anything with ``num_books`` and
    ``chapters_per_book`` attributes) or explicit counts; counts are
    optional and only used for range validation.
    """

    def __init__(
        self,
        root: Path | str = Path("output"),
        config: Any = None,
        num_books: Optional[int] = None,
        chapters_per_book: Optional[int] = None,
    ) -> None:
        self.root = Path(root)
        if config is not None:
            num_books = num_books if num_books is not None else getattr(config, "num_books", None)
            chapters_per_book = (
                chapters_per_book
                if chapters_per_book is not None
                else getattr(config, "chapters_per_book", None)
            )
        self.num_books = num_books
        self.chapters_per_book = chapters_per_book

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------

    @property
    def state_file(self) -> Path:
        """Location of the sidecar completion record (``output/state.json``)."""
        return self.root / "state.json"

    def step_path(self, phase: str, book: int, chapter: int, step: str) -> Path:
        """Return the canonical artifact path for a step (single source of truth)."""
        template = _STEP_TEMPLATES.get((phase, step))
        if template is None:
            raise KeyError(
                f"unknown step ({phase!r}, {step!r}); known steps: "
                f"{sorted(key for key in _STEP_TEMPLATES)}"
            )
        for name, value in (("book", book), ("chapter", chapter)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 0:
                raise TypeError(f"{name} must be a non-negative int, got {value!r}")
        if "{book" in template and book < 1:
            raise ValueError(f"step ({phase!r}, {step!r}) requires book >= 1")
        if "{chapter" in template and chapter < 1:
            raise ValueError(f"step ({phase!r}, {step!r}) requires chapter >= 1")
        if self.num_books is not None and book > self.num_books:
            raise ValueError(f"book {book} out of range 1..{self.num_books}")
        if self.chapters_per_book is not None and chapter > self.chapters_per_book:
            raise ValueError(f"chapter {chapter} out of range 1..{self.chapters_per_book}")
        return self.root / template.format(book=book, chapter=chapter)

    # ------------------------------------------------------------------
    # Completion tracking
    # ------------------------------------------------------------------

    @staticmethod
    def step_key(phase: str, book: int, chapter: int, step: str) -> str:
        """Canonical state.json key for a step, e.g. ``"write:1:3:chapter"``."""
        return f"{phase}:{book}:{chapter}:{step}"

    @staticmethod
    def parse_step_key(key: str) -> Tuple[str, int, int, str]:
        """Inverse of :meth:`step_key`."""
        phase, book, chapter, step = key.split(":")
        return phase, int(book), int(chapter), step

    def _load_state(self) -> Dict[str, str]:
        if not self.state_file.exists():
            return {}
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"corrupt state file {self.state_file}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"state file {self.state_file} must contain a JSON object")
        return data

    def is_done(self, phase: str, book: int, chapter: int, step: str) -> bool:
        """True iff the artifact exists AND the step is recorded in state.json.

        Both conditions are required (see module docstring): an artifact
        without a state.json entry may be a half-finished leftover.
        """
        path = self.step_path(phase, book, chapter, step)
        if not path.is_file():
            return False
        return self.step_key(phase, book, chapter, step) in self._load_state()

    def mark_done(self, phase: str, book: int, chapter: int, step: str) -> None:
        """Record a step as completed in state.json (atomic rewrite)."""
        state = self._load_state()
        key = self.step_key(phase, book, chapter, step)
        state[key] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        write_json(self.state_file, state)

    def clear_book(self, book: int) -> None:
        """Remove every step key of *book* from state.json (atomic rewrite).

        Series-level keys carry book=0, so they are never touched — only
        keys whose parsed book number equals *book* are deleted.
        """
        state = self._load_state()
        keys = [key for key in state if self.parse_step_key(key)[1] == book]
        if not keys:
            return
        for key in keys:
            del state[key]
        write_json(self.state_file, state)

    def completed_steps(self) -> List[str]:
        """All step keys recorded in state.json, sorted."""
        return sorted(self._load_state().keys())

    def next_incomplete(self, steps: List[Tuple[str, int, int, str]]) -> Optional[Tuple[str, int, int, str]]:
        """First step in *steps* (in the given order) that is not done, else None."""
        for step in steps:
            phase, book, chapter, name = step
            if not self.is_done(phase, book, chapter, name):
                return step
        return None

    # ------------------------------------------------------------------
    # Enumeration
    # ------------------------------------------------------------------

    def book_chapter_count(self, book: int) -> Optional[int]:
        """Chapters in *book*: from its outline when written, else the configured count.

        With adaptive planning the outline decides how many chapters a book
        has, so the outline (when it exists) is the source of truth.
        """
        try:
            path = self.step_path("plan", book, 0, "outline")
        except ValueError:
            return self.chapters_per_book
        if path.is_file():
            try:
                outline = json.loads(path.read_text(encoding="utf-8"))
                chapters = outline.get("chapters") if isinstance(outline, dict) else None
                if isinstance(chapters, list) and chapters:
                    return len(chapters)
            except (OSError, json.JSONDecodeError):
                pass
        return self.chapters_per_book

    def all_steps(
        self, chapter_counts: Optional[Dict[int, int]] = None
    ) -> List[Tuple[str, int, int, str]]:
        """All steps of a full run in pipeline order.

        *chapter_counts* maps book numbers to their chapter count (adaptive
        planning); books not in it use ``chapters_per_book``.

        Series planning first, then per book: outline, title, per-chapter
        (chapter, summary, script, ledger_ch, synth, mp3), then book
        summary, ledger and the per-book finalize step (chapter MP3s
        moved to ``final/<title-slug>/``, work tree deleted). The per-chapter
        ``ledger_ch`` step is the fold sub-step that writes
        ``ledger_chNN.json``; the book-level ``ledger`` step is written
        only after the last chapter's fold. Requires counts to be known.
        """
        if self.num_books is None or self.chapters_per_book is None:
            raise ValueError("all_steps() needs num_books and chapters_per_book")
        steps: List[Tuple[str, int, int, str]] = [
            ("plan", 0, 0, "bible"),
            ("plan", 0, 0, "arc"),
            ("audio", 0, 0, "voices"),
        ]
        counts = chapter_counts or {}
        for book in range(1, self.num_books + 1):
            steps.append(("plan", book, 0, "outline"))
            steps.append(("plan", book, 0, "title"))
            for chapter in range(1, counts.get(book, self.chapters_per_book) + 1):
                steps.extend(
                    [
                        ("write", book, chapter, "chapter"),
                        ("write", book, chapter, "summary"),
                        ("dialogue", book, chapter, "script"),
                        ("write", book, chapter, "ledger_ch"),
                        ("audio", book, chapter, "synth"),
                        ("audio", book, chapter, "mp3"),
                    ]
                )
            steps.extend(
                [
                    ("write", book, 0, "book_summary"),
                    ("write", book, 0, "ledger"),
                    ("audio", book, 0, "finalized"),
                ]
            )
        return steps
