"""Progress reporting for StoryAI runs.

:class:`ProgressReporter` shows a three-level progress display (overall
book, chapter, current step) plus a words-written counter, tokens/s and
an ETA, and appends one plain line per step transition to
``<output>/progress.log`` so overnight runs can be inspected without a
terminal.

Display levels::

    Book 2 of 3
    Chapter 11 of 24
    Step: write_scene
    Words: 4521 / 72000
    Rate: 12.3 tok/s
    ETA: 1h 05m

ETA math (kept deliberately simple): assume 1 LLM token is about
0.75 English words (:data:`WORDS_PER_TOKEN`). Then words/second =
rate × 0.75 and ETA = remaining words ÷ words/second. If the rate is
unknown (or non-positive) or no total word count was given, the ETA is
shown as ``--``.

The reporter takes an optional *console*: any object with a ``print``
method works (tests pass a recording dummy). A real ``rich`` console
gets a live-updating panel; anything else degrades to plain ``print``
calls. If ``rich`` is not installed at all, the reporter still works and
prints plain text.

Log lines (one per transition: ``set_book`` / ``set_chapter`` /
``set_step`` / ``finish``), appended and flushed immediately::

    2026-12-02T10:00:00 book=2 chapter=11 step=write_scene words=4521 rate=12.3tok/s

Unknown values are written as ``--``.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Dict, Optional

try:  # rich is optional at runtime; the reporter degrades to plain prints.
    from rich import get_console as _rich_get_console
    from rich.live import Live as _RichLive
    from rich.panel import Panel as _RichPanel
    from rich.text import Text as _RichText

    _RICH = True
except ImportError:  # pragma: no cover - exercised only without rich
    _RICH = False

#: Assumed words per LLM token (rough English tokenization). Used only
#: to turn a tokens/s rate into a words/s rate for the ETA estimate.
WORDS_PER_TOKEN = 0.75


def log_event(
    root: Path | str,
    event: str,
    message: str,
    book: Optional[int] = None,
    chapter: Optional[int] = None,
    scene: Optional[int] = None,
) -> None:
    """Append one event line (a fallback or a retry) to ``<root>/progress.log``.

    Format::

        2026-12-10T10:00:00+13:00 event=speaker book=1 chapter=2 scene=3 no marker, ...

    Used for speaker fallbacks, emotion clips that fell back to neutral and
    regenerated audio, so a run can be checked without reading every file.
    Never raises: logging must not stop a run.
    """
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    where = " ".join(
        f"{name}={value}"
        for name, value in (("book", book), ("chapter", chapter), ("scene", scene))
        if value is not None
    )
    text = " ".join(str(message).split())
    line = f"{timestamp} event={event}" + (f" {where}" if where else "") + f" {text}"
    try:
        path = Path(root)
        path.mkdir(parents=True, exist_ok=True)
        with open(path / "progress.log", "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError:
        pass


def format_duration(seconds: float) -> str:
    """``2d 04h``, ``1h 05m``, ``45m 12s`` or ``12s``."""
    seconds = max(0, int(seconds))
    days, rem = divmod(seconds, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d {hours:02d}h"
    if hours:
        return f"{hours}h {minutes:02d}m"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


class _NoopConsole:
    """Fallback console when rich is unavailable and none was provided."""

    def print(self, *args: Any, **kwargs: Any) -> None:
        pass


class ProgressReporter:
    """Three-level progress display + ``progress.log`` step transitions.

    *root* is the output directory (the log is written to
    ``<root>/progress.log``); *console* is a rich Console or any
    duck-typed object with ``.print`` (e.g. a test double).
    """

    def __init__(
        self,
        root: Path | str = Path("output"),
        console: Any = None,
        total_words: Optional[int] = None,
        on_update: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.root = Path(root)
        self.log_path = self.root / "progress.log"
        if console is None:
            console = _rich_get_console() if _RICH else _NoopConsole()
        self._console = console
        self._on_update = on_update
        # Rich Live only redraws in place on a real terminal. Captured output
        # should use one separated text batch per meaningful update instead.
        self._live_ok = (
            _RICH
            and bool(getattr(console, "is_terminal", False))
            and callable(getattr(console, "live", None))
        )
        self._live: Optional[Any] = None

        # Display state.
        self.total_books: Optional[int] = None
        self.total_chapters: Optional[int] = None
        self.total_words: Optional[int] = total_words
        self.book: Optional[int] = None
        self.chapter: Optional[int] = None
        self.step: Optional[str] = None
        self.detail: Optional[str] = None
        self.words: int = 0
        self.rate: Optional[float] = None  # tokens/second
        self._rate_explicit: bool = False  # True once set_rate() was called
        self._run_started_at: Optional[float] = None
        self._start_time: Optional[float] = None  # wall-clock monotonic start
        self._rate_words: int = 0  # excludes words loaded from cached chapters
        self._work_total_units: Optional[int] = None
        self._work_completed_units = 0
        self._work_current_units = 0
        self._work_current_started: Optional[float] = None
        self._work_rate: Optional[float] = None
        self._work_default_rate = 5.0
        self._work_unit = "chars"
        self._work_startup_seconds = 0.0
        self._work_startup_started: Optional[float] = None
        self._work_startup_done = True
        self._work_measured_units = 0
        self._work_measured_seconds = 0.0
        self.finished: bool = False
        #: Per-chapter prose metrics for the dashboard (newest last).
        self.quality: list[Dict[str, Any]] = []
        #: Whole-run progress model (chapter / book / series ETAs); see
        #: :mod:`storyai.eta`. Its learned speeds live in progress_stats.json.
        from storyai.eta import ProgressModel

        self.model = ProgressModel(self.root / "progress_stats.json")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def start(self, total_books: int, total_chapters: int = 0, total_words: Optional[int] = None) -> None:
        """Begin a run (overall context). Does not log a line."""
        self.total_books = total_books
        self.total_chapters = total_chapters or None
        self._run_started_at = time.monotonic()
        if total_words is not None:
            self.total_words = total_words
        self._refresh(batch=True)

    def set_book(self, book_num: int, total_books: int) -> None:
        """Enter book *book_num* of *total_books* (resets chapter/step)."""
        self.book = book_num
        self.total_books = total_books
        self.chapter = None
        self.step = None
        self.detail = None
        self._log()
        self._refresh(batch=True)

    def set_chapter(self, chapter_num: int, total_chapters: int) -> None:
        """Enter chapter *chapter_num* of *total_chapters* (resets step)."""
        self.chapter = chapter_num
        self.total_chapters = total_chapters
        self.step = None
        self.detail = None
        self._log()
        self._refresh(batch=True)

    def set_step(self, label: str) -> None:
        """Set the current step label (e.g. ``"write_scene"``)."""
        self.step = label
        self.detail = None
        if label == "synthesize":
            self._work_total_units = None
            self._work_completed_units = 0
            self._work_current_units = 0
            self._work_current_started = None
        self._log()
        self._refresh(batch=True)

    def set_detail(self, detail: Optional[str]) -> None:
        """Update the current activity within a step without extra output."""
        self.detail = detail
        self._refresh(batch=bool(detail))

    # -- whole-run progress (see storyai.eta) ---------------------------------

    def progress_setup(self, books: Dict[int, list], **flags: Any) -> None:
        """Declare the books in scope with estimated chapter targets."""
        self.model.setup(books, **flags)
        self._refresh()

    def progress_plan_book(self, book: int, targets: list) -> None:
        self.model.plan_book(book, targets)
        self._refresh()

    def progress_begin(self, kind: str, book: Optional[int] = None, chapter: Optional[int] = None) -> None:
        self.model.begin(kind, book, chapter)
        self._refresh()

    def progress_end(self, kind: str, book: Optional[int] = None, chapter: Optional[int] = None,
                     words: Optional[int] = None, measured: bool = True) -> None:
        self.model.end(kind, book, chapter, words, measured)
        self._refresh()

    def progress_done(self, kind: str, book: Optional[int] = None, chapter: Optional[int] = None,
                      words: Optional[int] = None) -> None:
        self.model.mark_done(kind, book, chapter, words)

    def overall(self) -> Dict[str, Any]:
        """Chapter / book / series progress with remaining seconds and finish times."""
        fraction = None
        if self.step == "synthesize" and self._work_total_units:
            fraction = self._work_completed_units / self._work_total_units
        summary = self.model.summary(work_fraction=fraction)
        now = datetime.now().astimezone()
        for key in ("item", "book", "series"):
            part = summary.get(key)
            if part and part.get("eta_seconds") is not None and not self.finished:
                part["eta"] = format_duration(part["eta_seconds"])
                part["finish_at"] = (now + timedelta(seconds=part["eta_seconds"])).isoformat(
                    timespec="minutes"
                )
        if self.finished:
            for key in ("item", "book", "series"):
                if key in summary:
                    summary[key].update(percent=100.0, eta_seconds=0, eta="done")
        return summary

    def add_chapter_quality(self, book: int, chapter: int, row: Dict[str, Any]) -> None:
        """Record a written chapter's prose metrics (shown on the dashboard)."""
        row = dict(row, book=book, chapter=chapter)
        self.quality = [
            r for r in self.quality if (r.get("book"), r.get("chapter")) != (book, chapter)
        ] + [row]
        self.quality = self.quality[-40:]
        self._refresh()

    def add_words(self, n: int, *, count_for_rate: bool = True) -> None:
        """Add *n* words to the written counter.

        Also auto-derives the rate from wall-clock time (``time.monotonic``):
        cumulative words written so far divided by elapsed seconds, converted
        to tokens/s via :data:`WORDS_PER_TOKEN`. This is a wall-clock
        throughput estimate (it includes LLM latency and is NOT a precise
        tokenizer rate) used for the ETA. An explicit ``set_rate`` value
        always wins and suppresses auto-derivation from that point on.
        ``count_for_rate=False`` counts cached chapter words toward the total
        without treating instant file reads as generated output.
        """
        self.words += n
        if count_for_rate:
            self._rate_words += n
        if count_for_rate and not self._rate_explicit:
            now = time.monotonic()
            if self._start_time is None:
                self._start_time = now
            else:
                elapsed = now - self._start_time
                if elapsed > 0:
                    # Wall-clock throughput (an ETA estimate, not a precise
                    # tokenizer rate): cumulative words / elapsed seconds,
                    # converted to tokens/s via WORDS_PER_TOKEN.
                    self.rate = (self._rate_words / elapsed) / WORDS_PER_TOKEN
        self._refresh()

    def set_rate(self, tokens_per_second: float) -> None:
        """Set the observed generation rate in tokens/second.

        Permanently overrides the auto-derived rate: once called,
        ``add_words`` no longer re-derives the rate from wall-clock time.
        """
        self.rate = tokens_per_second
        self._rate_explicit = True
        self._refresh()

    def start_work(
        self,
        total_units: int,
        *,
        unit: str = "chars",
        default_rate: float = 5.0,
        startup_seconds: float = 0.0,
    ) -> None:
        """Start an estimated-work task such as TTS character synthesis."""
        self._work_total_units = max(0, total_units)
        self._work_completed_units = 0
        self._work_current_units = 0
        self._work_current_started = None
        self._work_unit = unit
        self._work_default_rate = max(default_rate, 0.01)
        self._work_rate = self._work_rate or self._work_default_rate
        self._work_startup_seconds = max(0.0, startup_seconds)
        self._work_startup_started = time.monotonic()
        self._work_startup_done = self._work_startup_seconds == 0
        self._refresh()

    def finish_work_startup(self) -> None:
        """Mark model initialization complete for the active work task."""
        self._work_startup_done = True
        self._refresh()

    def begin_work_unit(self, units: int) -> None:
        """Begin timing one synthesis segment."""
        self._work_current_units = max(0, units)
        self._work_current_started = time.monotonic()
        self._refresh()

    def finish_work_unit(self) -> None:
        """Finish a synthesis segment and refine the observed work rate."""
        if self._work_current_started is not None:
            elapsed = max(time.monotonic() - self._work_current_started, 0.001)
            self._work_measured_units += self._work_current_units
            self._work_measured_seconds += elapsed
            self._work_rate = self._work_measured_units / self._work_measured_seconds
        self._work_completed_units += self._work_current_units
        self._work_current_units = 0
        self._work_current_started = None
        self._refresh()

    def finish(self) -> None:
        """Mark the run finished, log it, and stop the live display."""
        self.finished = True
        self.step = "done"
        self._log()
        if self._on_update is not None:
            try:
                self._on_update(self.snapshot())
            except Exception:
                pass
        self._stop_live()
        self._console.print(self.render())

    def close(self) -> None:
        """Stop the live display without marking a failed run as complete."""
        self._stop_live()

    def snapshot(self) -> Dict[str, Any]:
        """Return a JSON-friendly snapshot for monitoring UIs."""
        now = datetime.now().astimezone()
        if self.step == "synthesize":
            metric_label = "TTS characters"
            metric_scope = "current chapter"
            current = self._work_completed_units
            total = self._work_total_units
            rate = self._work_rate or self._work_default_rate
            rate_text = f"{rate:.1f} {self._work_unit}/s" if total else "--"
        elif self.step == "write_scene":
            metric_label = "Words"
            metric_scope = "series writing"
            current = self.words
            total = self.total_words
            rate_text = f"{self.rate:.1f} tok/s" if self.rate is not None else "--"
        else:
            metric_label = ""
            metric_scope = ""
            current = None
            total = None
            rate_text = "--"
        percent = (
            min(100.0, max(0.0, current * 100.0 / total))
            if current is not None and total
            else None
        )
        if self.finished:
            eta_scope = "complete"
        elif self.step == "synthesize":
            eta_scope = "current chapter audio"
        elif self.step == "write_scene":
            eta_scope = "series writing"
        else:
            eta_scope = f"{self.step or 'current step'} (not estimated)"
        elapsed = None
        started_at = self._run_started_at or self._start_time
        if started_at is not None:
            elapsed = max(0, int(time.monotonic() - started_at))
        return {
            "updated": now.isoformat(timespec="seconds"),
            "book": self.book,
            "books": self.total_books,
            "chapter": self.chapter,
            "chapters": self.total_chapters,
            "step": self.step,
            "step_label": (self.step or "Waiting").replace("_", " ").title(),
            "activity": self.detail,
            "metric_label": metric_label,
            "metric_scope": metric_scope,
            "current": current,
            "total": total,
            "percent": percent,
            "rate": rate_text,
            "eta": self.eta_text(),
            "eta_seconds": self.eta_seconds(),
            "eta_scope": eta_scope,
            "elapsed_seconds": elapsed,
            "finished": self.finished,
            "quality": list(self.quality),
            "overall": self.overall(),
        }

    def _print_separator(self) -> None:
        """Visually separate progress batches in the console."""
        self._console.print("-" * 36)

    # ------------------------------------------------------------------
    # ETA
    # ------------------------------------------------------------------

    def eta_seconds(self) -> Optional[float]:
        """Estimated seconds until the total word count is reached.

        ``None`` when the rate is unknown/non-positive or no total word
        count was given. Math: words/s = rate × WORDS_PER_TOKEN;
        ETA = max(0, total_words - words) / words/s.
        """
        if self.finished:
            return 0.0
        if self.step == "synthesize" and self._work_total_units is not None:
            remaining = max(0, self._work_total_units - self._work_completed_units)
            rate = max(self._work_rate or self._work_default_rate, 0.01)
            current_remaining = 0.0
            future_units = remaining
            if self._work_current_started is not None:
                future_units = max(0, remaining - self._work_current_units)
                expected_current = self._work_current_units / rate
                elapsed_current = time.monotonic() - self._work_current_started
                current_remaining = max(0.0, expected_current - elapsed_current)
            seconds = current_remaining + future_units / rate
            if not self._work_startup_done and self._work_startup_started is not None:
                startup_elapsed = time.monotonic() - self._work_startup_started
                seconds += max(0.0, self._work_startup_seconds - startup_elapsed)
            if remaining > 0 or not self._work_startup_done:
                return max(1.0, seconds)
            return 0.0
        if self.step is not None and self.step != "write_scene":
            return None
        if self.total_words is not None and self.words >= self.total_words:
            return None
        if self.rate is None or self.rate <= 0 or self.total_words is None:
            return None
        words_per_second = self.rate * WORDS_PER_TOKEN
        if words_per_second <= 0:
            return None
        remaining = max(0, self.total_words - self.words)
        return remaining / words_per_second

    def eta_text(self) -> str:
        """Human-readable ETA (``1h 05m``, ``45m 12s``, ``12s`` or ``--``)."""
        seconds = self.eta_seconds()
        if seconds is None:
            return "--"
        return format_duration(seconds)

    # ------------------------------------------------------------------
    # Rendering
    # ------------------------------------------------------------------

    def render_text(self) -> str:
        """Plain-text version of the display (always safe to print)."""
        if self.book is not None and self.total_books:
            book_line = f"Book {self.book} of {self.total_books}"
        else:
            book_line = "Book -- of --"
        if self.chapter is not None and self.total_chapters:
            chapter_line = f"Chapter {self.chapter} of {self.total_chapters}"
        else:
            chapter_line = "Chapter -- of --"
        if self.step == "synthesize":
            if self._work_total_units is None:
                work_line = "TTS chars: preparing (this chapter)"
            elif self._work_total_units == 0:
                work_line = "TTS chars: none pending (this chapter)"
            else:
                work_line = (
                    f"TTS chars: {self._work_completed_units} / "
                    f"{self._work_total_units} pending (this chapter)"
                )
        else:
            words_line = str(self.words)
            if self.total_words is not None:
                words_line += f" / {self.total_words}"
            work_line = f"Words: {words_line} (series writing)"
        if self.step == "synthesize" and self._work_total_units:
            rate = self._work_rate or self._work_default_rate
            rate_line = f"{rate:.1f} {self._work_unit}/s"
        elif self.step == "synthesize":
            rate_line = "--"
        else:
            rate_line = f"{self.rate:.1f} tok/s" if self.rate is not None else "--"
        if self.step == "synthesize":
            eta_scope = "this chapter's audio"
        elif self.step == "write_scene":
            eta_scope = "series writing"
        else:
            eta_scope = f"{self.step or 'current step'} (not estimated)"
        timestamp = datetime.now().astimezone().isoformat(
            sep=" ", timespec="seconds"
        )
        return "\n".join(
            [
                f"Updated: {timestamp}",
                book_line,
                chapter_line,
                f"Step: {self.step or '--'}",
                *([f"Activity: {self.detail}"] if self.detail else []),
                work_line,
                f"Rate: {rate_line}",
                f"ETA: {self.eta_text()} ({eta_scope})",
                *self._overall_lines(),
            ]
        )

    def _overall_lines(self) -> list:
        """Book and series progress lines for the console view."""
        try:
            summary = self.overall()
        except Exception:  # a display helper must never stop a run
            return []
        lines = []
        for key in ("book", "series"):
            part = summary.get(key)
            if part:
                lines.append(
                    f"{part['label']}: {part['percent']:.0f}% done, "
                    f"about {part.get('eta', '--')} left"
                )
        return lines

    def render(self) -> Any:
        """Rich renderable (a Panel) when rich is available, else plain text."""
        if _RICH:
            return _RichPanel(_RichText(self.render_text()), title="StoryAI", border_style="dim")
        return self.render_text()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _log(self) -> None:
        """Append one timestamped line for this transition to progress.log."""
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        book = self.book if self.book is not None else "--"
        chapter = self.chapter if self.chapter is not None else "--"
        step = self.step or "--"
        rate = f"{self.rate:.1f}tok/s" if self.rate is not None else "--"
        line = (
            f"{timestamp} book={book} chapter={chapter} "
            f"step={step} words={self.words} rate={rate}"
        )
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
            fh.flush()

    def _refresh(self, *, batch: bool = False) -> None:
        """Update the display (live panel when possible, else plain print)."""
        if self._on_update is not None:
            try:
                self._on_update(self.snapshot())
            except Exception:
                # A monitoring page must never interrupt book generation.
                pass
        if self._live_ok:
            try:
                if self._live is None:
                    self._live = _RichLive(
                        self.render(),
                        console=self._console,
                        transient=False,
                        refresh_per_second=8,
                    )
                    self._live.start()
                else:
                    self._live.update(self.render())
                return
            except Exception:
                # Degrade gracefully: fall back to plain prints.
                self._live_ok = False
                self._stop_live()
        if batch:
            self._print_separator()
            self._console.print(self.render_text())

    def _stop_live(self) -> None:
        if self._live is not None:
            try:
                self._live.stop()
            except Exception:
                pass
            self._live = None
