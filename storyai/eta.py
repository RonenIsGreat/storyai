"""Whole-run progress and ETAs from learned speeds.

The run is modelled as a list of work items, each with an expected
duration:

- ``series_plan``: bible, voice sample and arc (once per series);
- ``book_plan``: book plan, outline and title;
- ``write``: one chapter, from scene plan to ledger fold, including every
  review cycle; expected time = the chapter's target words x the learned
  seconds per target word;
- ``book_review``: the whole-book revision;
- ``audio``: one chapter's synthesis and MP3; expected time = its words x
  the learned seconds per word.

Durations start from rough defaults and are replaced by measurements as
soon as an item finishes (an exponential moving average, so they follow the
machine without jumping around). Measured speeds are saved to
``output/progress_stats.json``, so a resumed run, or the next book, starts
with real numbers. Items found already done on disk (a resumed run) count
as done without being timed.

From that the model gives the current item's, the book's and the whole
series' completion percentage and remaining time. The current item counts
partly done: by its share of finished work units when the caller knows them
(TTS characters), otherwise by elapsed time against its expected duration,
capped at 95% so an overrunning item never shows as finished.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

__all__ = ["ProgressModel", "DEFAULT_RATES"]

#: Starting estimates, replaced by measurements as the run goes.
DEFAULT_RATES: Dict[str, float] = {
    "series_plan_s": 600.0,       # bible, voice sample and arc
    "book_plan_s": 420.0,         # book plan, outline (+ review) and title
    "write_s_per_word": 0.25,     # per target word, all review cycles included
    "book_review_s": 600.0,       # whole-book revision
    "audio_s_per_word": 0.6,      # per written word, synthesis + MP3
    "words_ratio": 1.0,           # written words / target words
}
#: Weight of a new measurement in the moving average.
_NEW_WEIGHT = 0.4


@dataclass
class _Chapter:
    target: int
    written: bool = False
    voiced: bool = False
    words: int = 0


@dataclass
class _Book:
    number: int
    chapters: List[_Chapter]
    planned: bool = False
    estimated: bool = True
    reviewed: bool = False


class ProgressModel:
    """Work items, learned speeds and the resulting percentages and ETAs."""

    def __init__(
        self,
        stats_path: Optional[Path | str] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.stats_path = Path(stats_path) if stats_path else None
        self._clock = clock
        self.rates: Dict[str, float] = dict(DEFAULT_RATES)
        self.samples: Dict[str, int] = {key: 0 for key in DEFAULT_RATES}
        self._load()
        self.books: Dict[int, _Book] = {}
        self.audio = True
        self.review = True
        self.trial = False
        self.series_planned = False
        self.current: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------

    def _load(self) -> None:
        if self.stats_path is None or not self.stats_path.is_file():
            return
        try:
            data = json.loads(self.stats_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        for key, value in (data.get("rates") or {}).items():
            if key in self.rates and isinstance(value, (int, float)) and value > 0:
                self.rates[key] = float(value)
        for key, value in (data.get("samples") or {}).items():
            if key in self.samples and isinstance(value, int):
                self.samples[key] = value

    def _save(self) -> None:
        if self.stats_path is None:
            return
        try:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            self.stats_path.write_text(
                json.dumps({"rates": self.rates, "samples": self.samples}, indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError:
            pass

    def setup(
        self,
        books: Dict[int, List[int]],
        *,
        audio: bool = True,
        review: bool = True,
        trial: bool = False,
    ) -> None:
        """Declare the books in scope with estimated chapter targets (words)."""
        self.books = {
            number: _Book(number, [_Chapter(max(1, int(t))) for t in targets])
            for number, targets in books.items()
        }
        self.audio, self.review, self.trial = audio, review, trial

    def plan_book(self, book: int, targets: List[int]) -> None:
        """Replace a book's estimated chapters with its planned targets."""
        entry = self.books.get(book)
        if entry is None:
            return
        old = entry.chapters
        entry.chapters = [_Chapter(max(1, int(t))) for t in targets]
        for index, chapter in enumerate(entry.chapters):
            if index < len(old):
                chapter.written, chapter.voiced, chapter.words = (
                    old[index].written, old[index].voiced, old[index].words
                )
        entry.estimated = False

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def begin(self, kind: str, book: Optional[int] = None, chapter: Optional[int] = None) -> None:
        self.current = {"kind": kind, "book": book, "chapter": chapter, "started": self._clock()}

    def end(
        self,
        kind: str,
        book: Optional[int] = None,
        chapter: Optional[int] = None,
        words: Optional[int] = None,
        measured: bool = True,
    ) -> None:
        """Finish an item; time it unless *measured* is false (resumed work)."""
        current = self.current
        elapsed = None
        if current and current["kind"] == kind and current["book"] == book and current["chapter"] == chapter:
            elapsed = self._clock() - current["started"]
        self.current = None
        target = self._chapter(book, chapter).target if self._chapter(book, chapter) else None
        self.mark_done(kind, book, chapter, words)
        if not measured or elapsed is None or elapsed < 1.0:
            return
        if kind == "series_plan":
            self._learn("series_plan_s", elapsed)
        elif kind == "book_plan":
            self._learn("book_plan_s", elapsed)
        elif kind == "book_review":
            self._learn("book_review_s", elapsed)
        elif kind == "write" and target:
            self._learn("write_s_per_word", elapsed / target)
            if words:
                self._learn("words_ratio", words / target)
        elif kind == "audio" and words:
            self._learn("audio_s_per_word", elapsed / words)
        self._save()

    def mark_done(
        self,
        kind: str,
        book: Optional[int] = None,
        chapter: Optional[int] = None,
        words: Optional[int] = None,
    ) -> None:
        """Record an item as done (also for work found on disk)."""
        if kind == "series_plan":
            self.series_planned = True
            return
        entry = self.books.get(book) if book is not None else None
        if entry is None:
            return
        if kind == "book_plan":
            entry.planned = True
        elif kind == "book_review":
            entry.reviewed = True
        elif kind in ("write", "audio"):
            item = self._chapter(book, chapter)
            if item is None:
                return
            if words:
                item.words = int(words)
            if kind == "write":
                item.written = True
            else:
                item.voiced = True

    def _learn(self, key: str, sample: float) -> None:
        if sample <= 0:
            return
        if self.samples[key] == 0:
            self.rates[key] = sample
        else:
            self.rates[key] = (1 - _NEW_WEIGHT) * self.rates[key] + _NEW_WEIGHT * sample
        self.samples[key] += 1

    def _chapter(self, book: Optional[int], chapter: Optional[int]) -> Optional[_Chapter]:
        entry = self.books.get(book) if book is not None else None
        if entry is None or chapter is None or not 1 <= chapter <= len(entry.chapters):
            return None
        return entry.chapters[chapter - 1]

    # ------------------------------------------------------------------
    # Costs
    # ------------------------------------------------------------------

    def _audio_words(self, chapter: _Chapter) -> float:
        return chapter.words or chapter.target * self.rates["words_ratio"]

    def _items(self, entry: _Book) -> List[tuple]:
        """(kind, chapter, expected seconds, done) for one book, in order."""
        rates = self.rates
        items = [("book_plan", None, rates["book_plan_s"], entry.planned)]
        for number, chapter in enumerate(entry.chapters, start=1):
            items.append(("write", number, chapter.target * rates["write_s_per_word"], chapter.written))
        if self.review and not self.trial:
            items.append(("book_review", None, rates["book_review_s"], entry.reviewed))
        if self.audio:
            for number, chapter in enumerate(entry.chapters, start=1):
                items.append(("audio", number, self._audio_words(chapter) * rates["audio_s_per_word"],
                              chapter.voiced))
        return items

    def _partial(self, kind: str, book: Optional[int], chapter: Optional[int],
                 expected: float, fraction: Optional[float]) -> float:
        """Share (0..1) of an unfinished item that is already done."""
        current = self.current
        if not current or current["kind"] != kind or current["book"] != book or current["chapter"] != chapter:
            return 0.0
        if fraction is not None:
            return max(0.0, min(0.99, fraction))
        if expected <= 0:
            return 0.0
        return max(0.0, min(0.95, (self._clock() - current["started"]) / expected))

    def _tally(self, items, book: Optional[int], fraction: Optional[float]) -> tuple:
        total = done = 0.0
        for kind, chapter, expected, finished in items:
            total += expected
            if finished:
                done += expected
            else:
                done += expected * self._partial(kind, book, chapter, expected, fraction)
        return total, done

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    def summary(self, work_fraction: Optional[float] = None) -> Dict[str, Any]:
        """Current item, book and series progress with remaining seconds.

        *work_fraction* is the current item's finished share when known
        (for example TTS characters done / total for the chapter's audio).
        """
        current = self.current
        result: Dict[str, Any] = {"measured": self.samples["write_s_per_word"] > 0}

        # Current item.
        if current is not None:
            expected = self._expected(current["kind"], current["book"], current["chapter"])
            share = self._partial(current["kind"], current["book"], current["chapter"],
                                  expected, work_fraction)
            elapsed = self._clock() - current["started"]
            if work_fraction is not None:
                remaining = expected * (1 - share)
            else:
                remaining = max(expected - elapsed, expected * 0.05)
            result["item"] = {
                "label": _label(current["kind"], current["chapter"]),
                "percent": round(share * 100, 1),
                "eta_seconds": round(remaining),
            }

        # Current (or next unfinished) book.
        focus = current["book"] if current and current.get("book") in self.books else None
        if focus is None:
            focus = next((n for n, b in sorted(self.books.items())
                          if not all(i[3] for i in self._items(b))), None)
        if focus is None and self.books:
            focus = max(self.books)  # everything done: show the last book
        if focus is not None:
            entry = self.books[focus]
            total, done = self._tally(self._items(entry), focus, work_fraction)
            result["book"] = {
                "label": f"Book {focus}" + (" (trial)" if self.trial else ""),
                "percent": round(100 * done / total, 1) if total else 100.0,
                "eta_seconds": round(max(0.0, total - done)),
                "estimated": entry.estimated,
            }
            result["phases"] = self._phases(entry)

        # Whole scope (the series, or the trial).
        plan = self.rates["series_plan_s"]
        total = plan
        done = plan if self.series_planned else plan * self._partial(
            "series_plan", None, None, plan, work_fraction)
        for number, entry in sorted(self.books.items()):
            book_total, book_done = self._tally(self._items(entry), number, work_fraction)
            total += book_total
            done += book_done
        result["series"] = {
            "label": "Trial" if self.trial else "Series",
            "percent": round(100 * done / total, 1) if total else 100.0,
            "eta_seconds": round(max(0.0, total - done)),
        }
        mean_target = self._mean_target()
        result["speeds"] = {
            "write_minutes_per_chapter": round(mean_target * self.rates["write_s_per_word"] / 60, 1),
            "audio_minutes_per_chapter": round(
                mean_target * self.rates["words_ratio"] * self.rates["audio_s_per_word"] / 60, 1
            ) if self.audio else None,
            "write_measured": self.samples["write_s_per_word"] > 0,
            "audio_measured": self.samples["audio_s_per_word"] > 0,
        }
        return result

    def _expected(self, kind: str, book: Optional[int], chapter: Optional[int]) -> float:
        rates = self.rates
        if kind == "series_plan":
            return rates["series_plan_s"]
        if kind == "book_plan":
            return rates["book_plan_s"]
        if kind == "book_review":
            return rates["book_review_s"]
        item = self._chapter(book, chapter)
        if item is None:
            return 60.0
        if kind == "write":
            return item.target * rates["write_s_per_word"]
        if kind == "audio":
            return self._audio_words(item) * rates["audio_s_per_word"]
        return 60.0

    def _mean_target(self) -> float:
        targets = [c.target for b in self.books.values() for c in b.chapters]
        return sum(targets) / len(targets) if targets else 3000.0

    def _phases(self, entry: _Book) -> List[Dict[str, Any]]:
        current_kind = self.current["kind"] if self.current and self.current.get("book") == entry.number else None
        written = sum(1 for c in entry.chapters if c.written)
        voiced = sum(1 for c in entry.chapters if c.voiced)
        count = len(entry.chapters)

        def state(done: bool, kind: str) -> str:
            return "done" if done else "active" if current_kind == kind else "todo"

        phases = [{"name": "Plan", "state": state(entry.planned, "book_plan"), "detail": ""},
                  {"name": "Write", "state": state(written == count, "write"),
                   "detail": f"{written}/{count} chapters"}]
        if self.review and not self.trial:
            phases.append({"name": "Book review", "state": state(entry.reviewed, "book_review"),
                           "detail": ""})
        if self.audio:
            phases.append({"name": "Audio", "state": state(voiced == count, "audio"),
                           "detail": f"{voiced}/{count} chapters"})
        return phases


def _label(kind: str, chapter: Optional[int]) -> str:
    return {
        "series_plan": "Planning the series",
        "book_plan": "Planning the book",
        "write": f"Writing chapter {chapter}",
        "book_review": "Reviewing the whole book",
        "audio": f"Voicing chapter {chapter}",
    }.get(kind, kind.replace("_", " ").title())
