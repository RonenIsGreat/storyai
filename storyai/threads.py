"""Promise schedule: open threads and set-ups, tracked by ID until paid off.

``output/series/threads.json`` keeps every promise made to the reader:

- **arc set-ups** (from ``arc.json``: planted in one book, paying off in a
  later one), added when their book starts;
- **ledger threads**: entries of the ledger's ``open_threads`` and
  ``setups_open``, picked up after each chapter's ledger fold. A ledger
  thread is resolved when the fold removes it.

Each thread gets an ID (``T1``, ``T2``...) and remembers when it was opened
and last advanced, counted in chapters across the whole series. Before a
chapter is planned, :meth:`ThreadBook.schedule` lists the open threads for
the chapter plan and names the ones it *must* pick up: threads not touched
for ``planning.thread_max_age`` chapters (overdue), arc set-ups due in this
book once its last two chapters arrive, and every open thread in the last
two chapters of the series. Scene cards name the IDs they ``advances`` /
``resolves``; :meth:`ThreadBook.touch` records that.

All updates are idempotent per chapter, so a resumed run gives the same
schedule.
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Optional, Tuple

from storyai.state import RunState, write_json

__all__ = ["ThreadBook"]

#: Most required threads per chapter (oldest first), so a plan stays possible.
MAX_REQUIRED = 4
#: Most threads listed in a chapter plan prompt.
MAX_LISTED = 15
_LEDGER_KEYS = ("open_threads", "setups_open")


def _text(entry: Any) -> str:
    if isinstance(entry, str):
        return " ".join(entry.split())
    return json.dumps(entry, sort_keys=True, ensure_ascii=False)


class ThreadBook:
    """The series' open threads (see module docstring)."""

    def __init__(self, state: RunState) -> None:
        self.path = state.step_path("series", 0, 0, "threads")
        data: Dict[str, Any] = {}
        if self.path.is_file():
            try:
                data = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = {}
        self.clock: int = int(data.get("clock", 0))
        self.positions: Dict[str, int] = dict(data.get("positions", {}))
        self.threads: List[Dict[str, Any]] = list(data.get("threads", []))
        self.synced: List[str] = list(data.get("synced", []))
        self.touched: List[str] = list(data.get("touched", []))
        self.arc_books: List[int] = list(data.get("arc_books", []))

    # ------------------------------------------------------------------

    def save(self) -> None:
        write_json(self.path, {
            "clock": self.clock, "positions": self.positions, "threads": self.threads,
            "synced": self.synced, "touched": self.touched, "arc_books": self.arc_books,
        })

    def position(self, book: int, chapter: int) -> int:
        """Series-wide chapter number of (book, chapter), assigned on first use."""
        key = f"{book}:{chapter}"
        if key not in self.positions:
            self.clock += 1
            self.positions[key] = self.clock
        return self.positions[key]

    def _new(self, text: str, source: str, book: int, chapter: int, due_book: Optional[int]) -> Dict[str, Any]:
        seq = self.position(book, chapter) if chapter else self.clock
        thread = {
            "id": f"T{len(self.threads) + 1}", "text": text, "source": source,
            "opened": f"{book}:{chapter}", "opened_seq": seq, "last_seq": seq,
            "due_book": due_book, "status": "open",
        }
        self.threads.append(thread)
        return thread

    def open_threads(self) -> List[Dict[str, Any]]:
        return [t for t in self.threads if t["status"] == "open"]

    # ------------------------------------------------------------------

    def add_arc_setups(self, book: int, arc_entry: Dict[str, Any]) -> None:
        """Add the set-ups the arc plants in *book* (once per book)."""
        if book in self.arc_books:
            return
        for setup in arc_entry.get("setups") or []:
            if isinstance(setup, str):
                text, due = setup.strip(), None
            elif isinstance(setup, dict) and str(setup.get("setup", "")).strip():
                text = str(setup["setup"]).strip()
                if str(setup.get("payoff", "")).strip():
                    text += " -> " + str(setup["payoff"]).strip()
                try:
                    due = int(setup.get("pays_off_in"))
                except (TypeError, ValueError):
                    due = None
            else:
                continue
            if text:
                self._new(text, "arc", book, 0, due)
        self.arc_books.append(book)

    def sync_from_ledger(self, ledger: Optional[Dict[str, Any]], book: int, chapter: int) -> None:
        """Open new ledger threads and resolve the ones the ledger dropped."""
        key = f"{book}:{chapter}"
        if key in self.synced or not isinstance(ledger, dict):
            return
        current = {
            _text(entry)
            for name in _LEDGER_KEYS
            for entry in ledger.get(name, []) or []
            if _text(entry)
        }
        open_texts = {t["text"] for t in self.open_threads() if t["source"] == "ledger"}
        seq = self.position(book, chapter)
        for thread in self.open_threads():
            if thread["source"] == "ledger" and thread["text"] not in current:
                thread["status"] = "resolved"
                thread["resolved"] = key
                thread["last_seq"] = seq
        for text in sorted(current - open_texts):
            self._new(text, "ledger", book, chapter, None)
        self.synced.append(key)

    def touch(self, cards: Iterable[Dict[str, Any]], book: int, chapter: int) -> None:
        """Record the IDs a chapter's scene cards advance or resolve."""
        key = f"{book}:{chapter}"
        if key in self.touched:
            return
        seq = self.position(book, chapter)
        by_id = {t["id"]: t for t in self.threads}
        for card in cards:
            for field in ("advances", "resolves"):
                for thread_id in card.get(field, []) or []:
                    thread = by_id.get(str(thread_id).upper())
                    if thread is None or thread["status"] != "open":
                        continue
                    thread["last_seq"] = seq
                    if field == "resolves" and thread["source"] == "arc":
                        thread["status"] = "resolved"
                        thread["resolved"] = key
        self.touched.append(key)

    # ------------------------------------------------------------------

    def schedule(
        self,
        book: int,
        chapter: int,
        chapters_in_book: int,
        final_book: bool,
        max_age: int,
    ) -> Tuple[str, List[str]]:
        """(prompt block, required IDs) for planning chapter *chapter* of *book*."""
        seq = self.position(book, chapter)
        closing = chapter >= chapters_in_book - 1  # the book's last two chapters
        rows = []
        for thread in self.open_threads():
            age = seq - thread["last_seq"]
            must = closing and (
                final_book or (thread["source"] == "arc" and thread.get("due_book") == book)
            )
            overdue = bool(max_age) and age >= max_age
            if thread["source"] == "arc" and (thread.get("due_book") or 0) > book:
                overdue = False  # planted for a later book: no pressure yet
            rows.append((thread, age, must, overdue))
        rows.sort(key=lambda r: (not r[2], not r[3], -r[1]))
        required = [r[0]["id"] for r in rows if r[2]][:MAX_REQUIRED]
        for thread, _age, _must, overdue in rows:
            if overdue and len(required) < MAX_REQUIRED and thread["id"] not in required:
                required.append(thread["id"])
        lines = []
        for thread, age, must, overdue in rows[:MAX_LISTED]:
            tags = []
            if must:
                tags.append("MUST RESOLVE NOW")
            elif overdue:
                tags.append(f"OVERDUE: untouched for {age} chapters, advance or resolve it")
            if thread["source"] == "arc" and thread.get("due_book"):
                tags.append(f"pays off in book {thread['due_book']}")
            suffix = f" [{'; '.join(tags)}]" if tags else ""
            lines.append(f"- {thread['id']}: {thread['text']}{suffix}")
        return "\n".join(lines), required

    def summary_block(self) -> str:
        """All open threads, one line each (for the book editor)."""
        return "\n".join(f"- {t['id']}: {t['text']}" for t in self.open_threads()[:MAX_LISTED * 2])
