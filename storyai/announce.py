"""Spoken-announcement helpers for audiobook narration.

Pure helpers (no LLM, no state) that build the narrator announcement
segments prepended to a chapter's script: the spoken book title on the
first chapter of a book, and the chapter number on every chapter.
"""

from __future__ import annotations

from typing import Any, Dict, List

# Words for 0..19 (index 0 unused for 1..99 spelling).
_ONES = [
    "",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
# Words for the tens, indexed by tens digit ("" for 0 and 1).
_TENS = [
    "",
    "",
    "twenty",
    "thirty",
    "forty",
    "fifty",
    "sixty",
    "seventy",
    "eighty",
    "ninety",
]


def numbers_to_words(n: int) -> str:
    """Spell out an integer from 1 to 99 (e.g. 24 -> "twenty-four").

    Values outside 1..99 (including n <= 0) fall back to ``str(n)`` so
    callers can still announce larger numbers without crashing.
    """
    if not 1 <= n <= 99:
        return str(n)
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    if ones == 0:
        return _TENS[tens]
    return f"{_TENS[tens]}-{_ONES[ones]}"


def announcement_segments(
    book_title: str, book: int, chapter: int
) -> List[Dict[str, Any]]:
    """Build the narrator announcement segments for a chapter.

    - Book 1, chapter 1: the title, then "Chapter one."
    - Book 1, later chapters: "Chapter N." only.
    - Book 2+, chapter 1: "Book N.", the title, then "Chapter one."
    - Book 2+, later chapters: "Chapter N." only.

    Each segment is a plain narrator line (``kind`` "announcement", no
    scene break) and the first segment carries no leading pause. A new
    list is returned on every call.
    """
    segments: List[Dict[str, Any]] = []

    def add(text: str) -> None:
        segments.append(
            {
                "speaker": "narrator",
                "text": text,
                "kind": "announcement",
                "scene_break": False,
            }
        )

    if chapter == 1:
        if book > 1:
            add(f"Book {numbers_to_words(book)}.")
        add(f"{book_title}.")
    add(f"Chapter {numbers_to_words(chapter)}.")
    return segments
