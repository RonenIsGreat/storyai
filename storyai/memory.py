"""Series-wide scene index: find earlier scenes that connect to a new one.

After each chapter is written, its scene cards (summary, characters,
location) are recorded in ``output/series/scene_index.json``. It lives under
``series/`` so it survives a book's finalize. When a new scene is planned,
:func:`related` scores every earlier scene by shared characters, shared
location and shared keywords, and the best few go into the scene prompt, so
the writer can stay consistent with, and call back to, events many chapters
or a whole book ago. No LLM is involved.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, Iterable, List, Optional

from storyai.state import RunState, write_json

__all__ = ["load_index", "record_chapter", "related"]

_WORD = re.compile(r"[A-Za-z][A-Za-z']+")
#: Words too common to link two scenes.
_STOP = frozenset(
    "about after again against also back because been before being between both "
    "come could does down each even from have here into just know like little look "
    "make more most much must never next only other over said scene some still such "
    "take than that their them then there these they thing think this those through "
    "time very want were what when where which while will with would your chapter "
    "tries finds gets goes turns ends starts begins wants".split()
)
#: Minimum score for a scene to count as related.
MIN_SCORE = 3


def _path(state: RunState):
    return state.step_path("series", 0, 0, "scene_index")


def load_index(state: RunState) -> List[Dict[str, Any]]:
    """All recorded scenes (empty when nothing is recorded yet)."""
    path = _path(state)
    if not path.is_file():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return [entry for entry in data if isinstance(entry, dict)] if isinstance(data, list) else []


def record_chapter(state: RunState, book: int, chapter: int, cards: Iterable[Dict[str, Any]]) -> None:
    """Store (or replace) the scenes of one chapter in the index."""
    entries = [
        e for e in load_index(state)
        if (e.get("book"), e.get("chapter")) != (book, chapter)
    ]
    for number, card in enumerate(cards, start=1):
        if not isinstance(card, dict) or not str(card.get("summary", "")).strip():
            continue
        characters = card.get("characters") if isinstance(card.get("characters"), list) else []
        entries.append({
            "book": book,
            "chapter": chapter,
            "scene": number,
            "summary": str(card["summary"]).strip(),
            "characters": [str(name) for name in characters],
            "location": str(card.get("location", "") or "").strip(),
        })
    entries.sort(key=lambda e: (e["book"], e["chapter"], e["scene"]))
    write_json(_path(state), entries)


def _keywords(*texts: Any) -> set[str]:
    words = set()
    for text in texts:
        for word in _WORD.findall(str(text or "")):
            word = word.casefold()
            if len(word) >= 4 and word not in _STOP:
                words.add(word)
    return words


def _score(entry: Dict[str, Any], card: Dict[str, Any]) -> int:
    card_people = {str(n).casefold() for n in card.get("characters", []) or []}
    entry_people = {str(n).casefold() for n in entry.get("characters", []) or []}
    score = 2 * len(card_people & entry_people)
    location = str(card.get("location", "") or "").casefold().strip()
    if location and location == str(entry.get("location", "")).casefold().strip():
        score += 2
    shared = _keywords(
        card.get("summary"), card.get("opposition"), card.get("turn"),
        card.get("pov_goal"), card.get("location"),
    ) & _keywords(entry.get("summary"), entry.get("location"))
    return score + min(4, len(shared))


def related(
    entries: List[Dict[str, Any]],
    card: Dict[str, Any],
    book: int,
    chapter: int,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """The *limit* earlier scenes most related to *card*.

    The current and previous chapter are left out (the prompt already has
    the text just written). Scenes need :data:`MIN_SCORE` to count; ties go
    to the more recent scene.
    """
    if limit <= 0:
        return []
    scored = []
    for entry in entries:
        entry_book, entry_chapter = entry.get("book", 0), entry.get("chapter", 0)
        if entry_book > book or (entry_book == book and entry_chapter >= chapter - 1):
            continue
        score = _score(entry, card)
        if score >= MIN_SCORE:
            scored.append((score, entry_book, entry_chapter, entry.get("scene", 0), entry))
    scored.sort(key=lambda item: (-item[0], -item[1], -item[2], -item[3]))
    return [item[4] for item in scored[:limit]]
