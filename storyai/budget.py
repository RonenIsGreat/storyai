"""Keep prompts inside the model's context window.

The continuity ledger only grows: facts are added every chapter and a small
model rarely removes any, and it carries over from book to book. Sent whole,
it eventually leaves no room for the answer and the run stops at the same
step on every retry. These helpers show a *view* of it that fits a budget;
the stored ledger itself is never cut, so nothing is lost and the thread
schedule (which resolves a thread when it leaves the stored ledger) is not
disturbed.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

__all__ = [
    "ledger_view", "ledger_text", "shorten_words", "dedupe_characters", "fits", "fit_prompt",
]

#: Trimmed first (oldest entries first) when a ledger view is over budget.
_TRIM_FIRST = (
    "used_bits", "locations", "items", "injuries", "relationships",
    "knowledge", "clues_revealed",
)
#: Trimmed only when everything above is down to its last few entries.
_TRIM_LAST = ("setups_open", "open_threads")
#: Entries per list that are kept even under a tight budget.
_KEEP_MIN = 4
#: ``knows`` entries shown per character.
_KNOWS_SHOWN = 8


def _size(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False))


def dedupe_characters(entries: List[Any]) -> List[Any]:
    """One state object per character name: the newest wins.

    The ledger update is asked to remove a character's old object when it
    adds a new one, but it must quote the old one exactly, so duplicates pile
    up. Entries that are not named objects are kept as they are.
    """
    newest: Dict[str, int] = {}
    for index, entry in enumerate(entries):
        if isinstance(entry, dict) and str(entry.get("name", "")).strip():
            newest[str(entry["name"]).strip().casefold()] = index
    kept = []
    for index, entry in enumerate(entries):
        if isinstance(entry, dict) and str(entry.get("name", "")).strip():
            if newest[str(entry["name"]).strip().casefold()] != index:
                continue
        kept.append(entry)
    return kept


def _compact_character(entry: Any) -> Any:
    if not isinstance(entry, dict):
        return entry
    entry = {k: v for k, v in entry.items() if v not in (None, "", [], {})}
    knows = entry.get("knows")
    if isinstance(knows, list) and len(knows) > _KNOWS_SHOWN:
        entry["knows"] = knows[-_KNOWS_SHOWN:]
    return entry


def ledger_view(ledger: Optional[Dict[str, Any]], max_chars: int) -> Dict[str, Any]:
    """The ledger as compact JSON-ready data no longer than *max_chars*.

    Characters are deduplicated and their ``knows`` lists shortened; then
    the oldest entries are dropped, from the longest list first, starting
    with the least important keys. A ``"_not_shown"`` entry tells the model
    how many older facts were left out.
    """
    if not isinstance(ledger, dict):
        return {}
    view: Dict[str, Any] = {}
    for key, value in ledger.items():
        if not value:
            continue
        if key == "characters" and isinstance(value, list):
            value = [_compact_character(e) for e in dedupe_characters(value)]
        view[key] = list(value) if isinstance(value, list) else value
    dropped = 0
    # Room for the "_not_shown" note added when anything is cut.
    limit = max_chars - 60 if _size(view) > max_chars else max_chars
    for group in (_TRIM_FIRST, _TRIM_LAST, ("characters",)):
        while _size(view) > limit:
            candidates = [
                k for k in group
                if isinstance(view.get(k), list) and len(view[k]) > _KEEP_MIN
            ]
            if not candidates:
                break
            longest = max(candidates, key=lambda k: _size(view[k]))
            view[longest].pop(0)
            dropped += 1
    # Last resort: drop whole lists, least important first.
    for key in _TRIM_FIRST + _TRIM_LAST:
        if _size(view) <= limit:
            break
        if key in view:
            dropped += len(view.pop(key)) if isinstance(view[key], list) else 1
    if dropped:
        view["_not_shown"] = f"{dropped} older facts left out to save space"
    return view


def ledger_text(ledger: Optional[Dict[str, Any]], max_chars: int) -> str:
    """:func:`ledger_view` as one line of JSON (``"{}"`` when empty)."""
    return json.dumps(ledger_view(ledger, max_chars), ensure_ascii=False)


def shorten_words(text: str, limit: int) -> str:
    """The first *limit* words of *text*, with an ellipsis if cut."""
    words = str(text).split()
    if len(words) <= limit:
        return " ".join(words)
    return " ".join(words[:limit]) + " ..."


def fits(llm: Any, prompt: str, needed_tokens: int, system: Optional[str] = None) -> bool:
    """True when *prompt* leaves *needed_tokens* for the answer.

    A client that cannot tell (a test double) is assumed to fit.
    """
    measure = getattr(llm, "available_output_tokens", None)
    if not callable(measure):
        return True
    try:
        available = measure(prompt, system)
    except Exception:  # noqa: BLE001 - a client that cannot measure is assumed to fit
        return True
    if not isinstance(available, int) or isinstance(available, bool):
        return True
    return available >= needed_tokens


def fit_prompt(
    llm: Any,
    build: Any,
    needed_tokens: int,
    budgets: tuple = (16000, 10000, 6000, 3000, 1500),
    system: Optional[str] = None,
) -> str:
    """``build(budget)`` for the largest budget whose prompt fits.

    *build* takes a size budget (characters for the part that can shrink)
    and returns the full prompt. If even the smallest does not fit, that
    one is returned and the call itself decides what to do.
    """
    prompt = ""
    for budget in budgets:
        prompt = build(budget)
        if fits(llm, prompt, needed_tokens, system):
            break
    return prompt
