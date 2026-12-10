"""Chapter and book summaries and the continuity ledger.

:class:`ContinuityMixin` (mixed into :class:`storyai.writer.Writer`) runs the
steps after each chapter:

- ``summarize_chapter`` -> one paragraph in ``chapters/chapter_NN.summary.md``
  (falls back to the chapter's scene cards if the model fails);
- ``update_ledger`` -> the per-chapter ledger fold: each call folds one
  chapter into ``ledger_chNN.json`` (sub-step ``write:B:C:ledger_ch``),
  chaining from the previous chapter's; the model returns only an add/remove
  change set (:func:`_apply_ledger_delta`). A missing or corrupt ledger
  artifact raises ``RuntimeError`` naming the file. The last chapter
  (``final=True``) also writes the book-level ``ledger.json``;
- ``book_summary`` -> one paragraph in ``book_XX/book_summary.md``, which
  the next book is planned from.

Prompts see the ledger through :func:`storyai.budget.ledger_view`, so a long
series still fits the context; the stored ledger keeps every fact.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from storyai.budget import dedupe_characters, fit_prompt, ledger_text, shorten_words
from storyai.llm import LLMError
from storyai.progress import log_event
from storyai.state import atomic_write, write_json

#: The top-level keys of a continuity ledger. ``open_threads`` holds unresolved
#: questions, setups and clues; ``used_bits`` the jokes, gags and images
#: already used (so later chapters don't repeat them).
LEDGER_KEYS = (
    "locations", "knowledge", "injuries", "items", "relationships",
    "open_threads", "used_bits", "characters", "clues_revealed", "setups_open",
)
#: Keys added later: a stored ledger without them still loads (they start empty).
_OPTIONAL_LEDGER_KEYS = frozenset({"characters", "clues_revealed", "setups_open"})
#: ``used_bits`` keeps only the newest entries so prompts stay small.
_USED_BITS_LIMIT = 40


class ContinuityMixin:
    """Summaries and the ledger for :class:`storyai.writer.Writer`."""

    def summarize_chapter(self, book: int, chapter: int) -> str:
        """Summarize a finished chapter in one paragraph (is_done guarded).

        Saves the summary to ``chapters/chapter_NN.summary.md`` and returns it.

        Raises ``RuntimeError`` if the chapter step is not done: a summary
        must never be produced for a chapter that has not been written.
        """
        if not self.state.is_done("write", book, chapter, "chapter"):
            raise RuntimeError(
                f"chapter {book:02d}.{chapter:02d} is not done — "
                "run write_chapter before summarizing"
            )
        if self.state.is_done("write", book, chapter, "summary"):
            path = self.state.step_path("write", book, chapter, "summary")
            return path.read_text(encoding="utf-8").strip()

        chapter_path = self._chapter_path(book, chapter)
        chapter_text = (
            chapter_path.read_text(encoding="utf-8") if chapter_path.is_file() else ""
        )
        prompt = (
            "Summarize the following chapter in ONE paragraph.\n\n"
            + chapter_text
            + "\n\nReturn ONLY the one-paragraph summary: no title, no preamble."
        )
        try:
            text = self.llm.complete(prompt, temperature=0.5).strip()
        except LLMError as exc:
            # The chapter's own scene cards say what happens in it.
            text = self._fallback_chapter_summary(book, chapter)
            if not text:
                raise
            log_event(self.state.root, "fallback",
                      f"chapter summary built from the scene plan: {exc}"[:200], book, chapter)
        self._write_text_step("write", book, chapter, "summary", text)
        return text

    def _fallback_chapter_summary(self, book: int, chapter: int) -> str:
        path = self.state.step_path("write", book, chapter, "plan")
        try:
            scenes = json.loads(path.read_text(encoding="utf-8")).get("scenes", [])
        except (OSError, ValueError, AttributeError):
            return ""
        return " ".join(
            str(card.get("summary", "")).strip()
            for card in scenes if isinstance(card, dict) and str(card.get("summary", "")).strip()
        )

    def update_ledger(
        self,
        book: int,
        chapter: int,
        ledger_before: Optional[Dict[str, Any]] = None,
        final: bool = False,
    ) -> Dict[str, Any]:
        """Fold one chapter into the book's continuity ledger.

        The fold is a per-chapter sub-step (``write:B:C:ledger_ch``): the
        result of folding chapter *chapter* is written to
        ``ledger_chNN.json`` and the step is marked done, so a rerun
        resumes at the first chapter whose sub-step is not done instead of
        re-folding (and re-calling the LLM for) chapters already folded.
        Each fold chains from the previous chapter's
        ``ledger_ch{N-1}.json`` (chapter 1 chains from *ledger_before*,
        the previous book's final ledger). A missing or corrupt ledger
        artifact raises ``RuntimeError`` naming the file — the fold never
        silently restarts from an empty ledger.

        With ``final=True`` (the last chapter of the book) the fold result
        is also written to the book-level ``ledger.json`` and the
        book-level ``write:B:0:ledger`` step is marked done.
        """
        substep_path = self.state.step_path("write", book, chapter, "ledger_ch")
        if self.state.is_done("write", book, chapter, "ledger_ch"):
            ledger = _load_ledger_artifact(substep_path)
        else:
            previous: Optional[Dict[str, Any]] = None
            if chapter > 1:
                prev_path = self.state.step_path(
                    "write", book, chapter - 1, "ledger_ch"
                )
                if not prev_path.is_file():
                    raise RuntimeError(
                        f"missing previous ledger sub-step {prev_path} — "
                        "the ledger fold is incomplete; delete the partial "
                        "ledger_ch*.json artifacts and re-run the fold"
                    )
                previous = _load_ledger_artifact(prev_path)
            else:
                previous = ledger_before

            # The new chapter's summary (preferred) or its full text.
            summary_path = self.state.step_path("write", book, chapter, "summary")
            chapter_path = self._chapter_path(book, chapter)
            if summary_path.is_file():
                chapter_text = summary_path.read_text(encoding="utf-8")
            elif chapter_path.is_file():
                chapter_text = chapter_path.read_text(encoding="utf-8")
            else:
                chapter_text = ""

            build = lambda budget: (  # noqa: E731 - rebuilt per ledger budget
                "Update the continuity ledger after a new chapter.\n\n"
                "Previous ledger (the latest known state):\n"
                + (
                    ledger_text(previous, budget)
                    if previous else json.dumps({key: [] for key in LEDGER_KEYS})
                )
                + "\n\nNew chapter text:\n"
                + chapter_text
                + "\n\nReturn only a compact JSON change set with exactly two "
                "top-level keys: add and remove. Each holds these list keys: "
                + ", ".join(LEDGER_KEYS)
                + ". Use this shape: "
                + json.dumps({op: {key: [] for key in LEDGER_KEYS} for op in ("add", "remove")})
                + ". Add only new or changed facts from this chapter; do not repeat "
                "unchanged facts. To change or retire a fact, put its exact "
                "existing entry in remove and its replacement, if any, in add. "
                "Only remove facts that are contradicted, resolved, lost, or no "
                "longer true. open_threads holds unresolved questions, setups, "
                "promises and clues (remove one when the story resolves it). "
                "used_bits holds short labels for the jokes, gags and striking "
                "images this chapter used, so later chapters don't repeat them. "
                "characters holds one object per important character for their "
                "state right now: {\"name\", \"where\", \"wants_now\", \"condition\", "
                "\"stance\", \"knows\"} (stance = how they feel about the narrator; "
                "knows = a short list of the important things this character "
                "knows, especially secrets and clues others don't); when a "
                "character's state changes, remove their old object and add the new "
                "one. clues_revealed lists mystery clues and answers the reader has "
                "learned. setups_open lists planted set-ups (objects, promises, "
                "hints) still waiting for a payoff; remove one when it pays off. "
                "Each list entry must be a string or an object."
            )
            prompt = fit_prompt(self.llm, build, 2048)
            try:
                delta = self.llm.complete_json(
                    prompt,
                    schema_validator=_validate_ledger_delta,
                    max_tokens=2048,
                    temperature=self.config.json_temperature,
                )
            except LLMError as exc:
                # Keep the facts we have rather than stop the run; the next
                # chapter's update sees this chapter's events in its text.
                log_event(self.state.root, "fallback",
                          f"ledger not updated for this chapter: {exc}"[:200], book, chapter)
                delta = {"add": {}, "remove": {}}
            ledger = _apply_ledger_delta(previous, delta)
            write_json(substep_path, ledger)
            self.state.mark_done("write", book, chapter, "ledger_ch")

        if final and not self.state.is_done("write", book, 0, "ledger"):
            # Guarded like every other step: a rerun must never rewrite the
            # book-level ledger.json from the chapter sub-steps — that would
            # silently heal a corrupt artifact instead of failing loudly.
            ledger_path = self.state.step_path("write", book, 0, "ledger")
            write_json(ledger_path, ledger)
            self.state.mark_done("write", book, 0, "ledger")
        return ledger

    def book_summary(self, book: int, num_chapters: Optional[int] = None) -> str:
        """Summarize the whole book in one paragraph (is_done guarded).

        Reads the per-chapter ``.summary.md`` sidecars, asks the LLM for one
        paragraph, saves it to ``book_XX/book_summary.md`` and returns it.
        """
        if self.state.is_done("write", book, 0, "book_summary"):
            path = self.state.step_path("write", book, 0, "book_summary")
            return path.read_text(encoding="utf-8").strip()

        lines: List[str] = []
        count = num_chapters or self.state.book_chapter_count(book) or self.config.chapters_per_book
        for chapter in range(1, count + 1):
            summary_path = self.state.step_path("write", book, chapter, "summary")
            if summary_path.is_file():
                text = summary_path.read_text(encoding="utf-8").strip()
                if text:
                    lines.append(f"Chapter {chapter}: {text}")
        prompt = (
            "Write a one-paragraph summary of the whole book from the chapter "
            "summaries below.\n\n"
            + "\n".join(lines)
            + "\n\nReturn ONLY the single paragraph."
        )
        try:
            text = self.llm.complete(prompt, temperature=0.7).strip()
        except LLMError as exc:
            if not lines:
                raise
            text = " ".join(shorten_words(line.split(": ", 1)[-1], 40) for line in lines)
            log_event(self.state.root, "fallback",
                      f"book summary joined from chapter summaries: {exc}"[:200], book)
        self._write_text_step("write", book, 0, "book_summary", text)
        return text


    def _write_text_step(
        self, phase: str, book: int, chapter: int, step: str, text: str
    ) -> None:
        """Atomically write a *text* artifact and mark the step done."""
        atomic_write(self.state.step_path(phase, book, chapter, step), text)
        self.state.mark_done(phase, book, chapter, step)


def _load_ledger_artifact(path: Path) -> Dict[str, Any]:
    """Load a ledger artifact, raising ``RuntimeError`` naming the file.

    Fail-loud on corruption: a silent fallback to an empty ledger would
    restart the fold from nothing and lose every fact folded so far.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"corrupt ledger artifact {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(
            f"corrupt ledger artifact {path}: expected a JSON object, "
            f"got {type(data).__name__}"
        )
    return data


def _validate_ledger(obj: Any) -> None:
    """Light ledger check: the ledger keys, each a list of strings/objects."""
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object, got " + type(obj).__name__)
    for key in LEDGER_KEYS:
        if key not in obj:
            if key in _OPTIONAL_LEDGER_KEYS:
                continue
            raise ValueError(f"missing required key: {key!r}")
        value = obj[key]
        if not isinstance(value, list):
            raise ValueError(f"key {key!r} must be a list, got {type(value).__name__}")
        for index, item in enumerate(value):
            if not isinstance(item, (str, dict)):
                raise ValueError(
                    f"{key}[{index}] must be a string or an object, "
                    f"got {type(item).__name__}"
                )


def _validate_ledger_delta(obj: Any) -> None:
    """Validate a compact ledger change set returned by the LLM.

    ``add`` and ``remove`` may leave out keys (treated as empty lists) but
    must not use unknown ones.
    """
    if not isinstance(obj, dict) or set(obj) != {"add", "remove"}:
        raise ValueError("expected an object with exactly 'add' and 'remove'")
    for operation in ("add", "remove"):
        changes = obj[operation]
        if not isinstance(changes, dict):
            raise ValueError(f"{operation} must be an object")
        unknown = sorted(set(changes) - set(LEDGER_KEYS))
        if unknown:
            raise ValueError(
                f"{operation} has unknown key(s) {', '.join(unknown)}; allowed: "
                + ", ".join(LEDGER_KEYS)
            )
        for key in LEDGER_KEYS:
            entries = changes.get(key, [])
            if not isinstance(entries, list):
                raise ValueError(
                    f"{operation}.{key} must be a list, "
                    f"got {type(entries).__name__}"
                )
            for index, item in enumerate(entries):
                if not isinstance(item, (str, dict)):
                    raise ValueError(
                        f"{operation}.{key}[{index}] must be a string or an "
                        f"object, got {type(item).__name__}"
                    )


def _character_states(ledger: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Ledger ``characters`` entries as ``{casefolded name: one-line state}``."""
    states: Dict[str, str] = {}
    entries = ledger.get("characters") if isinstance(ledger, dict) else None
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or not str(entry.get("name", "")).strip():
            continue
        parts = [
            f"{label}: {entry[key]}"
            for key, label in (
                ("where", "where"), ("wants_now", "wants"),
                ("condition", "condition"), ("stance", "stance"),
            )
            if str(entry.get(key, "")).strip()
        ]
        knows = entry.get("knows")
        if isinstance(knows, list) and knows:
            parts.append("knows: " + ", ".join(str(k) for k in knows[:8]))
        elif isinstance(knows, str) and knows.strip():
            parts.append("knows: " + knows.strip())
        if parts:
            # The newest entry for a name wins.
            states[str(entry["name"]).strip().casefold()] = "; ".join(parts)
    return states


def _apply_ledger_delta(
    previous: Optional[Dict[str, Any]], delta: Dict[str, Any]
) -> Dict[str, Any]:
    """Apply validated add/remove operations to a full ledger deterministically."""
    _validate_ledger_delta(delta)
    ledger = {
        key: list(previous.get(key, [])) if previous is not None else []
        for key in LEDGER_KEYS
    }
    for key in LEDGER_KEYS:
        removals = delta["remove"].get(key, [])
        additions = delta["add"].get(key, [])
        ledger[key] = [entry for entry in ledger[key] if entry not in removals]
        for entry in additions:
            if entry not in ledger[key]:
                ledger[key].append(entry)
    ledger["used_bits"] = ledger["used_bits"][-_USED_BITS_LIMIT:]
    ledger["characters"] = dedupe_characters(ledger["characters"])
    for key in _OPTIONAL_LEDGER_KEYS:
        if not ledger[key]:
            del ledger[key]  # newer keys appear only once they hold something
    _validate_ledger(ledger)
    return ledger
