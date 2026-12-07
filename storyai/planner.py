"""Planning steps 1-3: series bible, multi-book arc, per-book outlines.

Every step is a single JSON-producing LLM call through
:meth:`storyai.llm.LLMClient.complete_json` with a dedicated validator
and bounded retries (the validator's error message is fed back into the
next attempt). On success the artifact is written atomically via
:func:`storyai.state.write_json` to the canonical
:meth:`storyai.state.RunState.step_path` and the step is recorded with
:meth:`storyai.state.RunState.mark_done`, so a rerun resumes by
re-reading the saved artifact instead of calling the LLM again.

Steps:

1. :meth:`Planner.series_bible` -> ``output/series/bible.json``:
   ``{world, rules, themes, characters: [{name, role, voice_description,
   ...}]}`` (at least one character, each with a non-empty
   ``voice_description``).
2. :meth:`Planner.series_arc` -> ``output/series/arc.json``:
   a list of ``{book, goal, climax, change}``, one paragraph each,
   exactly ``config.num_books`` entries.
3. :meth:`Planner.book_outline` -> ``output/book_XX/outline.json``:
   ``{chapters: [{number, title, summary, beats: [3-5 strings]}]}`` with
   exactly ``config.chapters_per_book`` chapters.
4. :meth:`Planner.book_title` -> ``output/book_XX/title.json``:
   ``{"title": <short spoken title>}``, the title the narrator speaks at
   the start of the book.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from storyai.config import Config
from storyai.llm import LLMClient, validate_schema
from storyai.state import RunState, write_json

__all__ = ["Planner", "validate_bible", "validate_arc", "validate_outline", "validate_title"]

#: System prompt shared by all planning calls.
_PLANNER_SYSTEM = (
    "You are the planning module of a local book-series pipeline. "
    "Respond with ONLY a valid JSON object, exactly matching the requested shape. "
    "Be concrete and specific: name characters, places, actions and consequences. "
    "Never use vague filler such as 'tensions rise' or 'things get worse'."
)


# ---------------------------------------------------------------------------
# Validators (raise ValueError; the error is fed back into the retry prompt)
# ---------------------------------------------------------------------------


def validate_bible(obj: Any) -> None:
    """Validate a series bible object.

    Top-level keys ``world`` / ``rules`` / ``themes`` / ``characters`` must
    be present with the right types, and every character needs a non-empty
    ``name`` and a non-empty ``voice_description``. The hand-rolled
    :func:`validate_schema` cannot check nested per-item fields, hence this
    dedicated validator.
    """
    validate_schema(
        obj,
        {
            "world": {"type": str},
            "rules": {"type": (list, str)},
            "themes": {"type": (list, str)},
            "characters": {"type": list, "min_length": 1},
        },
    )
    for index, character in enumerate(obj["characters"]):
        if not isinstance(character, dict):
            raise ValueError(f"characters[{index}] must be an object")
        name = character.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"characters[{index}] missing non-empty name")
        voice = character.get("voice_description")
        if not isinstance(voice, str) or not voice.strip():
            raise ValueError(
                f"characters[{index}] missing non-empty voice_description"
            )


def validate_arc(obj: Any, num_books: int) -> None:
    """Validate an arc payload: ``{"books": [...]}`` with exactly *num_books* entries.

    Each entry must have non-empty string ``book`` / ``goal`` / ``climax`` /
    ``change``.
    """
    validate_schema(
        obj,
        {"books": {"type": list, "min_length": num_books, "max_length": num_books}},
    )
    for index, entry in enumerate(obj["books"]):
        if not isinstance(entry, dict):
            raise ValueError(f"books[{index}] must be an object")
        for key in ("book", "goal", "climax", "change"):
            value = entry.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"books[{index}] missing non-empty {key!r}")


def _is_valid_chapter_number(value: Any) -> bool:
    """True for chapter numbers: positive ints or non-empty digit strings."""
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return value >= 1
    if isinstance(value, str):
        return value.strip().isdigit()
    return False


def validate_outline(obj: Any, chapters_per_book: int) -> None:
    """Validate an outline payload: exactly *chapters_per_book* chapters.

    Each chapter needs a valid ``number``, non-empty ``title`` and
    ``summary``, and ``beats`` as a list of 3 to 5 non-empty strings.
    """
    validate_schema(
        obj,
        {
            "chapters": {
                "type": list,
                "min_length": chapters_per_book,
                "max_length": chapters_per_book,
            }
        },
    )
    for index, chapter in enumerate(obj["chapters"]):
        if not isinstance(chapter, dict):
            raise ValueError(f"chapters[{index}] must be an object")
        if not _is_valid_chapter_number(chapter.get("number")):
            raise ValueError(f"chapters[{index}] missing valid 'number'")
        for key in ("title", "summary"):
            value = chapter.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"chapters[{index}] missing non-empty {key!r}")
        beats = chapter.get("beats")
        if not isinstance(beats, list) or not 3 <= len(beats) <= 5:
            count = len(beats) if isinstance(beats, list) else 0
            raise ValueError(f"chapters[{index}] must have 3 to 5 beats, got {count}")
        for beat_index, beat in enumerate(beats):
            if not isinstance(beat, str) or not beat.strip():
                raise ValueError(
                    f"chapters[{index}].beats[{beat_index}] "
                    "must be a non-empty string"
                )


def validate_title(obj: Any) -> None:
    """Validate a book-title payload: ``{"title": <non-empty string, <= 80 chars>}``.

    The title is spoken aloud by the narrator, so it must be a short,
    clean string (the prompt forbids quotes and numbering).
    """
    validate_schema(
        obj,
        {"title": {"type": str, "min_length": 1, "max_length": 80}},
    )
    if not obj["title"].strip():
        raise ValueError("'title' must be a non-empty string")


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


class Planner:
    """Runs the planning steps (bible, arc, outlines) over a persistent state.

    *config*, *state* and *llm* are injectable so tests can point the
    planner at a temp output tree and a mocked LLM.
    """

    def __init__(self, config: Config, state: RunState, llm: LLMClient) -> None:
        self.config = config
        self.state = state
        self.llm = llm

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _read_artifact(self, phase: str, book: int, chapter: int, step: str) -> Any:
        """Load an existing JSON artifact (used by the is_done guards)."""
        path = self.state.step_path(phase, book, chapter, step)
        return json.loads(path.read_text(encoding="utf-8"))

    def _finish_step(
        self, phase: str, book: int, chapter: int, step: str, payload: Any
    ) -> None:
        """Atomically write *payload* to the step's canonical path and mark it done."""
        write_json(self.state.step_path(phase, book, chapter, step), payload)
        self.state.mark_done(phase, book, chapter, step)

    def _load_bible(self) -> Optional[Dict[str, Any]]:
        """Best-effort read of a saved bible (context for outline prompts).

        Returns ``None`` when no bible artifact exists yet (e.g. an outline
        generated before the bible step ran).
        """
        path = self.state.step_path("plan", 0, 0, "bible")
        if not path.is_file():
            return None
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

    def _series_context(self) -> str:
        """The premise/genre/tone/audience/pov block shared by all prompts."""
        cfg = self.config
        return (
            f"Premise: {cfg.premise}\n"
            f"Genre: {cfg.genre}\n"
            f"Tone: {cfg.tone}\n"
            f"Audience: {cfg.audience}\n"
            f"Point of view: {cfg.pov}"
        )

    # ------------------------------------------------------------------
    # Step 1: series bible
    # ------------------------------------------------------------------

    def series_bible(self) -> Dict[str, Any]:
        """Create (or re-read) the series bible.

        Returns the bible dict. On a fresh run it is generated via
        ``complete_json`` (validated by :func:`validate_bible`) and saved to
        ``output/series/bible.json``; if the step is already done the saved
        artifact is returned without any LLM call.
        """
        if self.state.is_done("plan", 0, 0, "bible"):
            return self._read_artifact("plan", 0, 0, "bible")

        prompt = (
            "Write the series bible for a new book series.\n\n"
            + self._series_context()
            + """

Respond with a JSON object with EXACTLY these top-level keys:
- "world": a string describing the setting in concrete terms (place, era, what makes it work, its limits).
- "rules": a list of strings - the hard rules of the world (what is possible, what is impossible, what it costs).
- "themes": a list of strings - the recurring themes of the series.
- "characters": a list of character objects for the main cast (at least one character). Each character object MUST have:
  - "name": the character's name (non-empty string)
  - "role": their role in the story (protagonist, antagonist, mentor, ...)
  - "voice_description": a non-empty string describing this character's recognizable vocal identity (gender presentation, pitch, timbre, accent, diction, and rhythm), plus how their voice changes with emotion. Give concrete delivery cues for several emotions such as excitement, anger, fear, sadness, and sarcasm (for example pitch, pace, volume, and vocal texture). Make the character sound emotionally engaged rather than flat while keeping the same recognizable voice. This description will guide Qwen3-TTS voice design.
If the premise includes a game, system, or other entity that speaks or sends messages, include that entity as a named character with its own role and voice_description so its dialogue can use a distinct voice.
Extra keys per character (age, appearance, wants, fears, arc) are allowed."""
        )

        bible = self.llm.complete_json(
            prompt, system=_PLANNER_SYSTEM, schema_validator=validate_bible
        )
        self._finish_step("plan", 0, 0, "bible", bible)
        return bible

    # ------------------------------------------------------------------
    # Step 2: multi-book arc
    # ------------------------------------------------------------------

    def series_arc(self, bible: Dict[str, Any]) -> List[Dict[str, str]]:
        """Create (or re-read) the multi-book arc.

        The LLM is asked for ``{"books": [...]}`` because ``complete_json``
        only returns JSON objects; the saved artifact
        ``output/series/arc.json`` is the inner list of
        ``{book, goal, climax, change}`` entries (one paragraph each,
        exactly ``config.num_books`` of them), which is also what this
        method returns.
        """
        if self.state.is_done("plan", 0, 0, "arc"):
            return self._read_artifact("plan", 0, 0, "arc")

        num_books = self.config.num_books
        prompt = (
            f"Plan the multi-book arc for a series of {num_books} books.\n\n"
            + self._series_context()
            + f"""

Series bible (stay consistent with it):
{json.dumps(bible, indent=2, ensure_ascii=False)}

Respond with a JSON object:
{{"books": [one entry per book, exactly {num_books} entries]}}
Each entry is a JSON object with:
- "book": the book number as a string (e.g. "1")
- "goal": one paragraph - what the protagonist must achieve in this book
- "climax": one paragraph - the single climactic confrontation of the book
- "change": one paragraph - what permanently changes by the end of the book (character, world or stakes)
The books must build on each other: each book's change sets up the next book's goal."""
        )

        payload = self.llm.complete_json(
            prompt,
            system=_PLANNER_SYSTEM,
            schema_validator=lambda obj: validate_arc(obj, num_books),
        )
        books = payload["books"]
        self._finish_step("plan", 0, 0, "arc", books)
        return books

    # ------------------------------------------------------------------
    # Step 3: per-book outline
    # ------------------------------------------------------------------

    def book_outline(
        self,
        book_num: int,
        arc_entry: Dict[str, str],
        prior_book_summary: Optional[str] = None,
        final_ledger: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create (or re-read) the outline for book *book_num*.

        *prior_book_summary* (the previous book's summary) and
        *final_ledger* (locked continuity facts) are embedded in the prompt
        when provided, so books 2+ stay consistent with what came before.
        Returns the outline dict ``{chapters: [...]}``.
        """
        if self.state.is_done("plan", book_num, 0, "outline"):
            return self._read_artifact("plan", book_num, 0, "outline")

        chapters_per_book = self.config.chapters_per_book
        prompt = (
            f"Write the chapter outline for book {book_num} of {self.config.num_books}.\n\n"
            + self._series_context()
            + f"""

Arc entry for this book:
Goal: {arc_entry.get('goal', '')}
Climax: {arc_entry.get('climax', '')}
Change: {arc_entry.get('change', '')}
"""
        )
        bible = self._load_bible()
        if bible is not None:
            prompt += (
                "\nSeries bible (keep characters and world consistent):\n"
                + json.dumps(bible, indent=2, ensure_ascii=False)
            )
        if prior_book_summary:
            prompt += (
                "\nPrevious book summary (this book must continue from exactly here):\n"
                + prior_book_summary
            )
        if final_ledger:
            prompt += (
                "\nFinal ledger (continuity facts locked in from earlier books - "
                "do not contradict them):\n"
                + json.dumps(final_ledger, indent=2, ensure_ascii=False)
            )
        prompt += f"""

Respond with a JSON object:
{{"chapters": [exactly {chapters_per_book} chapter objects]}}
Each chapter object MUST have:
- "number": the chapter number (integer, starting at 1)
- "title": a short chapter title
- "summary": one paragraph of what happens in the chapter
- "beats": 3 to 5 concrete, specific beats for the chapter. Each beat says who does what, where, and what goes wrong or changes; every beat is a scene-level action with a consequence. No vague filler like "tensions rise"."""

        # A 24-chapter outline needs ~4.5k tokens; the default 2048 cap
        # truncates the response mid-JSON. 6144 fits the model's 8192-token
        # context next to the ~1.7k-token prompt, with headroom for the
        # retry-feedback prompt.
        outline = self.llm.complete_json(
            prompt,
            system=_PLANNER_SYSTEM,
            schema_validator=lambda obj: validate_outline(obj, chapters_per_book),
            max_tokens=6144,
        )
        self._finish_step("plan", book_num, 0, "outline", outline)
        return outline

    # ------------------------------------------------------------------
    # Step 4: per-book spoken title
    # ------------------------------------------------------------------

    def book_title(
        self,
        book_num: int,
        arc_entry: Dict[str, str],
        prior_book_summary: Optional[str] = None,
    ) -> str:
        """Create (or re-read) the spoken title for book *book_num*.

        The title is a short, clean string the narrator speaks at the start
        of the book (e.g. "The Ember Gate"), not a heading: no quotes, no
        numbering like "Book 2". *prior_book_summary* (the previous book's
        summary) is embedded in the prompt when provided, so sequels stay
        consistent with what came before. Returns the title string.
        """
        if self.state.is_done("plan", book_num, 0, "title"):
            return self._read_artifact("plan", book_num, 0, "title")["title"]

        prompt = (
            f"Choose the spoken title for book {book_num} of {self.config.num_books}.\n\n"
            + self._series_context()
            + f"""

Arc entry for this book:
Goal: {arc_entry.get('goal', '')}
Climax: {arc_entry.get('climax', '')}
Change: {arc_entry.get('change', '')}
"""
        )
        if prior_book_summary:
            prompt += (
                "\nPrevious book summary (this book continues from exactly here):\n"
                + prior_book_summary
            )
        prompt += """

Respond with a JSON object:
{"title": "the book's spoken title"}
The title must be:
- a short, natural-sounding title (at most about 8 words)
- plain text with no quotation marks around it
- free of numbering or labels (never "Book 2" or "Part Two")
It will be spoken aloud by the narrator, so it must sound good out loud."""

        payload = self.llm.complete_json(
            prompt,
            system=_PLANNER_SYSTEM,
            schema_validator=validate_title,
        )
        title = payload["title"]
        self._finish_step("plan", book_num, 0, "title", {"title": title})
        return title
