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

Adaptive planning (config ``book_length``) replaces step 3 with:

- :meth:`Planner.book_plan` -> ``book_XX/book_plan.json``: synopsis, act
  structure, reveals and subplots.
- :meth:`Planner.adaptive_outline` -> ``book_XX/outline_draft.json`` then
  ``book_XX/outline.json``: the planner picks the chapter count
  (``chapters.min..max``) and each chapter's purpose, type, length and end
  hook; an editor critique and a revision follow when
  ``planning.outline_review`` is on; lengths are fitted to the book's word
  budget in code (:func:`normalize_targets`).

Planning prompts use :func:`compact_bible` (no TTS voice text) to keep
them small.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from storyai.config import Config
from storyai.budget import ledger_text
from storyai.llm import LLMClient, LLMError, validate_schema
from storyai.progress import log_event
from storyai import metrics as prose_metrics
from storyai.state import RunState, atomic_write, write_json

#: Length range for the generated narration voice sample, in words.
VOICE_SAMPLE_WORDS = (150, 250)

__all__ = [
    "Planner",
    "validate_bible",
    "validate_arc",
    "validate_outline",
    "validate_title",
    "validate_book_plan",
    "validate_adaptive_outline",
    "normalize_targets",
    "compact_cast",
    "compact_bible",
    "CHAPTER_TYPES",
]

#: Chapter types the adaptive outline may use (varied pacing).
CHAPTER_TYPES = (
    "action", "discovery", "setup", "breather", "reveal", "twist",
    "climax", "aftermath",
)

#: System prompt shared by all planning calls.
#: Characters of earlier books' continuity facts shown to the book planner
#: (the newest facts per list; the stored ledger keeps everything).
_CONTINUITY_CHARS = 9000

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
        for key in ("reveals", "withheld"):
            value = entry.get(key)
            if value is not None and not isinstance(value, (str, list)):
                raise ValueError(f"books[{index}].{key} must be a list of strings")
        setups = entry.get("setups")
        if setups is not None:
            if not isinstance(setups, list):
                raise ValueError(f"books[{index}].setups must be a list")
            for number, setup in enumerate(setups):
                if isinstance(setup, str) and setup.strip():
                    continue
                if not isinstance(setup, dict) or not str(setup.get("setup", "")).strip():
                    raise ValueError(
                        f"books[{index}].setups[{number}] must be an object with a non-empty 'setup'"
                    )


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


def _text(value: Any, limit: int = 220) -> str:
    """Flatten a bible field to one short line."""
    if isinstance(value, list):
        value = "; ".join(str(item) for item in value)
    elif isinstance(value, dict):
        value = "; ".join(f"{k}: {v}" for k, v in value.items())
    text = " ".join(str(value).split()) if value is not None else ""
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def compact_cast(bible: Optional[Dict[str, Any]]) -> str:
    """One short line per character for planning prompts (no TTS voice text)."""
    characters = bible.get("characters", []) if isinstance(bible, dict) else []
    lines = []
    for character in characters if isinstance(characters, list) else []:
        if not isinstance(character, dict) or not character.get("name"):
            continue
        parts = [f"{character['name']} ({character.get('role', 'character')})"]
        for key in ("personality", "wants", "want", "fears", "arc"):
            if character.get(key):
                parts.append(f"{key}: {_text(character[key], 140)}")
        lines.append("- " + "; ".join(parts))
    return "\n".join(lines) if lines else "- (no characters yet)"


def compact_bible(bible: Optional[Dict[str, Any]]) -> str:
    """World, rules, themes and a compact cast: the bible without voice text."""
    if not isinstance(bible, dict):
        return "(no series bible yet)"
    return (
        f"World: {_text(bible.get('world', ''), 600)}\n"
        f"Rules: {_text(bible.get('rules', ''), 600)}\n"
        f"Themes: {_text(bible.get('themes', ''), 300)}\n"
        f"Cast:\n{compact_cast(bible)}"
    )


def validate_book_plan(obj: Any) -> None:
    """``{synopsis, acts: [{name, summary}...] (3+), reveals?: [...]}``."""
    validate_schema(obj, {"synopsis": {"type": str, "min_length": 1}, "acts": {"type": list, "min_length": 3}})
    if not obj["synopsis"].strip():
        raise ValueError("'synopsis' must be a non-empty string")
    for index, act in enumerate(obj["acts"]):
        if not isinstance(act, dict):
            raise ValueError(f"acts[{index}] must be an object")
        for key in ("name", "summary"):
            if not isinstance(act.get(key), str) or not act[key].strip():
                raise ValueError(f"acts[{index}] missing non-empty {key!r}")
    for key in ("reveals", "subplots"):
        value = obj.get(key)
        if value is not None and not isinstance(value, list):
            raise ValueError(f"{key!r} must be a list of strings")


def validate_adaptive_outline(obj: Any, min_chapters: int, max_chapters: int) -> None:
    """Adaptive outline: ``min..max`` chapters, each with a purpose and target."""
    validate_schema(
        obj,
        {"chapters": {"type": list, "min_length": min_chapters, "max_length": max_chapters}},
    )
    for index, chapter in enumerate(obj["chapters"]):
        if not isinstance(chapter, dict):
            raise ValueError(f"chapters[{index}] must be an object")
        for key in ("title", "summary", "purpose", "end_hook"):
            value = chapter.get(key)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"chapters[{index}] missing non-empty {key!r}")
        kind = chapter.get("type")
        if not isinstance(kind, str) or kind.strip().lower() not in CHAPTER_TYPES:
            raise ValueError(
                f"chapters[{index}].type must be one of: {', '.join(CHAPTER_TYPES)}"
            )
        words = chapter.get("target_words")
        if isinstance(words, str) and words.strip().isdigit():
            words = int(words.strip())
        if not isinstance(words, int) or isinstance(words, bool) or words <= 0:
            raise ValueError(f"chapters[{index}].target_words must be a positive integer")


def normalize_targets(targets: List[int], total: int, low: int, high: int) -> List[int]:
    """Scale *targets* to sum to about *total*, each kept within ``low..high``.

    Proportions between chapters are kept where the limits allow; results
    are rounded to the nearest 50 words.
    """
    if not targets:
        return []
    values = [float(min(high, max(low, t))) for t in targets]
    for _ in range(20):
        current = sum(values)
        if current <= 0:
            break
        free = [i for i, v in enumerate(values) if low < v < high] or list(range(len(values)))
        gap = total - current
        if abs(gap) < 1:
            break
        free_sum = sum(values[i] for i in free) or 1.0
        for i in free:
            values[i] = min(high, max(low, values[i] + gap * values[i] / free_sum))
    return [int(min(high, max(low, round(v / 50) * 50))) for v in values]


def rebalance_targets(
    planned: List[int], written: int, total: int, low: int, high: int, tolerance: float
) -> List[int]:
    """Targets for the chapters still to write, given *written* words so far.

    *planned* holds the outline targets of the remaining chapters. Targets
    only ever shrink: once ``written + sum(planned)`` runs more than
    *tolerance* over the book budget *total*, the remaining targets are
    scaled down (proportions kept, none below *low*) to what is left of
    the budget. A book running short is left alone, because chapters may
    end under target and raising later targets would invite padding.
    """
    planned = [int(t) for t in planned]
    if not planned or total <= 0:
        return planned
    if written + sum(planned) <= total * (1 + tolerance):
        return planned
    scaled = normalize_targets(planned, max(0, total - written), low, high)
    return [min(old, new) for old, new in zip(planned, scaled)]


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


class Planner:
    """Runs the planning steps (bible, arc, outlines) over a persistent state.

    *config*, *state* and *llm* are injectable so tests can point the
    planner at a temp output tree and a mocked LLM.
    """

    def __init__(
        self, config: Config, state: RunState, llm: LLMClient, review_llm: Any = None
    ) -> None:
        self.config = config
        self.state = state
        self.llm = llm
        #: Critiques the outline (the reviewer model when one is configured).
        self.review_llm = review_llm if review_llm is not None else llm

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _plan_sampling(self) -> Dict[str, float]:
        """Sampling for creative planning calls (``sampling.plan``)."""
        return {"temperature": self.config.plan_temperature, "min_p": self.config.plan_min_p}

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
Also give each character, where it fits:
  - "aliases": a list of other names, nicknames or short forms the story uses for them (for example a first name alone)
  - "personality": 2-3 concrete traits and how they show in behaviour
  - "speech_style": how they talk on the page (word choice, sentence length, verbal habits), separate from the audio voice
  - "want": what they are after in the story (a concrete goal)
  - "need": what they actually need, which they may not see (the lesson or change behind their arc)
  - "secret": something they hide from the others, if anything
  - "relationships": a short object mapping other characters' names to how this character sees them
  - "fears", "arc", "age", "appearance"
Include enough supporting characters (allies, rivals, a face for the antagonist side) for scenes to have someone to talk to and clash with."""
        )

        bible = self.llm.complete_json(
            prompt, system=_PLANNER_SYSTEM, schema_validator=validate_bible,
            **self._plan_sampling(),
        )
        self._finish_step("plan", 0, 0, "bible", bible)
        return bible

    # ------------------------------------------------------------------
    # Step 1b: narration voice sample
    # ------------------------------------------------------------------

    def voice_sample(self, bible: Dict[str, Any]) -> str:
        """Create (or re-read) the narration voice sample for every scene prompt.

        A config ``voice_sample`` text is used as is, and ``off`` turns the
        sample off; otherwise a 150-250 word sample is written once per
        series from the POV, tone and the narrator's bible card and saved to
        ``series/voice_sample.md``. It shows an everyday moment outside the
        plot, so only the voice carries over. Each attempt is measured with
        the same checks as a scene (banned phrases, filter words, similes,
        thought runs, some dialogue); failures are fed back for up to two
        retries and the attempt with the fewest problems is kept.
        """
        configured = self.config.voice_sample
        if configured == "off":
            return ""
        if configured:
            return configured
        if self.state.is_done("plan", 0, 0, "voice_sample"):
            path = self.state.step_path("plan", 0, 0, "voice_sample")
            return path.read_text(encoding="utf-8").strip()

        narrator = _narrator_card(bible)
        low, high = VOICE_SAMPLE_WORDS
        base_prompt = (
            f"Write a short sample of this series' narration voice: {low}-{high} words.\n\n"
            + self._series_context()
            + f"\nTense: {self.config.tense}\n"
            + (f"\nNarrator:\n{narrator}\n" if narrator else "")
            + """
Rules:
- Show an ordinary small moment that is NOT part of the plot: no events, places or other characters from the story, so it shows only HOW the story sounds.
- Follow the point of view, tense and tone exactly, including every writing-style rule in the tone.
- Include two or three short spoken lines in double quotes, traded with one other unnamed person.
- Keep thoughts short: one line at most, then something happens or someone speaks.
- No filter phrases (I felt, I saw, I realized, I could see) and at most one comparison with "like".
- Plain text only: no title, no heading, no notes before or after."""
        )
        best: Optional[tuple[int, str]] = None
        problems: List[str] = []
        for _attempt in range(3):
            prompt = base_prompt
            if problems and best is not None:
                prompt += (
                    "\n\nYour last sample had these problems; write a new one without them:\n- "
                    + "\n- ".join(problems)
                )
            text = self.llm.complete(
                prompt,
                system=_PLANNER_SYSTEM,
                max_tokens=900,
                temperature=self.config.plan_temperature,
                min_p=self.config.plan_min_p,
            )
            text = _clean_sample(text)
            problems = self._voice_sample_problems(text)
            if best is None or len(problems) < best[0]:
                best = (len(problems), text)
            if not problems:
                break
        sample = best[1] if best else ""
        if sample:
            atomic_write(self.state.step_path("plan", 0, 0, "voice_sample"), sample + "\n")
            self.state.mark_done("plan", 0, 0, "voice_sample")
        return sample

    def _voice_sample_problems(self, text: str) -> List[str]:
        """Measurable problems in a generated voice sample (empty = fine)."""
        cfg = self.config
        low, high = VOICE_SAMPLE_WORDS
        patterns = prose_metrics.review_patterns(cfg)
        measured = prose_metrics.measure_text("sample", text, cfg.avoid_phrases, patterns)
        problems: List[str] = []
        if not low * 0.7 <= measured.words <= high * 1.3:
            problems.append(f"it is {measured.words} words; write {low}-{high}")
        if measured.dialogue_words == 0:
            problems.append("it has no spoken lines in double quotes")
        if measured.avoid_hits:
            problems.append("it uses banned phrases: " + ", ".join(sorted(measured.avoid_hits)))
        for name, _pattern, limit in patterns:
            if measured.per_1k(measured.pattern_hits.get(name, 0)) > limit:
                problems.append(f"too many '{name}' matches (limit {limit:g} per 1000 words)")
        if prose_metrics.thought_runs(measured.narration_stretches, cfg.thought_run_max):
            problems.append("it has a long run of thoughts with no action or speech")
        return problems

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
{{"series_title": "...", "books": [one entry per book, exactly {num_books} entries]}}
"series_title": a short, memorable name for the whole series (at most about 5 words, no quotation marks, no numbering).
Each entry is a JSON object with:
- "book": the book number as a string (e.g. "1")
- "goal": one paragraph - what the protagonist must achieve in this book
- "climax": one paragraph - the single climactic confrontation of the book
- "change": one paragraph - what permanently changes by the end of the book (character, world or stakes)
- "reveals": a list of 2-5 concrete clues or answers the reader learns in this book
- "withheld": a list of 1-3 questions this book deliberately leaves open for later books
- "setups": a list of 0-3 set-ups planted in this book that pay off in a LATER book: {{"setup": "what is planted (an object, a promise, a hint)", "payoff": "how it pays off", "pays_off_in": <later book number>}}. The last book plants none.
The books must build on each other: each book's change sets up the next book's goal. Every set-up must pay off by the last book."""
        )

        payload = self.llm.complete_json(
            prompt,
            system=_PLANNER_SYSTEM,
            schema_validator=lambda obj: validate_arc(obj, num_books),
            **self._plan_sampling(),
        )
        books = payload["books"]
        name = payload.get("series_title")
        if isinstance(name, str) and name.strip():
            write_json(self.state.step_path("plan", 0, 0, "series"), {"title": _clean_title(name)})
        self._finish_step("plan", 0, 0, "arc", books)
        return books

    def series_name(self, first_book_title: str = "") -> str:
        """The series' name: the config's ``series_title``, else the one the
        arc step chose, else the first book's title."""
        if self.config.series_title:
            return self.config.series_title
        path = self.state.step_path("plan", 0, 0, "series")
        if path.is_file():
            try:
                title = json.loads(path.read_text(encoding="utf-8")).get("title")
                if isinstance(title, str) and title.strip():
                    return title.strip()
            except (OSError, json.JSONDecodeError):
                pass
        return first_book_title or "Series"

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
                + ledger_text(final_ledger, _CONTINUITY_CHARS)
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
            **self._plan_sampling(),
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
{"title": "the book's spoken title", "cover_art": "...", "blurb": "..."}
The title must be:
- a short, natural-sounding title (at most about 8 words)
- plain text with no quotation marks around it
- free of numbering or labels (never "Book 2" or "Part Two")
It will be spoken aloud by the narrator, so it must sound good out loud.
"cover_art": 2-3 sentences describing a striking cover illustration for this book: one clear central subject from the story (the protagonist in a key moment, an object or a place), the setting, the mood, the lighting and a colour palette. Describe only what is seen; no text, letters, logos or real people.
"blurb": a 2-4 sentence back-cover description that hooks a listener, in the series' tone, without revealing how the book ends."""

        payload = self.llm.complete_json(
            prompt,
            system=_PLANNER_SYSTEM,
            schema_validator=validate_title,
            **self._plan_sampling(),
        )
        title = payload["title"]
        record = {"title": title}
        art = payload.get("cover_art")
        if isinstance(art, str) and art.strip():
            record["cover_art"] = " ".join(art.split())[:1200]
        blurb = payload.get("blurb")
        if isinstance(blurb, str) and blurb.strip():
            record["blurb"] = " ".join(blurb.split())[:2000]
        self._finish_step("plan", book_num, 0, "title", record)
        return title

    # ------------------------------------------------------------------
    # Adaptive planning (config ``book_length``)
    # ------------------------------------------------------------------

    def _arc_block(self, arc_entry: Dict[str, Any], book_num: Optional[int] = None) -> str:
        lines = [
            f"Goal: {arc_entry.get('goal', '')}",
            f"Climax: {arc_entry.get('climax', '')}",
            f"Change: {arc_entry.get('change', '')}",
        ]
        for key, label in (("reveals", "Reveal in this book"), ("withheld", "Keep open for later")):
            value = arc_entry.get(key)
            if value:
                lines.append(f"{label}: {_text(value, 600)}")
        planted = [_setup_text(s) for s in arc_entry.get("setups") or [] if _setup_text(s)]
        if planted:
            lines.append("Plant in this book (pays off later): " + "; ".join(planted))
        if book_num is not None:
            due = self._payoffs_due(book_num)
            if due:
                lines.append("Pay off in this book (planted earlier): " + "; ".join(due))
            if book_num == self.config.num_books:
                lines.append("This is the last book: every open set-up and question must be resolved.")
        return "\n".join(lines)

    def _payoffs_due(self, book_num: int) -> List[str]:
        """Set-ups from earlier books' arc entries that pay off in *book_num*."""
        if not self.state.is_done("plan", 0, 0, "arc"):
            return []
        try:
            arc = self._read_artifact("plan", 0, 0, "arc")
        except (OSError, json.JSONDecodeError):
            return []
        due = []
        for index, entry in enumerate(arc if isinstance(arc, list) else [], start=1):
            if index >= book_num or not isinstance(entry, dict):
                continue
            for setup in entry.get("setups") or []:
                if not isinstance(setup, dict):
                    continue
                target = setup.get("pays_off_in")
                try:
                    target = int(target)
                except (TypeError, ValueError):
                    target = self.config.num_books  # unspecified: by the end
                if target == book_num:
                    due.append(_setup_text(setup, with_payoff=True) + f" (planted in book {index})")
        return due

    def _continuity_block(
        self,
        prior_book_summary: Optional[str],
        final_ledger: Optional[Dict[str, Any]],
    ) -> str:
        text = ""
        if prior_book_summary:
            text += (
                "\nPrevious book summary (this book continues from exactly here):\n"
                + prior_book_summary
            )
        if final_ledger:
            text += (
                "\nContinuity facts from earlier books (do not contradict them):\n"
                + ledger_text(final_ledger, _CONTINUITY_CHARS)
            )
        return text

    def book_plan(
        self,
        book_num: int,
        arc_entry: Dict[str, Any],
        prior_book_summary: Optional[str] = None,
        final_ledger: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create (or re-read) the book's synopsis and act structure.

        Saved to ``book_XX/book_plan.json`` as ``{synopsis, acts: [{name,
        summary}], reveals, subplots}``. It feeds the adaptive outline.
        """
        if self.state.is_done("plan", book_num, 0, "book_plan"):
            return self._read_artifact("plan", book_num, 0, "book_plan")
        target = self.config.target_words_for_book(book_num)
        prompt = (
            f"Plan book {book_num} of {self.config.num_books} (about {target:,} words).\n\n"
            + self._series_context()
            + "\n\nSeries bible:\n"
            + compact_bible(self._load_bible())
            + "\n\nArc for this book:\n"
            + self._arc_block(arc_entry, book_num)
            + self._continuity_block(prior_book_summary, final_ledger)
            + """

Respond with a JSON object:
{"synopsis": "...", "acts": [...], "reveals": [...], "subplots": [...]}
- "synopsis": 250-400 words telling the whole book from start to end, built on cause and effect ("because... so..."), not "and then".
- "acts": the book's structure in order, at least these: Hook, Inciting incident, First turning point, Midpoint, Dark moment, Climax, Resolution. Each act is {"name": "...", "summary": "2-3 concrete sentences: who does what, what goes wrong, what changes"}.
- "reveals": the clues or answers revealed in this book and roughly where (for example "Midpoint: the admins are watching Daniel's feed").
- "setups": where each set-up the arc lists for this book is planted, and where each payoff due in this book lands (empty list if none).
- "subplots": 1-3 short subplots (a relationship, a rivalry, a running problem) that weave through the book."""
        )
        plan = self.llm.complete_json(
            prompt, system=_PLANNER_SYSTEM, schema_validator=validate_book_plan, max_tokens=3072,
            **self._plan_sampling(),
        )
        self._finish_step("plan", book_num, 0, "book_plan", plan)
        return plan

    def _outline_rules(self, book_num: int) -> str:
        cfg = self.config
        target = cfg.target_words_for_book(book_num)
        fewest, most = cfg.chapter_count_range(book_num)
        return f"""
Respond with a JSON object:
{{"chapters": [one object per chapter]}}
Book length: about {target:,} words in total. Choose the number of chapters yourself, between {fewest} and {most}, to fit the story.
Each chapter object MUST have:
- "number": the chapter number (integer, starting at 1)
- "title": a short chapter title
- "summary": one paragraph: who does what, what goes wrong, what changes by the end
- "purpose": one sentence: what this chapter does for the book (the turn, reveal or change it delivers)
- "type": one of {", ".join(CHAPTER_TYPES)}
- "target_words": this chapter's length, between {cfg.chapter_words_min} and {cfg.chapter_words_max} words. Fights and chases are short and punchy; set pieces and reveals can run longer; breathers are short. Lengths should vary.
- "end_hook": one sentence: the question, threat or turn the chapter ends on
Rules: every chapter must change something; connect chapters by cause and effect; vary chapter types (never three of the same type in a row); never repeat an earlier chapter's situation or joke; place the reveals where the plan says."""

    def _outline_validator(self, book_num: int):
        """Outline check: fields, plus a chapter count that can fit the budget.

        The count range comes from ``book_length.tolerance``
        (:meth:`Config.chapter_count_range`); an outline outside it is
        rejected, so the LLM call retries with the error in context.
        """
        fewest, most = self.config.chapter_count_range(book_num)
        return lambda obj: validate_adaptive_outline(obj, fewest, most)

    def _finalize_outline(self, book_num: int, outline: Dict[str, Any]) -> Dict[str, Any]:
        """Renumber chapters, normalise types and fit targets to the book budget."""
        cfg = self.config
        chapters = []
        for number, chapter in enumerate(outline["chapters"], start=1):
            chapter = dict(chapter)
            chapter["number"] = number
            chapter["type"] = chapter["type"].strip().lower()
            words = chapter["target_words"]
            chapter["target_words"] = int(words) if not isinstance(words, int) else words
            chapters.append(chapter)
        targets = normalize_targets(
            [c["target_words"] for c in chapters],
            cfg.target_words_for_book(book_num),
            cfg.chapter_words_min,
            cfg.chapter_words_max,
        )
        for chapter, words in zip(chapters, targets):
            chapter["target_words"] = words
        result = dict(outline)
        result["chapters"] = chapters
        return result

    def adaptive_outline(
        self,
        book_num: int,
        arc_entry: Dict[str, Any],
        book_plan: Dict[str, Any],
        prior_book_summary: Optional[str] = None,
        final_ledger: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create (or re-read) the adaptive outline for *book_num*.

        Two resumable sub-steps: the draft (``outline_draft.json``), then,
        when ``planning.outline_review`` is on, a critique of the draft and
        a revision that fixes what the critique found (``outline.json``).
        Chapter targets are fitted to the book's word budget in code.
        """
        if self.state.is_done("plan", book_num, 0, "outline"):
            return self._read_artifact("plan", book_num, 0, "outline")

        context = (
            self._series_context()
            + "\n\nSeries bible:\n"
            + compact_bible(self._load_bible())
            + "\n\nArc for this book:\n"
            + self._arc_block(arc_entry, book_num)
            + "\n\nBook plan:\n"
            + json.dumps(book_plan, ensure_ascii=False)
            + self._continuity_block(prior_book_summary, final_ledger)
        )

        if self.state.is_done("plan", book_num, 0, "outline_draft"):
            draft = self._read_artifact("plan", book_num, 0, "outline_draft")
        else:
            prompt = (
                f"Write the chapter outline for book {book_num} of {self.config.num_books}.\n\n"
                + context
                + "\n"
                + self._outline_rules(book_num)
            )
            draft = self.llm.complete_json(
                prompt,
                system=_PLANNER_SYSTEM,
                schema_validator=self._outline_validator(book_num),
                max_tokens=6144,
                **self._plan_sampling(),
            )
            draft = self._finalize_outline(book_num, draft)
            self._finish_step("plan", book_num, 0, "outline_draft", draft)

        outline = draft
        if self.config.outline_review:
            critique_prompt = (
                f"Review this chapter outline for book {book_num} like a demanding editor.\n\n"
                + context
                + "\n\nOutline to review:\n"
                + json.dumps({"chapters": draft["chapters"]}, ensure_ascii=False)
                + """

Respond with a JSON object: {"issues": ["...", ...]}
List at most 8 concrete problems, each naming the chapter numbers involved, for example:
- a chapter where nothing changes, or that repeats an earlier chapter's situation or joke
- weak cause and effect between chapters
- three or more chapters of the same type in a row, or chapter lengths that don't fit their content
- a reveal from the plan that is missing or misplaced; a subplot that disappears
- a set-up the arc says to plant or pay off in this book that never happens
- an ending (climax, resolution) that is rushed or unearned
Return {"issues": []} if the outline is already strong."""
            )
            try:
                critique = self.review_llm.complete_json(
                    critique_prompt,
                    system=_PLANNER_SYSTEM,
                    schema_validator=_validate_issues,
                    max_tokens=1536,
                    temperature=self.config.json_temperature,
                )
            except LLMError as exc:
                # The review only improves the draft; the draft is usable as is.
                log_event(self.state.root, "fallback",
                          f"outline review skipped: {exc}"[:200], book_num)
                critique = {"issues": []}
            issues = [i.strip() for i in critique["issues"] if isinstance(i, str) and i.strip()]
            if issues:
                revise_prompt = (
                    f"Revise the chapter outline for book {book_num} of {self.config.num_books}.\n\n"
                    + context
                    + "\n\nCurrent outline:\n"
                    + json.dumps(
                        {"chapters": [
                            {k: c.get(k) for k in ("number", "title", "type", "target_words", "summary")}
                            for c in draft["chapters"]
                        ]},
                        ensure_ascii=False,
                    )
                    + "\n\nFix every one of these problems an editor found:\n- "
                    + "\n- ".join(issues[:8])
                    + "\nKeep what already works. You may add, merge, split or reorder chapters.\n"
                    + self._outline_rules(book_num)
                )
                try:
                    revised = self.llm.complete_json(
                        revise_prompt,
                        system=_PLANNER_SYSTEM,
                        schema_validator=self._outline_validator(book_num),
                        max_tokens=6144,
                        **self._plan_sampling(),
                    )
                except LLMError as exc:
                    log_event(self.state.root, "fallback",
                              f"outline revision failed, keeping the draft: {exc}"[:200], book_num)
                else:
                    outline = self._finalize_outline(book_num, revised)
                    outline["review_issues"] = issues[:8]
        self._finish_step("plan", book_num, 0, "outline", outline)
        return outline


def _narrator_card(bible: Optional[Dict[str, Any]]) -> str:
    """A short card for the protagonist (the narrator in first person)."""
    characters = bible.get("characters", []) if isinstance(bible, dict) else []
    characters = [c for c in characters if isinstance(c, dict) and c.get("name")]
    if not characters:
        return ""
    narrator = next(
        (c for c in characters if "protagonist" in str(c.get("role", "")).casefold()),
        characters[0],
    )
    lines = [str(narrator["name"])]
    for key, label in (("personality", "Personality"), ("speech_style", "Talks like"),
                       ("want", "Wants"), ("wants", "Wants")):
        value = narrator.get(key)
        if value:
            lines.append(f"{label}: {_text(value, 300)}")
    return "\n".join(lines)


def _clean_sample(text: Any) -> str:
    """Strip code fences, a leading title line and surrounding whitespace."""
    text = str(text or "").strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1].strip()
    lines = text.splitlines()
    if lines and (lines[0].startswith("#") or lines[0].rstrip(":").lower().endswith("sample")):
        text = "\n".join(lines[1:]).strip()
    return text


def _clean_title(text: str) -> str:
    """A title without surrounding quotes or extra spaces."""
    return " ".join(str(text).split()).strip("\"'“” ")[:80]


def _setup_text(setup: Any, with_payoff: bool = False) -> str:
    """One line for an arc set-up (a string or ``{setup, payoff, pays_off_in}``)."""
    if isinstance(setup, str):
        return setup.strip()
    if not isinstance(setup, dict):
        return ""
    text = str(setup.get("setup", "")).strip()
    payoff = str(setup.get("payoff", "")).strip()
    if with_payoff and payoff:
        return f"{text} -> {payoff}"
    target = setup.get("pays_off_in")
    return f"{text} (pays off in book {target})" if text and target else text


def _validate_issues(obj: Any) -> None:
    validate_schema(obj, {"issues": {"type": list}})
