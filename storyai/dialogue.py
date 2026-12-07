"""Dialogue tagging: speaker-tagged TTS scripts for finished chapters.

Turns a finished chapter's text into
``output/book_XX/scripts/chapter_NN.script.json`` — an ordered list of
segments, each tagged with a speaker so the TTS step can pick the right
voice. The step runs in the **writing phase** (the LLM is loaded at that
point) and is guarded by ``state.is_done("dialogue", book, chapter,
"script")``, so a rerun re-reads the saved script instead of calling the
LLM again.

Splitting (:func:`split_quotes`)
--------------------------------
A pure, LLM-free quote parser. It returns the chapter as an ordered list
of segments, each ``{"kind": "narration" | "dialogue", "text", "index"}``:

- **Double quotes** are the primary dialogue marks: straight ``"`` and
  curly ``“`` (open) / ``”`` (close). A dialogue segment runs from an
  opening double quote to its matching closing double quote; the segment
  text is what is *inside* the quotes (quote marks removed).
- **Single quotes** are a secondary dialogue style (``'...`` / ``‘…’``),
  but apostrophes in contractions (``it's``, ``don't``, ``I'm``, ``'twas``)
  must NOT be treated as quotes. Heuristic (conservative — when in doubt,
  narration): a single quote opens a dialogue segment only if (a) it is
  followed by a letter or whitespace, (b) a character is NOT immediately
  before it (apostrophe position, e.g. ``it's``), and (c) a matching
  closer exists later in the text enclosing a reasonable run of text
  (at least 2 non-space characters). Curly open/close single quotes are
  accepted as openers/closers; a straight ``'`` may close a pair.
- **Nested quotes** are handled conservatively: the *outer* pair defines
  the dialogue segment; inner opposite-type quotes are kept verbatim as
  part of the dialogue text and never split into separate segments.
- Everything outside any quote marks is narration. Empty/whitespace-only
  segments are not emitted. Original words are preserved verbatim — the
  parser only classifies and slices.

Speaker tagging (:func:`tag_speakers`)
--------------------------------------
One batched LLM call per chapter (``complete_json``): the numbered list of
dialogue lines, nearby narration, and the bible character names, asking only
*who speaks* each line. Nearby speech attributions help distinguish
characters with similar dialogue. The answer is a JSON object mapping each line number
(``"1".."N"``) to a character name (exactly as given) or the literal
``"narrator"`` (thought/internal lines). Explicitly quoted nicknames in a
bible character name are accepted and normalized to the canonical name, so
the correct character voice is used. The validator requires exactly N keys
and recognized speakers; violations raise :class:`ValueError` with a
specific message, which drives the bounded retry.

The final script walks the segments in order: narration segments get
speaker ``"narrator"``; dialogue segments get the LLM's speaker by their
1-based position among dialogue segments. ``scene_break`` is a
deterministic heuristic flag: ``True`` on the first segment of the script
and on any narration segment of at least ``scene_break_words`` words
(default 25) — a long narration beat usually indicates a scene transition.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from storyai.llm import LLMClient
from storyai.state import RunState, write_json

__all__ = ["split_quotes", "tag_speakers", "validate_speaker_map"]

#: Default word threshold for the scene-break heuristic (see module docstring).
SCENE_BREAK_WORDS = 25

#: A single-quoted span must enclose at least this many non-space chars to
#: count as dialogue (anything shorter is almost certainly an apostrophe).
_MIN_SINGLE_QUOTE_CHARS = 2

#: Curly open/close pairs for the two quote styles.
_OPENERS = ('"', "\u201c", "'", "\u2018")
_CLOSERS = ('"', "\u201d", "'", "\u2019")


def _is_closer(char: str, opener: str) -> bool:
    """True if *char* closes a span opened by *opener* (same style)."""
    if char == '"' or char == "\u201d":
        return opener in ('"', "\u201c")
    if char == "'" or char == "\u2019":
        return opener in ("'", "\u2018")
    return False


def _is_single_opener(text: str, i: int) -> bool:
    """Conservative single-quote opener check (see module docstring).

    True iff the quote at *i* is followed by a letter or whitespace, no
    character immediately precedes it (not an apostrophe like ``it's``),
    and a matching closer exists later enclosing >= 2 non-space chars.
    """
    char = text[i]
    if char not in ("'", "\u2018"):
        return False
    if i > 0 and text[i - 1].isalnum():
        return False  # apostrophe position (it's, don't, I'm, ...)
    if i + 1 >= len(text) or not (text[i + 1].isalpha() or text[i + 1].isspace()):
        return False
    for j in range(i + 1, len(text)):
        if _is_closer(text[j], char):
            inner = text[i + 1 : j]
            if sum(1 for c in inner if not c.isspace()) >= _MIN_SINGLE_QUOTE_CHARS:
                return True
            break  # first closer candidate rejected -> not dialogue
    return False


def split_quotes(text: str) -> List[Dict[str, Any]]:
    """Split *text* into ordered narration/dialogue segments (pure, no LLM).

    Returns a list of ``{"kind", "text", "index"}`` dicts in original order.
    See the module docstring for the quote rules and the single-quote
    apostrophe heuristic.
    """
    segments: List[Dict[str, Any]] = []
    n = len(text)
    pos = 0

    def emit(kind: str, start: int, end: int) -> None:
        """Emit the span [start, end) as a segment, skipping blank spans."""
        chunk = text[start:end]
        if chunk.strip():
            segments.append({"kind": kind, "text": chunk, "index": len(segments)})

    while pos < n:
        # Find the earliest quote-style opener at or after pos.
        best: Optional[int] = None
        best_style: Optional[str] = None
        for i in range(pos, n):
            ch = text[i]
            if ch in ('"', "\u201c"):
                best, best_style = i, "double"
                break
            if ch in ("'", "\u2018") and _is_single_opener(text, i):
                best, best_style = i, "single"
                break
        if best is None:
            emit("narration", pos, n)
            break
        opener = text[best]
        # Find the matching closer of the same style (inner opposite-type
        # quotes are kept verbatim inside the dialogue text).
        close = -1
        for j in range(best + 1, n):
            if _is_closer(text[j], opener):
                close = j
                break
        if close == -1:
            # Unclosed quote: treat the remainder as narration (conservative).
            emit("narration", pos, n)
            break
        emit("narration", pos, best)
        emit("dialogue", best + 1, close)
        pos = close + 1

    # Merge adjacent narration spans (e.g. around an empty or skipped quote
    # span) so that consecutive narration stays one segment.
    merged: List[Dict[str, Any]] = []
    for seg in segments:
        if seg["kind"] == "narration" and merged and merged[-1]["kind"] == "narration":
            merged[-1]["text"] += seg["text"]
        else:
            merged.append(dict(seg))
    for index, seg in enumerate(merged):
        seg["index"] = index
    return merged


def _speaker_aliases(names: List[str]) -> Dict[str, str]:
    """Map nicknames explicitly quoted in bible names to canonical names."""
    aliases: Dict[str, str] = {}
    for name in names:
        for alias in re.findall(r"['\"“]([^'\"”]+)['\"”]", name):
            alias = alias.strip()
            if alias and alias not in names:
                aliases[alias] = name
    return aliases


def validate_speaker_map(
    obj: Any,
    line_count: int,
    names: List[str],
    aliases: Optional[Dict[str, str]] = None,
) -> None:
    """Validate a speaker map for *line_count* dialogue lines.

    Must be a dict with exactly the keys ``"1".."N"``; every value must be
    the literal ``"narrator"`` or one of *names* (case-sensitive exact
    match). Raises :class:`ValueError` with a specific message on the first
    violation (the message is fed back into the retry prompt).
    """
    if not isinstance(obj, dict):
        raise ValueError(
            f"expected a JSON object mapping line numbers to speakers, "
            f"got {type(obj).__name__}"
        )
    expected = {str(i) for i in range(1, line_count + 1)}
    if set(obj.keys()) != expected:
        missing = sorted(expected - set(obj.keys()))
        extra = sorted(set(obj.keys()) - expected)
        detail = []
        if missing:
            detail.append(f"missing lines {missing}")
        if extra:
            detail.append(f"unexpected keys {extra}")
        raise ValueError(
            f"speaker map must have exactly the keys '1'..'{line_count}' "
            f"({'; '.join(detail)})"
        )
    aliases = aliases or {}
    allowed = set(names) | set(aliases) | {"narrator"}
    for i in range(1, line_count + 1):
        speaker = obj[str(i)]
        if not isinstance(speaker, str) or speaker not in allowed:
            raise ValueError(
                f"line {i} speaker {speaker!r} is not a known character "
                f"or 'narrator'"
            )


def _speaker_prompt(
    lines: List[str],
    names: List[str],
    aliases: Optional[Dict[str, str]] = None,
    contexts: Optional[List[Dict[str, str]]] = None,
    first_person_protagonist: Optional[str] = None,
) -> str:
    numbered_lines = []
    for i, line in enumerate(lines, 1):
        numbered_lines.append(f"{i}: {line}")
        if contexts and i <= len(contexts):
            context = contexts[i - 1]
            if context.get("before"):
                numbered_lines.append(f"   Nearby narration before: {context['before']}")
            if context.get("after"):
                numbered_lines.append(f"   Nearby narration after: {context['after']}")
    numbered = "\n".join(numbered_lines)
    name_list = ", ".join(names)
    alias_note = ""
    if aliases:
        alias_note = "\n\nKNOWN NICKNAMES (output the canonical name):\n" + "\n".join(
            f"{alias} -> {canonical}" for alias, canonical in aliases.items()
        )
    pov_note = (
        f" In this first-person story, 'I' refers to {first_person_protagonist}."
        if first_person_protagonist
        else ""
    )
    return (
        "You are the dialogue-tagging module of a local book pipeline. "
        "Below are the quoted lines of a chapter, numbered 1..N, and the "
        "cast of the book.\n\n"
        "CHARACTERS\n" + name_list + alias_note + "\n\n"
        "DIALOGUE LINES\n" + numbered + "\n\n"
        "For each line, decide who speaks it. Use nearby narration, especially "
        "speech attributions like 'X said' or 'I asked', as evidence. "
        "A line may be spoken by one "
        "of the characters above, or it may be a character's unspoken "
        "thought or internal monologue — in that case use the literal "
        "string \"narrator\"."
        + pov_note
        + "\n\n"
        "Respond with ONLY a valid JSON object mapping each line number "
        "(as a string key, \"1\" through \""
        + str(len(lines))
        + "\") to exactly one of: "
        + ", ".join(f'"{n}"' for n in names)
        + ", or \"narrator\". Use the character names EXACTLY as given "
        "(case-sensitive). No prose, no explanations."
    )


def tag_speakers(
    chapter_text: str,
    bible_characters: List[Dict[str, Any]],
    llm: LLMClient,
    book: int,
    chapter: int,
    state: RunState,
    scene_break_words: int = SCENE_BREAK_WORDS,
    first_person_protagonist: Optional[str] = None,
) -> Dict[str, Any]:
    """Tag a chapter's dialogue with speakers and save the TTS script.

    Runs the (is_done-guarded) ``("dialogue", book, chapter, "script")``
    step: splits the chapter into segments, asks the LLM in ONE batched
    call who speaks each dialogue line, and saves
    ``{"segments": [{speaker, text, kind, scene_break}, ...]}`` to
    ``output/book_XX/scripts/chapter_NN.script.json`` (atomic write +
    ``mark_done``). Returns the script dict. On a completed step the saved
    script is read back and returned without any LLM call.
    """
    if state.is_done("dialogue", book, chapter, "script"):
        path = state.step_path("dialogue", book, chapter, "script")
        return json.loads(path.read_text(encoding="utf-8"))

    names = [
        c["name"]
        for c in bible_characters
        if isinstance(c, dict) and isinstance(c.get("name"), str) and c["name"].strip()
    ]
    if not names:
        raise ValueError("bible_characters must contain at least one named character")

    segments = split_quotes(chapter_text)
    dialogue_lines = [seg["text"] for seg in segments if seg["kind"] == "dialogue"]
    dialogue_contexts: List[Dict[str, str]] = []
    for index, segment in enumerate(segments):
        if segment["kind"] != "dialogue":
            continue
        before = segments[index - 1]["text"].strip() if index > 0 else ""
        after = (
            segments[index + 1]["text"].strip()
            if index + 1 < len(segments)
            else ""
        )
        dialogue_contexts.append({"before": before[-240:], "after": after[:160]})
    aliases = _speaker_aliases(names)

    if dialogue_lines:
        mapping = llm.complete_json(
            _speaker_prompt(
                dialogue_lines,
                names,
                aliases,
                dialogue_contexts,
                first_person_protagonist,
            ),
            schema_validator=lambda obj: validate_speaker_map(
                obj, len(dialogue_lines), names, aliases
            ),
        )
        mapping = {
            line: aliases.get(speaker, speaker) for line, speaker in mapping.items()
        }
    else:
        mapping = {}

    out_segments: List[Dict[str, Any]] = []
    dialogue_position = 0
    for index, seg in enumerate(segments):
        if seg["kind"] == "dialogue":
            dialogue_position += 1
            speaker = mapping[str(dialogue_position)]
        else:
            speaker = "narrator"
        scene_break = index == 0 or (
            seg["kind"] == "narration" and len(seg["text"].split()) >= scene_break_words
        )
        out_segments.append(
            {"speaker": speaker, "text": seg["text"], "kind": seg["kind"], "scene_break": scene_break}
        )

    script = {"segments": out_segments}
    write_json(state.step_path("dialogue", book, chapter, "script"), script)
    state.mark_done("dialogue", book, chapter, "script")
    return script
