"""Turn drafted prose with inline speaker markers into speaker-tagged blocks.

The writer drafts each scene as plain prose. Every spoken line starts with
a speaker marker right before its opening quote::

    [Sarah] "Shut up," she said. "Move."
    [The System] "Warning. Mana critical."

This module parses that prose **in code**, so the story text can never be
changed by the parse:

- paragraphs become blocks; quoted spans become ``dialogue`` blocks, the
  text around them ``narration`` blocks (markers stripped);
- a marker is resolved to an exact cast name (full name, alias, name part,
  or ``I``/``me`` for a first-person narrator);
- quotes without a usable marker are left unresolved for the caller, with
  a hint from the prose's own dialogue tags (*Sarah said*) when there is
  one;
- when a marker disagrees with an adjacent dialogue tag, the tag wins (it
  is what the reader sees) and the mismatch is reported;
- a short unmarked quote in the middle of a sentence (scare quotes:
  the "Janitor" status) stays part of the narration;
- :func:`text_preserved` checks that no words were lost.

Square brackets that are not markers (for example a LitRPG window
``[Quest Complete]``) stay in the narration untouched.

Lines given to a game-system character with an explicit marker (a cast
member whose name or role says "system", see :func:`is_window_character`)
are game windows: their
blocks get ``"window": True`` and start a paragraph of their own, so the
text renders them as a window and the audio gives them the system's voice.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

__all__ = [
    "CastIndex",
    "ParseResult",
    "clean_draft",
    "parse_prose",
    "text_preserved",
    "resolve_unresolved",
    "is_window_character",
    "SPEECH_VERBS",
]

#: Verbs that make a narration fragment a dialogue tag.
SPEECH_VERBS = (
    "said", "says", "asked", "asks", "replied", "replies", "answered",
    "yelled", "shouted", "screamed", "snapped", "muttered", "mumbled",
    "whispered", "hissed", "growled", "called", "cried", "added",
    "barked", "sneered", "snarled", "laughed", "groaned", "sighed",
    "told", "demanded", "announced", "declared", "grumbled", "chirped",
    "drawled", "spat", "huffed", "breathed", "insisted", "warned",
)
_VERBS = "|".join(SPEECH_VERBS)

#: Words that never identify a speaker on their own.
_GENERIC_PARTS = {"the", "a", "an", "of", "and", "mr", "mrs", "ms", "dr", "sir"}
#: Marker words meaning "the first-person narrator".
_SELF_WORDS = {"i", "me", "myself", "narrator", "self"}

def is_window_character(character: Any) -> bool:
    """True for the cast member who voices game windows (name or role says "system")."""
    if not isinstance(character, dict):
        return False
    text = " ".join(str(character.get(key, "")) for key in ("name", "role")).casefold()
    return bool(re.search(r"\bsystem\b", text))


_MARKER_RE = re.compile(r"\[([^\[\]\n]{1,60})\]")
_QUOTE_RE = re.compile(r'"([^"]*)("|$)')
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")


@dataclass
class CastIndex:
    """Resolves marker and tag names to exact cast names."""

    names: List[str]
    narration_speaker: str
    first_person: bool
    #: Cast names whose lines are game windows (see :func:`is_window_character`).
    window_speakers: set = field(default_factory=set)
    _exact: Dict[str, str] = field(default_factory=dict)
    _parts: Dict[str, set] = field(default_factory=dict)

    @classmethod
    def from_characters(
        cls,
        characters: Iterable[Dict[str, Any]],
        narration_speaker: str,
    ) -> "CastIndex":
        first_person = narration_speaker != "narrator"
        index = cls(names=[], narration_speaker=narration_speaker, first_person=first_person)
        for character in characters:
            if not isinstance(character, dict):
                continue
            name = character.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            name = name.strip()
            index.names.append(name)
            if is_window_character(character):
                index.window_speakers.add(name)
            index._exact[name.casefold()] = name
            aliases = character.get("aliases")
            if isinstance(aliases, str):
                aliases = [aliases]
            for alias in aliases if isinstance(aliases, list) else []:
                if isinstance(alias, str) and alias.strip():
                    index._exact.setdefault(alias.strip().casefold(), name)
            for part in re.findall(r"[A-Za-z][A-Za-z\-]*", name):
                key = part.casefold()
                if len(key) >= 2 and key not in _GENERIC_PARTS:
                    index._parts.setdefault(key, set()).add(name)
        return index

    def resolve(self, label: str) -> Optional[str]:
        """Exact cast name for a marker/tag label, or ``None`` if unknown/ambiguous."""
        key = " ".join(label.replace("'", " ").replace('"', " ").split()).casefold()
        raw_key = " ".join(label.split()).casefold()
        if not key:
            return None
        if self.first_person and key in _SELF_WORDS:
            return self.narration_speaker
        for candidate in (raw_key, key):
            if candidate in self._exact:
                return self._exact[candidate]
        if key.startswith("the ") and key[4:] in self._exact:
            return self._exact[key[4:]]
        matches: set = set()
        for word in key.split():
            if word in _GENERIC_PARTS:
                continue
            matches |= self._parts.get(word, set())
        if len(matches) == 1:
            return next(iter(matches))
        return None

    def name_pattern(self) -> str:
        """Regex alternation of every name form usable in a dialogue tag."""
        forms = set()
        for alias, _ in self._exact.items():
            forms.add(re.escape(alias))
        for part, owners in self._parts.items():
            if len(owners) == 1 and len(part) >= 3:
                forms.add(re.escape(part))
        forms = sorted(forms, key=len, reverse=True)
        return "|".join(forms) if forms else r"(?!x)x"


@dataclass
class ParseResult:
    """Blocks parsed from one scene, plus what still needs a speaker."""

    blocks: List[Dict[str, Any]]
    #: Indices of dialogue blocks without a resolved speaker.
    unresolved: List[int]
    #: Paragraph text per block index (context for a labeller).
    paragraphs: List[str]
    notes: List[str] = field(default_factory=list)


def clean_draft(raw: str) -> str:
    """Strip wrappers small models add around prose (fences, headings, preambles)."""
    text = raw.replace("\r\n", "\n").replace("“", '"').replace("”", '"')
    text = re.sub(r"^```[a-zA-Z]*\s*$", "", text, flags=re.MULTILINE)
    lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        if re.fullmatch(r"#{1,6}\s.*", stripped):
            continue
        if re.fullmatch(r"(\*\s*){3,}|(-\s*){3,}|(_\s*){3,}", stripped):
            continue
        lines.append(line)
    text = "\n".join(lines).strip()
    paragraphs = [p for p in re.split(r"\n+", text) if p.strip()]
    if paragraphs:
        first = paragraphs[0].strip()
        if (
            first.endswith(":")
            and '"' not in first
            and len(first.split()) <= 15
            and re.search(r"\b(scene|here|story|chapter)\b", first, re.IGNORECASE)
        ):
            paragraphs = paragraphs[1:]
    return "\n\n".join(p.strip() for p in paragraphs)


def _is_marker(label: str, cast: CastIndex, followed_by_quote: bool) -> bool:
    return followed_by_quote or cast.resolve(label) is not None


def _strip_markers(text: str, cast: CastIndex) -> str:
    """Remove marker tokens from narration, keeping other bracketed text."""

    def replace(match: re.Match) -> str:
        after = text[match.end():].lstrip()
        if _is_marker(match.group(1), cast, after.startswith('"')):
            return ""
        return match.group(0)

    return _MARKER_RE.sub(replace, text)


def _has_words(text: str) -> bool:
    return bool(_ALNUM_RE.search(text))


def _tag_speaker(narration: str, cast: CastIndex, position: str) -> Optional[str]:
    """Speaker named by a dialogue tag in *narration* next to a quote.

    *position* is ``"after"`` (the tag follows the quote: ``she said`` /
    ``Sarah said`` / ``said Sarah``) or ``"before"`` (the tag leads into
    it: ``Sarah said,``).
    """
    names = cast.name_pattern()
    who = rf"(?<![\w'])(?P<who>{names}|I)(?![\w'])"
    if position == "after":
        patterns = [
            rf"^\s*[,.!?;:\-—]*\s*{who}\s+(?:\w+ly\s+)?(?:{_VERBS})\b",
            rf"^\s*[,.!?;:\-—]*\s*(?:{_VERBS})\s+{who}\b",
        ]
    else:
        patterns = [rf"{who}\s+(?:\w+ly\s+)?(?:{_VERBS})\b[^.!?\"]*[,:]?\s*$"]
    for pattern in patterns:
        match = re.search(pattern, narration, re.IGNORECASE)
        if not match:
            continue
        label = match.group("who")
        if label == "I" or label.casefold() == "i":
            return cast.narration_speaker if cast.first_person else None
        # Name parts must be capitalised to count (avoid ordinary words).
        if label[:1].islower() and label.casefold() not in cast._exact:
            continue
        return cast.resolve(label)
    return None


def _actor_speaker(paragraph_narration: str, cast: CastIndex) -> Optional[str]:
    """The one character a paragraph's narration is about, if unambiguous."""
    names = cast.name_pattern()
    found = set()
    for match in re.finditer(
        rf"(?<![\w'])({names})(?![\w])", paragraph_narration, re.IGNORECASE
    ):
        label = match.group(1)
        if label[:1].isupper() or label.casefold() in cast._exact:
            resolved = cast.resolve(label)
            if resolved:
                found.add(resolved)
    if len(found) == 1:
        return next(iter(found))
    if not found and cast.first_person and re.search(r"\bI\b", paragraph_narration):
        return cast.narration_speaker
    return None


def parse_prose(prose: str, cast: CastIndex) -> ParseResult:
    """Parse marked-up prose into blocks (see module docstring)."""
    blocks: List[Dict[str, Any]] = []
    paragraphs_for_blocks: List[str] = []
    unresolved: List[int] = []
    notes: List[str] = []
    narrator = cast.narration_speaker

    for paragraph in [p.strip() for p in re.split(r"\n+", prose) if p.strip()]:
        pieces: List[Tuple[str, str, Optional[str], Optional[str]]] = []
        # (kind, text, marker_label, raw_marker)
        cursor = 0
        carry = ""  # narration (with scare quotes) not yet added as a piece
        for match in _QUOTE_RE.finditer(paragraph):
            before = carry + paragraph[cursor:match.start()]
            carry = ""
            label = None
            marker = re.search(r"\[([^\[\]\n]{1,60})\]\s*$", before)
            if marker:
                label = marker.group(1)
                before = before[: marker.start()]
            elif match.group(2) and _is_scare_quote(before, match.group(1), paragraph[match.end():]):
                carry = before + match.group(0)
                cursor = match.end()
                continue
            pieces.append(("narration", before, None, None))
            pieces.append(("dialogue", match.group(1), label, marker.group(0) if marker else None))
            cursor = match.end()
            if match.group(2) == "":
                break
        pieces.append(("narration", carry + paragraph[cursor:], None, None))

        paragraph_narration = " ".join(
            _strip_markers(text, cast) for kind, text, _, _ in pieces if kind == "narration"
        )
        first_in_paragraph = True
        para_blocks: List[Tuple[int, Dict[str, Any], Optional[str]]] = []
        for kind, text, label, _raw in pieces:
            if kind == "narration":
                text = " ".join(_strip_markers(text, cast).split())
                if not _has_words(text):
                    continue
                block = {"kind": "narration", "speaker": narrator, "text": text}
            else:
                text = " ".join(text.split())
                if not _has_words(text):
                    continue
                speaker = cast.resolve(label) if label else None
                if label and speaker is None:
                    notes.append(f"unknown speaker marker [{label}]")
                block = {"kind": "dialogue", "speaker": speaker, "text": text}
            block["break_before"] = first_in_paragraph
            block["emotion"] = "neutral"
            first_in_paragraph = False
            blocks.append(block)
            paragraphs_for_blocks.append(paragraph)
            para_blocks.append((len(blocks) - 1, block, label))

        # Dialogue tags: fill gaps and override markers they contradict.
        for position, (index, block, label) in enumerate(para_blocks):
            if block["kind"] != "dialogue":
                continue
            after = para_blocks[position + 1][1] if position + 1 < len(para_blocks) else None
            before = para_blocks[position - 1][1] if position > 0 else None
            tag = None
            if after is not None and after["kind"] == "narration":
                tag = _tag_speaker(after["text"], cast, "after")
            if tag is None and before is not None and before["kind"] == "narration":
                tag = _tag_speaker(before["text"], cast, "before")
            if block["speaker"] in cast.window_speakers and label:
                continue  # a marked game window is never re-assigned by a nearby tag
            if tag is not None and block["speaker"] not in (None, tag):
                notes.append(
                    f"marker said {block['speaker']!r} but the prose tags "
                    f"{tag!r}: {block['text'][:40]!r}"
                )
                block["speaker"] = tag
            elif tag is not None:
                if block["speaker"] is None:
                    notes.append(f"no marker, prose tag gives {tag!r}: {block['text'][:40]!r}")
                block["speaker"] = tag
        # Gaps left after tags: a paragraph's other quote, or its one actor.
        for position, (index, block, label) in enumerate(para_blocks):
            if block["kind"] != "dialogue":
                continue
            if block["speaker"] is None:
                # One speaker per paragraph: a second quote continues the first.
                known = {
                    b["speaker"] for _, b, _ in para_blocks
                    if b["kind"] == "dialogue" and b["speaker"] is not None
                }
                if len(known) == 1:
                    # The documented convention, not a guess: no note.
                    block["speaker"] = next(iter(known))
            if block["speaker"] is None:
                actor = _actor_speaker(paragraph_narration, cast)
                if actor is not None and sum(
                    1 for _, b, _ in para_blocks if b["kind"] == "dialogue"
                ) == 1:
                    block["speaker"] = actor
                    notes.append(
                        f"no marker, the paragraph's only actor {actor!r}: {block['text'][:40]!r}"
                    )
        for index, block, label in para_blocks:
            if block["kind"] == "dialogue" and block["speaker"] is None:
                unresolved.append(index)
            if label:
                _mark_window(blocks, index, cast)

    return ParseResult(blocks, unresolved, paragraphs_for_blocks, notes)


def _is_scare_quote(before: str, inner: str, after: str) -> bool:
    """A quoted word or two inside a sentence, not speech: the "Janitor" status.

    Speech is marked, starts a sentence, follows a speech verb (she said
    "Go"), is followed by a dialogue tag, or ends in ! or ?; scare quotes are
    at most three words in the middle of a sentence (a final period or comma
    inside the quotes is fine: his "content." Then...).
    """
    words = inner.split()
    if not 1 <= len(words) <= 3 or re.search(r"[!?;:\u2026-]\s*$", inner.strip()):
        return False
    lead = before.rstrip()
    if not lead or lead[-1] in '.!?:;"\u2014':
        return False
    if re.search(r"\b(?:" + _VERBS + r")\s*,?$", lead, re.IGNORECASE):
        return False
    return not re.match(r"\s*[,.!?]?\s*(?:\w+\s+)?(?:" + _VERBS + r")\b", after, re.IGNORECASE)


def _mark_window(blocks: List[Dict[str, Any]], index: int, cast: CastIndex) -> None:
    """Flag a game-window line; it and the block after it start new paragraphs."""
    block = blocks[index]
    if block["kind"] != "dialogue" or block["speaker"] not in cast.window_speakers:
        return
    block["window"] = True
    block["break_before"] = True
    if index + 1 < len(blocks):
        blocks[index + 1]["break_before"] = True


def _alnum(text: str) -> str:
    return "".join(_ALNUM_RE.findall(text)).casefold()


def text_preserved(prose: str, blocks: List[Dict[str, Any]], cast: CastIndex) -> bool:
    """True when the blocks hold every letter and digit of *prose* (markers aside)."""
    expected = _alnum(_strip_markers(prose, cast))
    actual = _alnum(" ".join(block["text"] for block in blocks))
    return expected == actual


def resolve_unresolved(result: ParseResult, labels: Dict[int, str], cast: CastIndex) -> None:
    """Apply labeller answers, then fall back for anything still unknown.

    *labels* maps block indices to speaker labels. A dialogue block that is
    still unresolved becomes narration that keeps its quotation marks, so
    the narrator voice reads it and the prose is unchanged.
    """
    remaining = []
    for index in result.unresolved:
        label = labels.get(index)
        speaker = cast.resolve(label) if isinstance(label, str) else None
        if speaker is not None:
            result.blocks[index]["speaker"] = speaker
            result.notes.append(
                f"labeller chose {speaker!r}: {result.blocks[index]['text'][:40]!r}"
            )
        else:
            block = result.blocks[index]
            result.notes.append(f"no speaker found, narrator reads: {block['text'][:40]!r}")
            block["kind"] = "narration"
            block["speaker"] = cast.narration_speaker
            block["text"] = f'"{block["text"]}"'
            remaining.append(index)
    result.unresolved = []
