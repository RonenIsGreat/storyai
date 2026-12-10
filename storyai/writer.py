"""Writer: per-chapter scenes, summaries, and the continuity ledger.

The :class:`Writer` turns an outline's chapter beats into Markdown prose,
one scene per beat, and maintains the book-level continuity ledger. Every
step writes its artifact atomically and records completion in the run-state
file (see :mod:`storyai.state`), so a rerun resumes by re-reading what is
already on disk instead of calling the LLM again.

Scene loop (``write_chapter``)
------------------------------
Each beat in the chapter is one scene. For every scene the writer builds a
prompt (:meth:`Writer._scene_prompt`) containing, and only, the following
labeled parts:

1. **Style rules** — point of view, tense (``config.tense``, default
   **past tense**), tone and the ``avoid_phrases`` list from the config.
2. **Scene craft** — give the POV character a goal and an obstacle, let other
   characters push back, aim for ``config.dialogue_share`` spoken words, make
   speakers clear, keep thoughts short and never repeat a feeling.
3. **Characters in this scene** — character cards (personality, wants,
   fears, arc, how they talk; not the TTS voice description) for the
   characters the beat, the chapter summary or the end of the text so far
   mention by full name, alias or a distinctive name part, plus the
   first-person POV character. If none match, the section says so.
4. **Earlier chapters** — one line per earlier chapter in this book, taken
   from the caller-supplied ``prior_summaries`` mapping.
5. **This chapter** — chapter title, summary, and "scene N of M".
6. **Continuation** — the last ~800 words of the text written so far,
   verbatim (trimmed to a word boundary by construction), or a "start of the
   chapter" note when nothing has been written yet.
7. **The beat** — the scene to write, then **what comes next** (the next
   beat, so the scene stops where it begins, or an end-of-chapter hook note).
8. **Target length** — about ``words_per_chapter // len(beats)`` words, with
   60–130% of that allowed and an explicit "don't pad" rule.

Scenes are drafted with ``config.draft_temperature`` / ``draft_min_p`` /
``draft_repeat_penalty`` (the ``sampling`` config section).

Scenes are appended to ``output/book_XX/chapters/chapter_NN.md`` as they
finish (crash-safe mid-chapter). Progress is tracked in a sidecar
``chapter_NN.scenes.json`` (the list of completed scene indices, written
atomically after each scene).

Mid-chapter resume policy (documented choice)
---------------------------------------------
- If the step is already done, the existing chapter text is returned.
- If the sidecar exists, it is validated read-only
  (:func:`_load_scene_sidecar`) before any LLM call or write; recorded
  scenes are then skipped and the remaining ones are appended.
- If the sidecar is **missing** but the chapter file is **non-empty**, the
  writer raises a clear error rather than guessing: re-running all scenes
  would duplicate the text already on disk. The user must delete BOTH the
  sidecar and the chapter file and rerun. (Counting scene blocks is
  fragile; failing loudly is the deterministic, safe choice.)
- If the sidecar is missing and the chapter file is empty/absent, the
  chapter is written from scratch.

Five-case resume matrix — every failure raises ``RuntimeError`` before any
LLM call or write, naming both files (the sidecar and the chapter file)
with the remedy: delete both the sidecar and the chapter file.
1. Corrupt sidecar (invalid JSON, not a list, non-integer index) -> raise.
2. Full sidecar + missing chapter file -> raise (a sidecar claiming
   completed scenes with no chapter text to append to cannot resume safely).
3. Partial sidecar + missing chapter file -> raise (same worse-variant guard).
4. Out-of-range or duplicate indices -> raise.
5. Empty sidecar + missing chapter file -> write from scratch.

After the last scene the step is marked done and the sidecar is rewritten as
the full list of scene indices.

Scene-write ordering (documented trade-off)
-------------------------------------------
Each scene is appended to the chapter file BEFORE the sidecar records it:
``atomic_write`` of the chapter file first, then ``write_json`` of the
sidecar. A crash in that window leaves the sidecar behind the file, so a
resume re-generates at most one scene — the newest scene may appear twice
in the chapter file (a single duplicated scene). That residual duplication
window is accepted, not eliminated. The inverse order (sidecar first) would
instead silently DROP the scene: the sidecar would record it complete while
the chapter file never received it, so a resume skips it forever — strictly
worse than duplicating. File-first is therefore the chosen order. This
order is pinned by ``test_scene_file_written_before_sidecar_record`` in
``tests/test_writer.py``.

Post-chapter steps
------------------
- ``summarize_chapter`` -> one-paragraph summary in
  ``chapters/chapter_NN.summary.md`` (is_done guarded). Refuses to run
  before the chapter step is done (raises ``RuntimeError``).
- ``update_ledger`` -> the per-chapter ledger fold. Each call folds one
  chapter into ``ledger_chNN.json`` (an is_done-guarded sub-step
  ``write:B:C:ledger_ch``) chaining from the previous chapter's
  ``ledger_ch{N-1}.json``; a missing or corrupt ledger artifact raises
  ``RuntimeError`` naming the file. With ``final=True`` (the last
  chapter) the book-level ``ledger.json`` is written and the book-level
  ``write:B:0:ledger`` step is marked done.
- ``book_summary`` -> one paragraph in ``book_XX/book_summary.md``
  (is_done guarded); feeds the next book's outline.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence

import yaml

from storyai.config import Config
from storyai.dialogue_parse import (
    CastIndex,
    clean_draft,
    parse_prose,
    resolve_unresolved,
    text_preserved,
)
from storyai.emotions import normalize_emotion, to_intensity, to_palette
from storyai import metrics as prose_metrics
from storyai.budget import dedupe_characters, fit_prompt, fits, ledger_text, shorten_words
from storyai.llm import LLMClient, LLMError, strip_code_fences
from storyai.progress import log_event
from storyai.refusal import refusal_reason
from storyai.revision import RevisionMixin, find_quote, quoted_issues
from storyai import memory as scene_memory
from storyai.state import RunState, atomic_write, write_json

__all__ = ["Writer", "load_beats_yaml"]

#: Number of trailing words carried into the continuation section of a scene
#: prompt.
_TAIL_WORDS = 800

#: Trailing words of the chapter so far that are scanned for character names,
#: so a character already in the ongoing scene keeps their card.
_PRESENCE_TAIL_WORDS = 300

#: A scene may land anywhere in this fraction range of its word target.
_LENGTH_RANGE = (0.6, 1.3)

#: Longest scene a chapter plan may ask for (keeps prompts within context).
_MAX_SCENE_WORDS = 1500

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
#: Earlier chapter summaries shown in full in a scene prompt (newest first);
#: older ones are shortened to ``_OLD_SUMMARY_WORDS`` words.
_RECENT_SUMMARIES = 5
_OLD_SUMMARY_WORDS = 25
#: Scene-prompt trim levels, used when the full prompt would not leave room
#: for the scene and a revision of it: (recent summaries in full, show older
#: summaries shortened, related scenes, overused-phrase list, voice sample,
#: continuation words).
_TRIM_LEVELS = (
    (_RECENT_SUMMARIES, True, True, True, True, _TAIL_WORDS),
    (_RECENT_SUMMARIES, True, False, False, True, _TAIL_WORDS),
    (3, False, False, False, True, 400),
    (1, False, False, False, False, 250),
)
SCENE_BLOCKS_VERSION = 2
#: Keys a stored scene record may have.
_SCENE_RECORD_KEYS = {"blocks", "prose", "review"}
#: Interiority guidance per scene card level.
_INTERIORITY = {
    "low": "Keep thoughts to a line or two in the whole scene; stay in action and dialogue.",
    "medium": "A few short thoughts are fine, each leading straight to what happens next.",
    "high": "One short reflective paragraph is fine; it must end with a decision.",
}

#: How the chapter planner should spread interiority, per ``interiority`` setting.
_INTERIORITY_RULES = {
    "light": '"low" for almost every scene; "medium" only for a short sequel; never "high"',
    "medium": '"low" for action and dialogue scenes, "medium" for mixed, "high" only for a rare quiet turning point',
    "heavy": '"medium" for most scenes, "high" for quiet turning points, "low" for fights and chases',
}

#: Name parts that are too generic to identify a character on their own.
_NAME_STOPWORDS = {
    "the", "a", "an", "of", "and", "old", "young", "big", "little", "mr",
    "mrs", "ms", "miss", "dr", "sir", "lady", "lord", "captain", "king",
    "queen", "prince", "princess", "master", "mister", "uncle", "aunt",
    "entity", "system", "game",
}

#: Bible fields shown on a character card, in order, with their labels.
_CARD_FIELDS = (
    ("personality", "Personality"),
    ("wants", "Wants"),
    ("want", "Wants"),
    ("needs", "Needs"),
    ("need", "Needs"),
    ("fears", "Fears"),
    ("secret", "Secret"),
    ("arc", "Arc"),
    ("appearance", "Looks"),
    ("speech_style", "Talks like"),
    ("relationships", "Relationships"),
)


def _name_variants(character: Dict[str, Any]) -> tuple[set[str], set[str]]:
    """Return (exact, proper) name variants for presence matching.

    *exact* variants (the full name and any ``aliases``) match
    case-insensitively. *proper* variants (single name parts such as
    ``Daniel`` from ``Daniel Hayes`` or ``Slayer`` from
    ``Sarah 'Slayer' Vance``) only match when capitalised, so ordinary words
    in a beat don't trigger them; generic parts like ``Old`` or ``The`` are
    ignored.
    """
    name = character.get("name")
    exact: set[str] = set()
    proper: set[str] = set()
    if isinstance(name, str) and name.strip():
        exact.add(name.strip())
        for part in re.findall(r"[A-Za-z][A-Za-z'\-]*", name):
            part = part.strip("'\"-")
            if len(part) >= 3 and part.casefold() not in _NAME_STOPWORDS:
                proper.add(part)
    aliases = character.get("aliases")
    if isinstance(aliases, str):
        aliases = [aliases]
    if isinstance(aliases, list):
        for alias in aliases:
            if isinstance(alias, str) and alias.strip():
                exact.add(alias.strip())
    return exact, proper


def _character_mentioned(character: Dict[str, Any], text: str) -> bool:
    """True when *text* mentions *character* by full name, alias or name part."""
    if not text:
        return False
    exact, proper = _name_variants(character)
    for variant in exact:
        if re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", text, re.IGNORECASE):
            return True
    for variant in proper:
        if re.search(rf"(?<!\w){re.escape(variant)}(?!\w)", text):
            return True
    return False


def _first_person_protagonist(config: Config, bible: Optional[Dict[str, Any]]) -> Optional[str]:
    """Return the bible protagonist when config requests first-person POV."""
    if not re.search(r"\bfirst[ -]person\b", config.pov, re.IGNORECASE):
        return None
    characters = bible.get("characters", []) if isinstance(bible, dict) else []
    for character in characters:
        if not isinstance(character, dict):
            continue
        name = character.get("name")
        role = character.get("role", "")
        if isinstance(name, str) and isinstance(role, str) and "protagonist" in role.casefold():
            return name
    return None


def _validate_scene_blocks(
    payload: Any,
    character_names: set[str],
    narration_speaker: str,
) -> List[Dict[str, Any]]:
    """Validate and normalize a model-generated, speaker-tagged scene."""
    if not isinstance(payload, dict) or set(payload) != {"blocks"}:
        raise ValueError("scene response must be an object with only a 'blocks' list")
    blocks = payload["blocks"]
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("scene 'blocks' must be a non-empty list")
    normalized: List[Dict[str, Any]] = []
    for index, block in enumerate(blocks):
        if not isinstance(block, dict):
            raise ValueError(f"blocks[{index}] must be an object")
        kind = block.get("kind")
        speaker = block.get("speaker")
        text = block.get("text")
        break_before = block.get("break_before", index == 0)
        raw_emotion = block.get("emotion", "neutral")
        emotion = normalize_emotion(raw_emotion)
        intensity = to_intensity(block.get("intensity", "low"))
        if kind not in {"narration", "dialogue"}:
            raise ValueError(f"blocks[{index}].kind must be narration or dialogue")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"blocks[{index}].text must be a non-empty string")
        if not isinstance(break_before, bool):
            raise ValueError(f"blocks[{index}].break_before must be true or false")
        if not isinstance(raw_emotion, str) or not raw_emotion.strip():
            raise ValueError(
                f"blocks[{index}].emotion must be a non-empty vocal delivery cue; "
                f"received {raw_emotion!r}"
            )
        if len(raw_emotion.strip()) > 160:
            raise ValueError(
                f"blocks[{index}].emotion must be at most 160 characters; "
                f"received {len(raw_emotion.strip())}"
            )
        if kind == "dialogue" and speaker not in character_names:
            raise ValueError(
                f"blocks[{index}] uses unknown dialogue speaker {speaker!r}; "
                "use an exact character name from the cast"
            )
        if kind == "narration" and speaker != narration_speaker:
            raise ValueError(
                f"blocks[{index}] narration speaker must be {narration_speaker!r}"
            )
        normalized.append(
            {
                "kind": kind,
                "speaker": speaker,
                "text": text.strip(),
                "break_before": break_before or index == 0,
                "emotion": emotion,
                "intensity": intensity,
            }
        )
    return normalized


def _render_blocks(blocks: List[Dict[str, Any]]) -> str:
    """Render tagged blocks as readable prose, adding quotes to speech."""
    output = ""
    for index, block in enumerate(blocks):
        if index:
            output += "\n\n" if block["break_before"] else " "
        text = block["text"]
        output += f'"{text}"' if block["kind"] == "dialogue" else text
    return output.strip()


def _tts_segments(blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Build the TTS script directly from the blocks used to render prose."""
    return [
        {
            "speaker": block["speaker"],
            "text": block["text"],
            "kind": block["kind"],
            # scene_break: first line of a scene (long pause); paragraph_break:
            # a new paragraph (medium pause, shortened in heated exchanges).
            "scene_break": index == 0,
            "paragraph_break": index > 0 and bool(block["break_before"]),
            "emotion": block["emotion"],
            "intensity": block.get("intensity", "low"),
        }
        for index, block in enumerate(blocks)
    ]


def _positive_int(value: Any) -> Optional[int]:
    """A positive int from an int or digit string, else ``None``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, int) and value > 0:
        return value
    return None


def _scene_cards(outline_entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Scene cards for a chapter: its ``scenes`` cards, else its ``beats`` strings."""
    scenes = outline_entry.get("scenes")
    if isinstance(scenes, list) and scenes:
        cards = []
        for index, card in enumerate(scenes):
            if not isinstance(card, dict):
                raise ValueError(f"scenes[{index}] must be an object")
            summary = card.get("summary")
            if not isinstance(summary, str) or not summary.strip():
                raise ValueError(f"scenes[{index}] needs a non-empty 'summary'")
            cards.append(dict(card, summary=summary.strip()))
        return cards
    beats = outline_entry.get("beats")
    if not isinstance(beats, list) or not beats:
        raise ValueError("outline_entry must contain a non-empty 'beats' list")
    return [{"summary": str(beat)} for beat in beats]


def _blocks_to_prose(blocks: List[Dict[str, Any]]) -> str:
    """Marked-up prose for blocks (dialogue gets its ``[speaker]`` marker)."""
    output = ""
    for index, block in enumerate(blocks):
        if index:
            output += "\n\n" if block["break_before"] else " "
        if block["kind"] == "dialogue":
            output += f'[{block["speaker"]}] "{block["text"]}"'
        else:
            output += block["text"]
    return output.strip()


def _card_targets(entry: Dict[str, Any], cards: List[Dict[str, Any]], default: int) -> List[int]:
    """Per-scene word targets: the cards' own, else the chapter target split evenly."""
    chapter_target = _positive_int(entry.get("target_words")) or default
    card_targets = [_positive_int(card.get("target_words")) for card in cards]
    if all(card_targets):
        return [int(t) for t in card_targets]
    return [chapter_target // len(cards)] * len(cards)


def _thread_ids(value: Any) -> List[str]:
    """Thread IDs (``T<n>``) named in a card field (a list or a string)."""
    items = value if isinstance(value, list) else [value] if isinstance(value, str) else []
    found: List[str] = []
    for item in items:
        for match in re.findall(r"\bT\d+\b", str(item), re.IGNORECASE):
            match = match.upper()
            if match not in found:
                found.append(match)
    return found


def _validate_chapter_plan(obj: Any, max_scenes: int) -> None:
    """``{"scenes": [...]}``: 1..max_scenes cards, each with a summary."""
    if not isinstance(obj, dict) or not isinstance(obj.get("scenes"), list):
        raise ValueError("expected an object with a 'scenes' list")
    scenes = obj["scenes"]
    if not 1 <= len(scenes) <= max(1, max_scenes) + 1:
        raise ValueError(f"'scenes' must have 1 to {max_scenes} entries, got {len(scenes)}")
    for index, card in enumerate(scenes):
        if not isinstance(card, dict):
            raise ValueError(f"scenes[{index}] must be an object")
        for key in ("summary", "pov_goal", "turn"):
            if not isinstance(card.get(key), str) or not card[key].strip():
                raise ValueError(f"scenes[{index}] missing non-empty {key!r}")


def load_beats_yaml(path: Path | str) -> List[str]:
    """Load a YAML file containing a list of beat strings.

    Used by the milestone-2 tuning CLI (``write --beats beats.yaml``). The
    file must contain a YAML list whose entries are all non-empty strings;
    anything else raises :class:`ValueError`.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"beats file not found: {path}")
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML in {path}: {exc}") from exc
    if not isinstance(raw, list):
        raise ValueError(
            f"beats file must contain a YAML list of strings, "
            f"got {type(raw).__name__}"
        )
    beats: List[str] = []
    for index, item in enumerate(raw):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"beats[{index}] must be a non-empty string")
        beats.append(item)
    return beats


class Writer(RevisionMixin):
    """Writes chapters scene-by-scene and maintains the continuity ledger.

    The review cycles after drafting (cut pass, chapter audit and quality
    bar, book revision) come from :class:`~storyai.revision.RevisionMixin`.

    *config*, *state* and *llm* are injectable so tests can point the writer
    at a temp output tree and a mocked LLM.
    """

    def __init__(
        self, config: Config, state: RunState, llm: LLMClient, review_llm: Any = None
    ) -> None:
        self.config = config
        self.state = state
        self.llm = llm
        #: The model that critiques, cuts, audits and scores. The writer's own
        #: model unless ``review_model_path`` sets a second one; then each
        #: chapter is drafted, reviewed and revised in batches
        #: (:meth:`_batch_review`) so the two models switch rarely.
        self.review_llm = review_llm if review_llm is not None else llm
        #: Model for the small speaker-labelling call (None = the writer).
        self._speaker_llm: Any = None
        #: Optional callback that receives a short activity line (the
        #: progress display's "what is happening now").
        self.report: Optional[Any] = None

    @property
    def split_review(self) -> bool:
        """True when a separate reviewer model is in use."""
        return self.review_llm is not self.llm

    def _say(self, text: str) -> None:
        if callable(self.report):
            try:
                self.report(text)
            except Exception:  # a display hook must never stop a run
                pass

    # ------------------------------------------------------------------
    # Path helpers
    # ------------------------------------------------------------------

    def _chapter_path(self, book: int, chapter: int) -> Path:
        return self.state.step_path("write", book, chapter, "chapter")

    def _sidecar_path(self, book: int, chapter: int) -> Path:
        """Scene-progress sidecar next to the chapter file."""
        chapter_path = self._chapter_path(book, chapter)
        return chapter_path.parent / (chapter_path.stem + ".scenes.json")

    def _blocks_path(self, book: int, chapter: int) -> Path:
        """Canonical scene blocks; Markdown and TTS scripts are rendered from these."""
        chapter_path = self._chapter_path(book, chapter)
        return chapter_path.parent / (chapter_path.stem + ".blocks.json")

    # ------------------------------------------------------------------
    # Scene prompt
    # ------------------------------------------------------------------

    @staticmethod
    def _tail(text: str, n: int = _TAIL_WORDS) -> str:
        """The last *n* whitespace-split words of *text*, joined by spaces.

        Trimming to a word boundary is guaranteed by construction: the text
        is split on whitespace and the final *n* tokens are re-joined.
        """
        words = text.split()
        if len(words) <= n:
            return text.strip()
        return " ".join(words[-n:])

    def _scene_characters(
        self,
        beat: str,
        bible: Optional[Dict[str, Any]],
        context: str = "",
    ) -> List[Dict[str, Any]]:
        """Bible characters who take part in this scene, in bible order.

        A character is included when the beat or *context* (the chapter
        summary and the end of the text written so far) mentions them by
        full name, alias or a distinctive name part (``Sarah`` for
        ``Sarah 'Slayer' Vance``). In first person, the POV character is
        always included because every scene is told by them.
        """
        characters = bible.get("characters", []) if isinstance(bible, dict) else []
        if not isinstance(characters, list):
            characters = []
        pov_name = _first_person_protagonist(self.config, bible)
        haystack = f"{beat}\n{context}"
        matched: List[Dict[str, Any]] = []
        for character in characters:
            if not isinstance(character, dict):
                continue
            name = character.get("name")
            if not isinstance(name, str) or not name.strip():
                continue
            if name == pov_name or _character_mentioned(character, haystack):
                matched.append(character)
        return matched

    @staticmethod
    def _format_character(character: Dict[str, Any]) -> str:
        """A compact character card: who they are, not how their voice sounds.

        ``voice_description`` is written for the TTS engine (pitch, timbre),
        so it is only used when the bible has nothing else for this
        character.
        """
        name = character.get("name", "?")
        role = character.get("role", "")
        header = f"{name} ({role})" if role else str(name)
        parts: List[str] = []
        aliases = character.get("aliases")
        if isinstance(aliases, list) and aliases:
            parts.append("Also called: " + ", ".join(str(a) for a in aliases))
        seen_labels: set[str] = set()
        for key, label in _CARD_FIELDS:
            value = character.get(key)
            if label in seen_labels or value in (None, "", [], {}):
                continue
            if isinstance(value, list):
                value = "; ".join(str(item) for item in value)
            elif isinstance(value, dict):
                value = "; ".join(f"{k}: {v}" for k, v in value.items())
            parts.append(f"{label}: {value}")
            seen_labels.add(label)
        if not parts:
            voice = character.get("voice_description", "")
            if voice:
                parts.append(f"Voice: {voice}")
        if not parts:
            return header
        return header + "\n  " + "\n  ".join(parts)

    def _scene_prompt(self, *args: Any, **kwargs: Any) -> str:
        """The scene prompt (:meth:`_build_scene_prompt`), trimmed to fit.

        Late in a long book the full prompt (every earlier summary, related
        scenes, the voice sample...) can leave too little of the context for
        the scene and for a revision that repeats the draft. Then the least
        important parts are cut step by step (:data:`_TRIM_LEVELS`) until it
        fits; each trim is logged as a ``context`` event.
        """
        target_words = kwargs["target_words"] if "target_words" in kwargs else args[5]
        needed = self._scene_max_tokens(target_words) + int(
            target_words * _LENGTH_RANGE[1] * 1.4
        )
        prompt = ""
        for level in range(len(_TRIM_LEVELS)):
            self._prompt_trim = level
            try:
                prompt = self._build_scene_prompt(*args, **kwargs)
            finally:
                self._prompt_trim = 0
            if fits(self.llm, prompt, needed):
                break
        if level:
            location = getattr(self, "_log_location", None) or ()
            log_event(
                self.state.root, "context",
                f"scene prompt trimmed to level {level} to fit the context", *location,
            )
        return prompt

    def _build_scene_prompt(
        self,
        beat: str,
        bible: Optional[Dict[str, Any]],
        prior_summaries: Dict[int, str],
        chapter_num: int,
        existing_text: str,
        target_words: int,
        beat_index: int = 0,
        beats: Optional[List[str]] = None,
        chapter_title: str = "",
        chapter_summary: str = "",
        card: Optional[Dict[str, Any]] = None,
        used_bits: Optional[List[Any]] = None,
        next_text: str = "",
    ) -> str:
        """Build the per-scene prompt (see module docstring for the parts).

        *next_text* is the opening of the already-written next scene, given
        when an existing scene is rewritten so it still leads into it.
        """
        cfg = self.config
        (keep_recent, show_older, show_related, show_overused, show_sample,
         tail_words) = _TRIM_LEVELS[getattr(self, "_prompt_trim", 0)]
        beats = list(beats) if beats else [beat]
        card = card or {}
        narration_speaker = _first_person_protagonist(cfg, bible) or "narrator"
        first_person = narration_speaker != "narrator"
        pov_name = narration_speaker if first_person else "the viewpoint character"

        # 1. Style rules.
        tense = getattr(cfg, "tense", None)
        if not isinstance(tense, str) or not tense.strip():
            tense = "past tense"
        style_lines = [
            "STYLE RULES",
            f"- Point of view: {cfg.pov}",
            f"- Tense: {tense}",
            f"- Tone: {cfg.tone}",
        ]
        if cfg.avoid_phrases:
            style_lines.append("- Never use these phrases: " + ", ".join(cfg.avoid_phrases))
        overused = self._overused_phrases() if show_overused else []
        if overused:
            style_lines.append(
                "- Already overused in this book, so don't use them again: "
                + "; ".join(f"'{phrase}'" for phrase in overused)
            )
        style = "\n".join(style_lines)
        sample = self._narration_sample() if show_sample else ""
        if sample:
            style += (
                "\n\nVOICE SAMPLE\nThis is how the narration should sound. Match its "
                "voice, rhythm, sentence length and humour; never copy its events "
                "or lines.\n---\n" + sample + "\n---"
            )

        # 2. Scene craft: what makes this scene work, and the dialogue target.
        share = getattr(cfg, "dialogue_share", 0.35)
        sequel = str(card.get("kind", "")).strip().lower() == "sequel"
        if sequel:
            shape = (
                f"- This is a quieter sequel scene: {pov_name} reacts to what just "
                "happened, weighs a hard choice, and ends by deciding what to do next."
            )
        else:
            shape = (
                f"- Give {pov_name} a concrete goal in this scene, put something in "
                "the way, and end the scene with the situation changed."
            )
        craft_lines = [
            "SCENE CRAFT",
            shape,
            "- Show the scene through action and dialogue. Other characters "
            "want things too: let them argue, push back, and make choices.",
            f"- Aim for about {round(share * 100)}% of the words to be spoken "
            "out loud (dialogue), unless the scene is a solo moment.",
            "- Make clear who is speaking: put a short action or a 'said' "
            "next to spoken lines when it isn't obvious.",
            "- Thoughts are short and lead straight to what happens next. "
            "Never repeat a feeling, joke or image already used in this chapter.",
        ]
        interiority = str(card.get("interiority", "")).strip().lower()
        if interiority in _INTERIORITY:
            craft_lines.append(f"- Inner thoughts: {_INTERIORITY[interiority]}")
        craft = "\n".join(craft_lines)

        # 3. Characters taking part in this scene.
        presence_context = chapter_summary + "\n" + self._tail(
            existing_text, _PRESENCE_TAIL_WORDS
        )
        card_names = card.get("characters") if isinstance(card.get("characters"), list) else []
        presence_context += "\n" + "\n".join(str(n) for n in card_names)
        matched = self._scene_characters(beat, bible, presence_context)
        if matched:
            states = getattr(self, "_character_states", None) or {}
            cards = []
            for character in matched:
                card_text = self._format_character(character)
                now = states.get(str(character.get("name", "")).casefold())
                if now:
                    card_text += "\n  Right now: " + now
                cards.append(card_text)
            characters_block = "\n".join(cards)
        else:
            characters_block = "No named characters in this beat."

        # 4. Earlier chapters in this book (one line each).
        # The newest summaries in full, older ones shortened (or left out
        # when the prompt has to be trimmed), so a long book still fits.
        summarized = [
            num for num in range(1, chapter_num)
            if num in prior_summaries and prior_summaries[num]
        ]
        recent_nums = set(summarized[-keep_recent:]) if keep_recent else set()
        earlier_lines = []
        hidden = 0
        for num in summarized:
            if num in recent_nums:
                earlier_lines.append(f"Chapter {num}: {prior_summaries[num]}")
            elif show_older:
                earlier_lines.append(
                    f"Chapter {num}: {shorten_words(prior_summaries[num], _OLD_SUMMARY_WORDS)}"
                )
            else:
                hidden += 1
        if hidden:
            earlier_lines.insert(0, f"({hidden} earlier chapters not shown.)")
        earlier_block = (
            "\n".join(earlier_lines) if earlier_lines else "No earlier chapters in this book."
        )

        # 4b. Earlier scenes (any book) that connect to this one.
        related = self._related_scenes_block(card, chapter_num) if show_related else ""
        if related:
            earlier_block += "\n\nEARLIER SCENES THAT CONNECT TO THIS ONE (stay consistent; call back where it fits):\n" + related

        # 5. This chapter: title, summary and where this scene sits in it.
        chapter_lines = [f"Chapter {chapter_num}" + (f": {chapter_title}" if chapter_title else "")]
        if chapter_summary:
            chapter_lines.append(f"What happens in this chapter: {chapter_summary}")
        chapter_lines.append(f"This is scene {beat_index + 1} of {len(beats)}.")
        if used_bits:
            recent = [str(bit) for bit in used_bits[-15:]]
            chapter_lines.append(
                "Already used in this book (don't reuse these jokes or images): "
                + "; ".join(recent)
            )
        chapter_block = "\n".join(chapter_lines)

        # 6. Continuation: the last ~800 words written so far, verbatim.
        if existing_text.strip():
            continuation = (
                "Continue from exactly here (do not repeat this text):\n"
                + self._tail(existing_text, tail_words)
            )
        else:
            continuation = "This is the start of the chapter."

        # 7. The scene card, then what comes next so this scene stops in time.
        card_lines = []
        for key, label in (
            ("pov_goal", "Goal"),
            ("opposition", "What gets in the way"),
            ("turn", "What changes or goes wrong"),
            ("location", "Where"),
            ("ends_with", "End the scene on"),
        ):
            value = card.get(key)
            if isinstance(value, str) and value.strip():
                card_lines.append(f"- {label}: {value.strip()}")
        card_block = ("\nScene card:\n" + "\n".join(card_lines)) if card_lines else ""

        if next_text:
            next_block = (
                "The next scene is already written and starts like this:\n"
                + next_text
                + "\nEnd this scene so it leads straight into that. Do not write "
                "or resolve the next scene."
            )
        elif beat_index + 1 < len(beats):
            next_block = (
                "The next scene will be: " + beats[beat_index + 1] + "\n"
                "Stop this scene where that one begins. Do not write or resolve "
                "the next scene."
            )
        else:
            next_block = (
                "This is the last scene of the chapter. End on a clear turn or "
                "a hook that makes the reader want the next chapter."
            )

        low = max(1, round(target_words * _LENGTH_RANGE[0]))
        high = max(low, round(target_words * _LENGTH_RANGE[1]))

        characters = bible.get("characters", []) if isinstance(bible, dict) else []
        character_names = [
            character["name"]
            for character in characters
            if isinstance(character, dict)
            and isinstance(character.get("name"), str)
            and character["name"].strip()
        ]
        game_speakers = [
            character["name"]
            for character in characters
            if isinstance(character, dict)
            and isinstance(character.get("name"), str)
            and any(
                marker in " ".join(
                    str(character.get(field, "")) for field in ("name", "role")
                ).casefold()
                for marker in ("game", "system", "moderator", "announcer", "administrator")
            )
        ]
        example_speaker = next(
            (name for name in character_names if name != narration_speaker),
            character_names[0] if character_names else "Name",
        )
        format_lines = [
            "OUTPUT FORMAT",
            "Write the scene as plain prose: no JSON, no title, no headings, no notes.",
            "Put a speaker marker in square brackets right before the opening quote "
            "of every spoken line, using a name exactly as in this list: "
            + ", ".join(character_names) + ".",
            f'Example: [{example_speaker}] "Move," she said. "Now."',
        ]
        if first_person:
            format_lines.append(
                f"Use [{narration_speaker}] for {narration_speaker}'s own spoken lines. "
                f"Thoughts and descriptions are plain narration with no marker."
            )
        if game_speakers:
            format_lines.append(
                "Game windows, announcements and system messages are spoken by "
                f"{game_speakers[0]}: write them as [{game_speakers[0]}] \"Quest complete.\""
            )
        format_lines.append(
            "Use square brackets only for these markers, and double quotes only "
            "for words spoken out loud."
        )

        # 8. The scene and its length.
        return (
            style
            + "\n\n"
            + craft
            + "\n\n"
            + "CHARACTERS IN THIS SCENE\n"
            + characters_block
            + "\n\n"
            + "EARLIER CHAPTERS\n"
            + earlier_block
            + "\n\n"
            + "THIS CHAPTER\n"
            + chapter_block
            + "\n\n"
            + "CONTINUATION\n"
            + continuation
            + "\n\n"
            + "Write this scene:\n"
            + beat
            + card_block
            + "\n\n"
            + "WHAT COMES NEXT\n"
            + next_block
            + "\n\n"
            + f"Target length: about {target_words} words. Anywhere from {low} "
            + f"to {high} words is fine. Stop when the scene is done; never pad "
            + "it with repeated thoughts or descriptions."
            + "\n\n"
            + "\n".join(format_lines)
        )

    # ------------------------------------------------------------------
    # Chapter writing (scene loop)
    # ------------------------------------------------------------------

    def write_chapter(
        self,
        book: int,
        chapter: int,
        outline_entry: Dict[str, Any],
        bible: Optional[Dict[str, Any]],
        prior_summaries: Optional[Dict[int, str]] = None,
        ledger: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Write one chapter, one scene per card (or beat), crash-safe and resumable.

        *outline_entry* holds either ``scenes`` (scene cards from
        :meth:`plan_chapter`) or ``beats`` (one-line strings). *ledger* is
        the continuity ledger as of the previous chapter; its ``used_bits``
        keep scenes from reusing jokes and images. Returns the full chapter
        text. On a completed chapter the existing text is returned without
        any LLM call.
        """
        if self.state.is_done("write", book, chapter, "chapter"):
            chapter_path = self._chapter_path(book, chapter)
            if (
                self._blocks_path(book, chapter).is_file()
                and self.state.is_done("dialogue", book, chapter, "script")
            ):
                return chapter_path.read_text(encoding="utf-8")
            raise RuntimeError(
                f"chapter {chapter_path} uses the previous untagged format. "
                "This pipeline starts fresh and does not migrate old progress; "
                "move or remove the output directory and rerun."
            )

        cards = _scene_cards(outline_entry)
        prior_summaries = prior_summaries or {}
        targets = _card_targets(outline_entry, cards, self.config.words_per_chapter)

        chapter_path = self._chapter_path(book, chapter)
        sidecar_path = self._sidecar_path(book, chapter)
        blocks_path = self._blocks_path(book, chapter)
        existing_text = (
            chapter_path.read_text(encoding="utf-8") if chapter_path.is_file() else ""
        )

        if (sidecar_path.exists() or existing_text.strip()) and not blocks_path.is_file():
            raise RuntimeError(
                f"chapter {chapter_path} contains progress from the previous "
                "format. This pipeline starts fresh and does not migrate old "
                "progress; move or remove the output directory and rerun."
            )
        title = outline_entry.get("title")
        summary = outline_entry.get("summary")
        used_bits = ledger.get("used_bits") if isinstance(ledger, dict) else None
        self._character_states = _character_states(ledger)
        return self._write_structured_chapter(
            book,
            chapter,
            cards,
            targets,
            bible,
            prior_summaries,
            chapter_title=title.strip() if isinstance(title, str) else "",
            chapter_summary=summary.strip() if isinstance(summary, str) else "",
            used_bits=used_bits if isinstance(used_bits, list) else None,
            ledger=ledger,
        )

    def _write_structured_chapter(
        self,
        book: int,
        chapter: int,
        cards: List[Dict[str, Any]],
        targets: List[int],
        bible: Optional[Dict[str, Any]],
        prior_summaries: Dict[int, str],
        chapter_title: str = "",
        chapter_summary: str = "",
        used_bits: Optional[List[Any]] = None,
        ledger: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Draft, check and tag each scene, then render Markdown + TTS together.

        After the last scene the chapter goes through its review cycle
        (:meth:`_post_process_chapter`: continuity audit, then the quality
        bar) before it is marked done.
        """
        ctx = self._chapter_session(
            book, chapter, cards, targets, bible, prior_summaries,
            chapter_title, chapter_summary, used_bits, ledger,
        )
        existing_text = ctx.persist() if ctx.scene_store else ""
        if ctx.completed:
            write_json(ctx.sidecar_path, ctx.completed)

        for index, card in enumerate(cards):
            if index in ctx.completed:
                continue
            target_words = targets[index]
            self._say(f"Drafting scene {index + 1} of {len(cards)}")
            prompt = self._scene_prompt(
                card["summary"],
                bible,
                prior_summaries,
                chapter,
                existing_text,
                target_words,
                beat_index=index,
                beats=ctx.summaries,
                chapter_title=chapter_title,
                chapter_summary=chapter_summary,
                card=card,
                used_bits=used_bits,
            )
            present = self._present_names(ctx, card, existing_text)
            blocks, prose, review = self._draft_scene(
                prompt, target_words, card, ctx.cast, ctx.character_names,
                ctx.narration_speaker, present, index,
                defer_review=self.split_review,
            )
            record: Dict[str, Any] = {"blocks": blocks, "prose": prose}
            if review is not None:
                record["review"] = review
            ctx.scene_store[str(index)] = record
            for note in (review or {}).get("speaker_notes", []):
                log_event(self.state.root, "speaker", note, book, chapter, index + 1)

            # Canonical structured data goes first. Markdown and TTS are
            # reproducible from it if the process stops during these writes.
            write_json(ctx.blocks_path, ctx.scene_store)
            ctx.completed.append(index)
            write_json(ctx.sidecar_path, ctx.completed)
            existing_text = ctx.persist()

        write_json(ctx.sidecar_path, list(range(len(cards))))
        if self.split_review:
            self._batch_review(ctx)
            existing_text = ctx.persist()
        if self.config.review_enabled:
            self._post_process_chapter(ctx)
            existing_text = ctx.persist()
        self.state.mark_done("write", book, chapter, "chapter")
        return existing_text

    def _chapter_session(
        self,
        book: int,
        chapter: int,
        cards: List[Dict[str, Any]],
        targets: List[int],
        bible: Optional[Dict[str, Any]],
        prior_summaries: Dict[int, str],
        chapter_title: str = "",
        chapter_summary: str = "",
        used_bits: Optional[List[Any]] = None,
        ledger: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Load a chapter's scene store and everything needed to (re)write its scenes.

        Returns a namespace with the cards, targets, cast, the validated
        ``scene_store`` (scene index -> record), the completed scene list,
        and ``render()`` / ``persist()`` that rebuild the chapter Markdown
        and, once every scene exists, the TTS script from the store. Used by
        the scene loop and by the chapter and book review cycles.
        """
        self._log_location = (book, chapter)
        chapter_path = self._chapter_path(book, chapter)
        sidecar_path = self._sidecar_path(book, chapter)
        blocks_path = self._blocks_path(book, chapter)
        script_path = self.state.step_path("dialogue", book, chapter, "script")
        narration_speaker = _first_person_protagonist(self.config, bible) or "narrator"
        characters = bible.get("characters", []) if isinstance(bible, dict) else []
        character_names = {
            character["name"]
            for character in characters
            if isinstance(character, dict)
            and isinstance(character.get("name"), str)
            and character["name"].strip()
        }
        cast = CastIndex.from_characters(
            characters if isinstance(characters, list) else [], narration_speaker
        )
        # Phrases the book's earlier chapters already used (review check and
        # the "overused" list in scene prompts).
        self._earlier_ngrams = (
            self._earlier_ngram_counts(book, chapter)
            if self.config.review_enabled and self.config.cross_chapter_repeats
            else None
        )
        self._scene_index_cache = None
        self._current_book = book

        if blocks_path.is_file():
            try:
                scene_store = json.loads(blocks_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise RuntimeError(f"corrupt tagged scene artifact {blocks_path}: {exc}") from exc
            if not isinstance(scene_store, dict):
                raise RuntimeError(f"corrupt tagged scene artifact {blocks_path}: expected an object")
        else:
            scene_store = {}

        for key, record in scene_store.items():
            if not key.isdigit() or int(key) >= len(cards):
                raise RuntimeError(f"corrupt tagged scene artifact {blocks_path}: invalid scene key {key!r}")
            if (
                not isinstance(record, dict)
                or "blocks" not in record
                or not set(record) <= _SCENE_RECORD_KEYS
            ):
                raise RuntimeError(f"corrupt tagged scene artifact {blocks_path}: invalid scene {key}")
            record["blocks"] = _validate_scene_blocks(
                {"blocks": record["blocks"]}, character_names, narration_speaker
            )

        if sidecar_path.is_file():
            completed = _load_scene_sidecar(sidecar_path, chapter_path)
            if any(index < 0 or index >= len(cards) for index in completed):
                raise RuntimeError(f"scene sidecar {sidecar_path} contains an out-of-range scene index")
            missing_blocks = [index for index in completed if str(index) not in scene_store]
            if missing_blocks:
                raise RuntimeError(
                    f"scene sidecar {sidecar_path} marks scenes complete but "
                    f"{blocks_path} is missing them: {missing_blocks}"
                )
        else:
            completed = []
        # The canonical block file is written before the sidecar. If a crash
        # lands between those writes, recover the scene from its stored blocks.
        completed = sorted(set(completed) | {int(key) for key in scene_store})

        def render() -> tuple[str, dict]:
            markdown_scenes: List[str] = []
            tts_segments: List[Dict[str, Any]] = []
            for scene_index in range(len(cards)):
                record = scene_store.get(str(scene_index))
                if record is None:
                    continue
                blocks = record["blocks"]
                markdown_scenes.append(_render_blocks(blocks))
                tts_segments.extend(_tts_segments(blocks))
            markdown = "\n\n".join(text for text in markdown_scenes if text).strip()
            return markdown, {"segments": tts_segments, "source": "writer"}

        def persist() -> str:
            markdown, script = render()
            atomic_write(chapter_path, markdown)
            if len(scene_store) == len(cards):
                write_json(script_path, script)
                self.state.mark_done("dialogue", book, chapter, "script")
            return markdown

        return SimpleNamespace(
            book=book, chapter=chapter, cards=cards, targets=targets,
            summaries=[card["summary"] for card in cards], bible=bible,
            prior_summaries=prior_summaries, chapter_title=chapter_title,
            chapter_summary=chapter_summary, used_bits=used_bits, ledger=ledger,
            cast=cast, character_names=character_names,
            narration_speaker=narration_speaker, scene_store=scene_store,
            completed=completed, blocks_path=blocks_path, sidecar_path=sidecar_path,
            render=render, persist=persist,
        )

    @staticmethod
    def _scene_text(record: Dict[str, Any]) -> str:
        """A stored scene as plain prose (speaker markers removed)."""
        return _render_blocks(record.get("blocks", []))

    def _session_for(
        self,
        book: int,
        chapter: int,
        outline_entry: Dict[str, Any],
        bible: Optional[Dict[str, Any]],
        ledger: Optional[Dict[str, Any]] = None,
    ) -> Any:
        """Open an already-written chapter for revision (``None`` if incomplete)."""
        entry = dict(outline_entry)
        plan_path = self.state.step_path("write", book, chapter, "plan")
        if plan_path.is_file():
            entry["scenes"] = json.loads(plan_path.read_text(encoding="utf-8"))["scenes"]
        cards = _scene_cards(entry)
        targets = _card_targets(entry, cards, self.config.words_per_chapter)
        prior = {}
        for number in range(1, chapter):
            path = self.state.step_path("write", book, number, "summary")
            if path.is_file():
                prior[number] = path.read_text(encoding="utf-8")
        used_bits = ledger.get("used_bits") if isinstance(ledger, dict) else None
        self._character_states = _character_states(ledger)
        title, summary = entry.get("title"), entry.get("summary")
        ctx = self._chapter_session(
            book, chapter, cards, targets, bible, prior,
            title.strip() if isinstance(title, str) else "",
            summary.strip() if isinstance(summary, str) else "",
            used_bits if isinstance(used_bits, list) else None, ledger,
        )
        return ctx if len(ctx.scene_store) == len(cards) else None

    def _present_names(self, ctx: Any, card: Dict[str, Any], existing_text: str) -> List[str]:
        """Names of the characters taking part in a scene (for speaker labelling)."""
        present = self._scene_characters(
            card["summary"],
            ctx.bible,
            ctx.chapter_summary + "\n" + self._tail(existing_text, _PRESENCE_TAIL_WORDS)
            + "\n" + "\n".join(str(n) for n in card.get("characters", []) or []),
        )
        return [c["name"] for c in present]

    # ------------------------------------------------------------------
    # Scene drafting, speaker resolution, review and emotion labels
    # ------------------------------------------------------------------

    def _overused_phrases(self, limit: int = 12) -> List[str]:
        """Distinctive 4-word phrases the book's earlier chapters used 3+ times."""
        earlier = getattr(self, "_earlier_ngrams", None)
        if not earlier:
            return []
        return [gram for gram, count in earlier.most_common(limit * 3) if count >= 3][:limit]

    def _related_scenes_block(self, card: Dict[str, Any], chapter: int) -> str:
        """Earlier scenes (this book or before) most related to *card*."""
        limit = self.config.related_scenes
        book = getattr(self, "_current_book", None)
        if not limit or not card or book is None:
            return ""
        cache = getattr(self, "_scene_index_cache", None)
        if cache is None:
            cache = scene_memory.load_index(self.state)
            self._scene_index_cache = cache
        lines = []
        for entry in scene_memory.related(cache, card, book, chapter, limit):
            where = f" ({entry['location']})" if entry.get("location") else ""
            lines.append(
                f"- Book {entry['book']}, chapter {entry['chapter']}, scene {entry['scene']}"
                f"{where}: {entry['summary']}"
            )
        return "\n".join(lines)

    def _narration_sample(self) -> str:
        """The voice sample for scene prompts: the config's text, else the
        generated ``series/voice_sample.md``; empty when ``voice_sample: off``."""
        sample = self.config.voice_sample
        if sample == "off":
            return ""
        if sample:
            return sample
        path = self.state.step_path("plan", 0, 0, "voice_sample")
        if self.state.is_done("plan", 0, 0, "voice_sample") and path.is_file():
            return path.read_text(encoding="utf-8").strip()
        return ""

    def _earlier_ngram_counts(self, book: int, chapter: int) -> Any:
        """4-word phrase counts over the narration of chapters 1..chapter-1."""
        texts = []
        for previous in range(1, chapter):
            path = self._blocks_path(book, previous)
            if not path.is_file():
                continue
            try:
                store = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(store, dict):
                texts.append(prose_metrics.measure_blocks(str(previous), store).narration_text)
        return prose_metrics.ngram_counts(texts) if texts else None

    def _complete_scene(self, prompt: str, max_tokens: int) -> str:
        before = getattr(self.llm, "truncations", None)
        text = self._complete_scene_raw(prompt, max_tokens)
        after = getattr(self.llm, "truncations", None)
        if isinstance(before, int) and isinstance(after, int) and after > before:
            location = getattr(self, "_log_location", None) or ()
            log_event(self.state.root, "truncated",
                      "scene text reached the context limit and was cut at its last "
                      "full sentence", *location)
        return text

    def _complete_scene_raw(self, prompt: str, max_tokens: int) -> str:
        return self.llm.complete(
            prompt,
            max_tokens=max_tokens,
            temperature=self.config.draft_temperature,
            min_p=self.config.draft_min_p,
            repeat_penalty=self.config.draft_repeat_penalty,
            allow_truncated=True,
            **(
                {"dry_multiplier": self.config.draft_dry_multiplier}
                if self.config.draft_dry_multiplier
                else {}
            ),
        ).strip()

    @staticmethod
    def _scene_max_tokens(target_words: int) -> int:
        # Prose runs ~1.4 tokens per word; budget for the top of the range.
        return max(1536, int(target_words * _LENGTH_RANGE[1] * 1.6 + 400))

    def _draft_scene(
        self,
        prompt: str,
        target_words: int,
        card: Dict[str, Any],
        cast: CastIndex,
        character_names: set[str],
        narration_speaker: str,
        present_names: List[str],
        index: int,
        defer_review: bool = False,
    ) -> tuple[List[Dict[str, Any]], str, Optional[Dict[str, Any]]]:
        """Draft one scene, resolve speakers, review/revise, label emotions.

        With *defer_review* (a separate reviewer model) only the draft is
        made here; :meth:`_batch_review` reviews, revises and labels the
        chapter's scenes together once all are drafted.
        """
        max_tokens = self._scene_max_tokens(target_words)
        last_error = ""
        parsed = None
        for _attempt in range(3):
            request = prompt
            if last_error:
                request += (
                    f"\n\nYour previous response could not be used: {last_error}. "
                    "Write the scene again as plain prose with speaker markers."
                )
            raw = self._complete_scene(request, max_tokens)
            try:
                parsed = self._blocks_from_draft(
                    raw, cast, character_names, narration_speaker, present_names
                )
                break
            except ValueError as exc:
                last_error = str(exc)
        if parsed is None:
            raise ValueError(
                f"could not get a usable draft for scene {index + 1} "
                f"after 3 attempts: {last_error}"
            )
        blocks, prose, notes = parsed
        if defer_review:
            deferred: Dict[str, Any] = {"stage": "drafted"}
            if notes:
                deferred["speaker_notes"] = notes
            return blocks, prose, deferred
        review = None
        if self.config.review_enabled:
            self._say(f"Reviewing scene {index + 1}")
            blocks, prose, review = self._review_scene(
                prompt, prose, blocks, card, target_words, cast,
                character_names, narration_speaker, present_names,
            )
        if notes:
            review = dict(review or {})
            # A kept revision records its own notes; otherwise the draft's.
            review.setdefault("speaker_notes", notes)
        if self.config.review_enabled and self.config.cut_pass:
            self._say(f"Cutting padding from scene {index + 1}")
            blocks, prose, cut = self._cut_pass(
                prose, blocks, card, target_words, cast, character_names,
                narration_speaker, present_names,
            )
            if cut:
                review = dict(review or {})
                review["cuts"] = cut
        self._say(f"Labelling emotions in scene {index + 1}")
        blocks = self._label_emotions(blocks)
        return blocks, prose, review

    def _blocks_from_draft(
        self,
        raw: str,
        cast: CastIndex,
        character_names: set[str],
        narration_speaker: str,
        present_names: List[str],
    ) -> tuple[List[Dict[str, Any]], str, List[str]]:
        """Turn one model response into validated blocks plus the marked-up prose.

        Plain prose with speaker markers is the normal format. A JSON
        ``{"blocks": [...]}`` response (the older format) is accepted too.
        """
        stripped = strip_code_fences(raw).strip()
        if stripped.startswith("{"):
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"response looks like broken JSON ({exc}); write plain prose") from exc
            if isinstance(payload, dict) and "blocks" in payload:
                blocks = _validate_scene_blocks(payload, character_names, narration_speaker)
                return blocks, _blocks_to_prose(blocks), []
            raise ValueError("response was JSON; write plain prose")
        prose = clean_draft(raw)
        if not prose.strip():
            raise ValueError("the response was empty")
        reason = refusal_reason(prose)
        if reason:
            location = getattr(self, "_log_location", None) or ()
            log_event(self.state.root, "refusal", f"response {reason}", *location)
            raise ValueError(
                f"the response {reason}. Write only the scene itself as story prose, "
                "with no notes, refusals or comments to the reader"
            )
        result = parse_prose(prose, cast)
        if not result.blocks:
            raise ValueError("the response had no story text")
        if result.unresolved:
            labels = self._label_speakers(result, cast, present_names)
            resolve_unresolved(result, labels, cast)
        if not text_preserved(prose, result.blocks, cast):
            raise ValueError("internal parse error: text was not preserved")
        blocks = _validate_scene_blocks(
            {"blocks": result.blocks}, character_names, narration_speaker
        )
        return blocks, prose, result.notes

    def _label_speakers(
        self, result: Any, cast: CastIndex, present_names: List[str]
    ) -> Dict[int, str]:
        """Ask the model who speaks the lines the parser couldn't attribute."""
        candidates = [n for n in present_names if n in cast.names] or list(cast.names)
        if not candidates:
            return {}
        lines = []
        for number, block_index in enumerate(result.unresolved, start=1):
            paragraph = result.paragraphs[block_index]
            previous = ""
            for earlier in range(block_index - 1, -1, -1):
                if result.paragraphs[earlier] != paragraph:
                    previous = result.paragraphs[earlier]
                    break
            quote = result.blocks[block_index]["text"]
            lines.append(
                f'{number}. Line: "{quote}"\n   Paragraph: {paragraph}'
                + (f"\n   Paragraph before it: {previous}" if previous else "")
            )
        prompt = (
            "Who speaks each numbered line of dialogue below?\n"
            "Choose each speaker from exactly these names: "
            + ", ".join(candidates)
            + ". Answer \"unknown\" if the text doesn't make it clear.\n\n"
            + "\n".join(lines)
            + '\n\nRespond with JSON: {"speakers": [{"line": 1, "speaker": "<name or unknown>"}]}'
        )
        try:
            payload = (self._speaker_llm or self.llm).complete_json(
                prompt, max_tokens=64 + 24 * len(lines), temperature=0.1
            )
        except (LLMError, ValueError, TypeError):
            return {}
        if not isinstance(payload, dict) or not isinstance(payload.get("speakers"), list):
            return {}
        labels: Dict[int, str] = {}
        for item in payload["speakers"]:
            if not isinstance(item, dict):
                continue
            line = item.get("line")
            speaker = item.get("speaker")
            if isinstance(line, int) and 1 <= line <= len(result.unresolved) and isinstance(speaker, str):
                if speaker.strip().casefold() != "unknown":
                    labels[result.unresolved[line - 1]] = speaker
        return labels

    def _scene_checks(
        self,
        blocks: List[Dict[str, Any]],
        card: Dict[str, Any],
        target_words: int,
        present_count: int,
    ) -> List[str]:
        """Measurable problems in a drafted scene (empty list = passes)."""
        cfg = self.config
        patterns = prose_metrics.review_patterns(cfg)
        measured = prose_metrics.measure_blocks(
            "scene", {"0": {"blocks": blocks}}, cfg.avoid_phrases, patterns
        )
        issues: List[str] = []
        if measured.avoid_hits:
            issues.append(
                "Remove these banned phrases and any variant of them: "
                + ", ".join(sorted(measured.avoid_hits))
            )
        if measured.words >= 150:
            for name, _pattern, limit in patterns:
                rate = measured.per_1k(measured.pattern_hits.get(name, 0))
                if rate <= limit:
                    continue
                if name == "filter_words":
                    issues.append(
                        f"Too many filter phrases (I felt, I saw, I realized, I could see...): "
                        f"{rate:.1f} per 1000 words. State things directly instead."
                    )
                elif name == "similes":
                    issues.append(
                        f"Too many 'like a' comparisons ({rate:.1f} per 1000 words). "
                        "Keep at most one or two, quick and everyday."
                    )
                else:
                    issues.append(
                        f"Too many '{name}' matches ({rate:.1f} per 1000 words, limit "
                        f"{limit:g}). Rewrite those sentences."
                    )
        for run in prose_metrics.thought_runs(measured.narration_stretches, cfg.thought_run_max)[:2]:
            issues.append(
                f"Thoughts stall the action at: '{run}...'. Cut that run of thoughts "
                "to one line and move on to what happens."
            )
        feelings = prose_metrics.repeated_feelings(measured.narration_text, cfg.feeling_repeat_max)
        for word, count in sorted(feelings.items(), key=lambda item: -item[1])[:2]:
            issues.append(
                f"The narration names the feeling '{word}' {count} times. "
                "Show it once, then move on."
            )
        earlier = getattr(self, "_earlier_ngrams", None)
        if cfg.cross_chapter_repeats and earlier:
            for gram, count in prose_metrics.repeats_from_earlier(measured.narration_text, earlier):
                issues.append(
                    f"The phrase '{gram}' was already used {count} times in earlier "
                    "chapters; say it differently or cut it."
                )
        solo = present_count < 2
        quiet = str(card.get("kind", "")).lower() == "sequel" or str(
            card.get("interiority", "")
        ).lower() == "high"
        if not solo and not quiet and measured.dialogue_share < cfg.min_scene_dialogue:
            issues.append(
                f"Only {measured.dialogue_share * 100:.0f}% of the scene is spoken. "
                "Let the characters talk, argue and react out loud; cut inner thoughts."
            )
        if measured.words > target_words * 1.6:
            issues.append(
                f"The scene runs {measured.words} words for a {target_words}-word target. "
                "Cut repetition and padding."
            )
        for gram, count in prose_metrics.repeated_ngrams([measured.narration_text], top=3):
            if count >= 3:
                issues.append(f"The phrase '{gram}' repeats {count} times; vary or cut it.")
        return issues

    def _critique(self, prose: str, card: Dict[str, Any]) -> List[str]:
        """One short editor pass on a scene; returns concrete problems."""
        card_text = "; ".join(
            f"{k}: {v}" for k, v in card.items()
            if k in ("summary", "pov_goal", "opposition", "turn", "ends_with") and v
        )
        prompt = (
            "You are a demanding fiction editor. Review this scene draft.\n"
            f"Point of view: {self.config.pov}\n"
            f"What the scene must do: {card_text}\n\n"
            "Scene ([Name] markers show who speaks):\n"
            + prose
            + """

Respond with JSON: {"issues": [{"quote": "...", "problem": "..."}, ...]}
List at most 4 concrete problems, only real ones, for example: the narrator repeats a feeling or explains a joke; thoughts stall the action; other characters don't push back or act; a line contradicts the scene card; the ending resolves something the next scene needs.
"quote" must copy, word for word, the sentence from the scene the problem is about. Only for a problem with the whole scene (its goal or turn is missing) leave "quote" empty.
Return {"issues": []} if the scene works."""
        )
        try:
            payload = self.review_llm.complete_json(
                prompt, max_tokens=640, temperature=self.config.json_temperature
            )
        except (LLMError, ValueError, TypeError):
            return []
        if not isinstance(payload, dict) or not isinstance(payload.get("issues"), list):
            return []
        return quoted_issues(payload["issues"][:6], prose)[:4]

    def _review_scene(
        self,
        prompt: str,
        prose: str,
        blocks: List[Dict[str, Any]],
        card: Dict[str, Any],
        target_words: int,
        cast: CastIndex,
        character_names: set[str],
        narration_speaker: str,
        present_names: List[str],
    ) -> tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
        """Check a scene and revise it while that measurably helps."""
        cfg = self.config
        present_count = len(set(present_names))
        checks = self._scene_checks(blocks, card, target_words, present_count)
        issues = list(checks)
        if cfg.llm_critique:
            issues += self._critique(prose, card)
        review: Dict[str, Any] = {"issues": list(issues), "revisions": 0}
        rounds = 0
        while issues and rounds < cfg.max_revisions:
            rounds += 1
            request = (
                prompt
                + "\n\nDRAFT TO REVISE\n"
                + prose
                + "\n\nRevise the draft above to fix these problems:\n- "
                + "\n- ".join(issues)
                + "\nKeep the same events and roughly the same length. Keep the "
                "speaker markers. Return only the revised scene."
            )
            try:
                raw = self._complete_scene(request, self._scene_max_tokens(target_words))
                new_blocks, new_prose, _notes = self._blocks_from_draft(
                    raw, cast, character_names, narration_speaker, present_names
                )
            except (LLMError, ValueError):
                break  # keep the draft: a failed revision must not stop the run
            new_checks = self._scene_checks(new_blocks, card, target_words, present_count)
            old_words = sum(len(b["text"].split()) for b in blocks)
            new_words = sum(len(b["text"].split()) for b in new_blocks)
            # Keep the draft if the revision fails more checks or guts the scene.
            if len(new_checks) > len(checks) or new_words < old_words * 0.4:
                break
            blocks, prose, checks = new_blocks, new_prose, new_checks
            review["revisions"] = rounds
            review["speaker_notes"] = list(_notes)
            issues = list(checks)
        review["remaining"] = checks
        return blocks, prose, review

    def _label_emotions(self, blocks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Label every block with a palette emotion and intensity (one call per 60 blocks)."""
        cfg = self.config
        if not cfg.label_emotions or not blocks:
            return blocks
        dialogue_palette = tuple(cfg.tts_emotions)
        narration_palette = tuple(cfg.narration_emotions)
        labelled = [dict(block) for block in blocks]
        for start in range(0, len(labelled), 60):
            chunk = labelled[start:start + 60]
            lines = []
            for offset, block in enumerate(chunk):
                who = f"[{block['speaker']}]" if block["kind"] == "dialogue" else "(narration)"
                text = block["text"] if len(block["text"]) <= 220 else block["text"][:217] + "..."
                lines.append(f"{start + offset}. {who} {text}")
            prompt = (
                "Label how each numbered line of an audiobook script should be performed.\n"
                f"Spoken lines use one of: {', '.join(dialogue_palette)}.\n"
                f"Narration uses one of: {', '.join(narration_palette)} (keep narration mostly neutral).\n"
                "Intensity is low or high. Keep a character's emotion steady until the "
                "scene gives a reason to change it; don't flip between lines.\n\n"
                + "\n".join(lines)
                + '\n\nRespond with JSON: {"labels": [{"i": 0, "emotion": "neutral", "intensity": "low"}, ...]} with one entry per line.'
            )
            try:
                payload = self.llm.complete_json(
                    prompt, max_tokens=64 + 20 * len(chunk), temperature=0.1
                )
            except (LLMError, ValueError, TypeError):
                continue
            if not isinstance(payload, dict) or not isinstance(payload.get("labels"), list):
                continue
            for item in payload["labels"]:
                if not isinstance(item, dict):
                    continue
                i = item.get("i")
                if not isinstance(i, int) or not start <= i < start + len(chunk):
                    continue
                block = labelled[i]
                palette = dialogue_palette if block["kind"] == "dialogue" else narration_palette
                block["emotion"] = to_palette(item.get("emotion"), palette)
                block["intensity"] = to_intensity(item.get("intensity"))
        return labelled

    # ------------------------------------------------------------------
    # Chapter plan (adaptive planning): scene cards made just in time
    # ------------------------------------------------------------------

    def plan_chapter(
        self,
        book: int,
        chapter: int,
        outline: Dict[str, Any],
        bible: Optional[Dict[str, Any]],
        ledger: Optional[Dict[str, Any]] = None,
        prior_summaries: Optional[Dict[int, str]] = None,
        threads_block: str = "",
        required_threads: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Create (or re-read) the scene cards for one chapter.

        Made right before the chapter is written, from the chapter's outline
        entry, the next chapter (so this one sets it up), what actually
        happened so far (summaries) and the current continuity ledger.
        Saved to ``chapters/chapter_NN.plan.json`` as ``{"scenes": [...]}``.

        *threads_block* lists the open threads and set-ups by ID (see
        :mod:`storyai.threads`); each card may name the IDs it ``advances``
        or ``resolves``. Every ID in *required_threads* (overdue, or due to
        be resolved now) must appear in some card; a plan that misses one is
        retried, and if the model still can't manage it the plan is accepted
        without the requirement and the miss is logged.
        """
        if self.state.is_done("write", book, chapter, "plan"):
            path = self.state.step_path("write", book, chapter, "plan")
            return json.loads(path.read_text(encoding="utf-8"))
        from storyai.planner import compact_cast, normalize_targets

        chapters = outline["chapters"]
        entry = chapters[chapter - 1]
        upcoming = chapters[chapter] if chapter < len(chapters) else None
        target = _positive_int(entry.get("target_words")) or self.config.words_per_chapter
        prior_summaries = prior_summaries or {}
        recent = [
            f"Chapter {num}: {prior_summaries[num]}"
            for num in range(max(1, chapter - 3), chapter)
            if prior_summaries.get(num)
        ]
        earlier_count = max(0, chapter - 4)
        narration_speaker = _first_person_protagonist(self.config, bible) or "narrator"
        pov = narration_speaker if narration_speaker != "narrator" else "the viewpoint character"
        # Scenes stay at or under _MAX_SCENE_WORDS so a scene, its revision
        # prompt and its output fit the model's context.
        min_scenes = max(1 if target < 1200 else 2, -(-target // _MAX_SCENE_WORDS))
        max_scenes = max(min_scenes, min(6, round(target / 600)))
        interiority_rule = _INTERIORITY_RULES.get(
            self.config.interiority, _INTERIORITY_RULES["medium"]
        )
        head = (
            f"Plan the scenes of chapter {chapter} (about {target} words).\n\n"
            f"Genre: {self.config.genre}\nPoint of view: {pov} (first person)\n"
            if narration_speaker != "narrator" else
            f"Plan the scenes of chapter {chapter} (about {target} words).\n\n"
            f"Genre: {self.config.genre}\n"
        )
        build = lambda budget: head + (  # noqa: E731 - rebuilt per ledger budget

            "\nCast:\n" + compact_cast(bible)
            + "\n\nThis chapter (from the outline):\n" + json.dumps(entry, ensure_ascii=False)
            + (
                "\n\nNext chapter (set it up, don't play it out):\n"
                + json.dumps(
                    {k: upcoming.get(k) for k in ("title", "summary", "purpose") if upcoming.get(k)},
                    ensure_ascii=False,
                )
                if upcoming else "\n\nThis is the last chapter of the book."
            )
            + "\n\nWhat actually happened so far"
            + (f" ({earlier_count} earlier chapters not shown)" if earlier_count else "")
            + ":\n" + ("\n".join(recent) if recent else "Nothing yet; this is the start of the book.")
            + "\n\nContinuity ledger (current facts, open threads, jokes already used):\n"
            + (ledger_text(ledger, budget) if ledger else "{}")
            + f"""

Respond with a JSON object: {{"scenes": [{min_scenes} to {max_scenes} scene objects, in order]}}
Each scene object MUST have:
- "kind": "scene" (a goal meets opposition and ends in a turn) or "sequel" (a short, quieter reaction that ends in a decision). Mostly scenes; a sequel only after a big turn.
- "summary": 1-2 sentences: who does what, where, and what goes wrong or changes
- "pov_goal": what {pov} wants in this scene
- "opposition": who or what gets in the way (other characters should want things too)
- "turn": what changes or goes wrong by the end
- "characters": names of the characters who appear, exactly as in the cast list
- "location": where it happens
- "interiority": {interiority_rule}
- "target_words": this scene's length; the scenes add up to about {target} words
- "ends_with": the line of action or tension the scene ends on
- "advances" and "resolves": lists of thread IDs (like "T3") from the open threads below that this scene moves forward or settles; empty lists if none
Scenes connect by cause and effect. Don't reuse jokes or situations from the ledger. Don't resolve open threads early unless this chapter's summary does or the thread list says it must be resolved now."""
            + ("\n\nOpen threads and set-ups (IDs):\n" + threads_block if threads_block else "")
        )
        prompt = fit_prompt(self.llm, build, 2048, budgets=(12000, 8000, 5000, 2500, 1200))
        required = [str(t) for t in required_threads]

        def validate(obj: Any) -> None:
            _validate_chapter_plan(obj, max_scenes)
            if required:
                named = set()
                for card in obj["scenes"]:
                    for key in ("advances", "resolves"):
                        named.update(_thread_ids(card.get(key)))
                missing = [t for t in required if t not in named]
                if missing:
                    raise ValueError(
                        "these threads must be advanced or resolved in this chapter: "
                        + ", ".join(missing)
                    )

        try:
            payload = self.llm.complete_json(
                prompt,
                schema_validator=validate,
                max_tokens=2048,
                temperature=self.config.plan_temperature,
                min_p=self.config.plan_min_p,
            )
        except LLMError as exc:
            # Second try: no thread requirement and a much shorter ledger.
            if required:
                log_event(
                    self.state.root, "threads",
                    "chapter plan could not place required threads " + ", ".join(required),
                    book, chapter,
                )
            log_event(
                self.state.root, "fallback",
                f"chapter plan retried with less context: {exc}"[:200], book, chapter,
            )
            payload = self.llm.complete_json(
                build(1200),
                schema_validator=lambda obj: _validate_chapter_plan(obj, max_scenes),
                max_tokens=2048,
                temperature=self.config.plan_temperature,
                min_p=self.config.plan_min_p,
            )
        characters = bible.get("characters", []) if isinstance(bible, dict) else []
        cast = CastIndex.from_characters(
            characters if isinstance(characters, list) else [], narration_speaker
        )
        scenes = []
        for card in payload["scenes"]:
            card = dict(card)
            card["kind"] = "sequel" if str(card.get("kind", "")).strip().lower() == "sequel" else "scene"
            level = str(card.get("interiority", "")).strip().lower()
            level = level if level in _INTERIORITY else "low"
            if self.config.interiority == "light" and level == "high":
                level = "medium"  # light interiority: no long reflection at all
            card["interiority"] = level
            for key in ("advances", "resolves"):
                card[key] = _thread_ids(card.get(key))
            names = card.get("characters") if isinstance(card.get("characters"), list) else []
            resolved = [cast.resolve(str(n)) for n in names]
            card["characters"] = list(dict.fromkeys(n for n in resolved if n))
            card["target_words"] = _positive_int(card.get("target_words")) or target // len(payload["scenes"])
            scenes.append(card)
        low = max(150, int(target * 0.12))
        high = min(_MAX_SCENE_WORDS, max(low, int(target * 0.8)) if len(scenes) > 1 else max(low, target))
        for card, words in zip(scenes, normalize_targets(
            [c["target_words"] for c in scenes], target, low, high
        )):
            card["target_words"] = max(50, words)
        plan = {"scenes": scenes}
        write_json(self.state.step_path("write", book, chapter, "plan"), plan)
        self.state.mark_done("write", book, chapter, "plan")
        return plan

    def write_chapter_from_beats(
        self,
        book: int,
        chapter: int,
        beats: List[str],
        bible: Optional[Dict[str, Any]],
        prior_summaries: Optional[Dict[int, str]] = None,
    ) -> str:
        """Milestone-2 tuning mode: write a chapter from hand-written beats.

        Same scene loop as :meth:`write_chapter`, but the beats come from a
        hand-written list (no outline needed). Builds a synthetic outline
        entry and delegates.
        """
        outline_entry = {
            "number": chapter,
            "title": "Tuning chapter",
            "summary": "",
            "beats": list(beats),
        }
        return self.write_chapter(
            book, chapter, outline_entry, bible, prior_summaries or {}
        )

    # ------------------------------------------------------------------
    # Post-chapter steps
    # ------------------------------------------------------------------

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

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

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


def _load_scene_sidecar(path: Path, chapter_path: Path) -> List[int]:
    """Load and validate a scene-progress sidecar, failing loudly on corruption.

    A corrupt sidecar must never silently fall back to an empty list: that
    would restart the scene loop and duplicate the text already on disk in
    the chapter file. Raises ``RuntimeError`` (naming both files and the
    delete-both remedy) when the sidecar is not valid JSON, not a list, or
    contains a non-integer index (bools are rejected too) or duplicate
    indices. Index *range* is checked by the caller, which knows the beat
    count; all of these checks happen before any LLM call or write.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"scene sidecar {path} is corrupt: {exc}; cannot resume safely. "
            f"To fix, delete both the sidecar ({path}) and the chapter file "
            f"({chapter_path}) and rerun."
        ) from exc
    if not isinstance(data, list):
        raise RuntimeError(
            f"scene sidecar {path} is corrupt: expected a JSON list of scene "
            f"indices, got {type(data).__name__}; cannot resume safely. To "
            f"fix, delete both the sidecar ({path}) and the chapter file "
            f"({chapter_path}) and rerun."
        )
    for position, value in enumerate(data):
        if isinstance(value, bool) or not isinstance(value, int):
            raise RuntimeError(
                f"scene sidecar {path} is corrupt: entry {position} must be "
                f"an integer scene index, got {value!r}; cannot resume "
                f"safely. To fix, delete both the sidecar ({path}) and the "
                f"chapter file ({chapter_path}) and rerun."
            )
    duplicates = sorted({value for value in data if data.count(value) > 1})
    if duplicates:
        raise RuntimeError(
            f"scene sidecar {path} is corrupt: duplicate scene indices "
            f"{duplicates}; cannot resume safely. To fix, delete both the "
            f"sidecar ({path}) and the chapter file ({chapter_path}) and "
            f"rerun."
        )
    return data
