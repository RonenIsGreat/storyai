"""The scene prompt: what the writer model sees for every scene.

:class:`ScenePromptMixin` (mixed into :class:`storyai.writer.Writer`) builds
the per-scene prompt from these labeled parts, and only these:

1. **Style rules**: point of view, tense (``config.tense``, default past
   tense), tone, the ``avoid_phrases`` list, the book's overused phrases and
   a sample of the narration voice to match.
2. **Scene craft**: give the POV character a goal and an obstacle, let other
   characters push back, aim for ``config.dialogue_share`` spoken words,
   keep thoughts short, and the scene card's interiority level.
3. **Characters in this scene**: character cards (personality, wants, fears,
   arc, how they talk, and their current state from the ledger; not the TTS
   voice description) for the characters the scene card, the chapter
   summary or the end of the text so far mention, plus the first-person
   POV character.
4. **Earlier chapters**: the last few chapter summaries in full, older ones
   shortened, and the most related earlier scenes from any book.
5. **This chapter**: title, summary, "scene N of M" and the jokes and
   images already used.
6. **Continuation**: the last ~800 words written so far, verbatim.
7. **The scene** to write and its card, then **what comes next** (the next
   scene's summary or opening, or an end-of-chapter hook note).
8. **Target length** (60-130% of the scene's target, "never pad") and the
   output format (plain prose with ``[Name]`` speaker markers).

When the full prompt would leave too little of the context for the scene
and a revision of it, the least important parts are left out step by step
(:data:`_TRIM_LEVELS`).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from storyai import memory as scene_memory
from storyai.budget import fits, shorten_words
from storyai.config import Config
from storyai.dialogue_parse import is_window_character
from storyai.metrics import canon_text
from storyai.progress import log_event

#: Number of trailing words carried into the continuation section of a scene
#: prompt.
_TAIL_WORDS = 800

#: Trailing words of the chapter so far that are scanned for character names,
#: so a character already in the ongoing scene keeps their card.
_PRESENCE_TAIL_WORDS = 300

#: A scene may land anywhere in this fraction range of its word target.
_LENGTH_RANGE = (0.6, 1.3)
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
#: Interiority guidance per scene card level.
_INTERIORITY = {
    "low": "Keep thoughts to a line or two in the whole scene; stay in action and dialogue.",
    "medium": "A few short thoughts are fine, each leading straight to what happens next.",
    "high": "One short reflective paragraph is fine; it must end with a decision.",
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


class ScenePromptMixin:
    """Scene prompts for :class:`storyai.writer.Writer` (see module docstring)."""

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
        canon = canon_text(cfg)
        if canon:
            style_lines.append("- Fixed names, always exactly these words: " + canon)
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
            "- The reader never sees the [Name] markers, so the prose itself must "
            "show who speaks. When three or more people are in the scene, every "
            "spoken line gets a 'said' or a short action by the speaker in the same "
            "paragraph. With two people, tag at least every third line.",
            f"- {pov_name} drives the scene: tries things, makes choices and acts, "
            "not only reacts while others push him around.",
            f"- Name a character in narration only once {pov_name} knows the name "
            "(they say it, someone else does, or a window shows it). Before that, "
            "describe them ('the guy in gold armor').",
            "- Keep every name the same once it is used: characters, classes, skills, "
            "items, places. Never switch one for a similar word.",
            "- Never kill, maim or permanently remove a named character unless the "
            "scene card says so. Danger can come close; the death needs the card.",
            "- Every surprise must make sense when it happens: if something attacks, "
            "show where it came from; if something appears, show what it is.",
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
        window_speakers = [
            character["name"]
            for character in characters
            if is_window_character(character) and isinstance(character.get("name"), str)
        ]
        game_speakers = window_speakers + [
            character["name"]
            for character in characters
            if isinstance(character, dict)
            and isinstance(character.get("name"), str)
            and character["name"] not in window_speakers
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
        if window_speakers:
            system = window_speakers[0]
            format_lines.append(
                f"Game windows, notifications, achievements and rewards are {system}'s "
                f"lines: put each window on its own line as [{system}] \"...\" and write "
                "out exactly what the window says, never only that a window appeared. "
                "A window has a short title, then the facts (class, stats, numbers, "
                "rules, the reward and its catch), often ending on a dry, snarky "
                f"one-line remark in {system}'s voice. Example: [{system}] \"Achievement "
                "unlocked: First Blood (Yours). You were hit before you hit anything. "
                "Reward: a bronze box. It is empty. That's the reward.\" "
                f"Then {pov_name} reacts. Earlier windows show in the text as lines starting "
                "with '>'; write new ones with the marker, not with '>'."
            )
        elif game_speakers:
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

    @staticmethod
    def _scene_max_tokens(target_words: int) -> int:
        # Prose runs ~1.4 tokens per word; budget for the top of the range.
        return max(1536, int(target_words * _LENGTH_RANGE[1] * 1.6 + 400))
