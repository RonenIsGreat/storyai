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

1. **Style rules** — point of view, tense, tone and the ``avoid_phrases``
   list from the config. The config has no ``tense`` field, so when it is
   absent (or blank) the writer defaults to **past tense**.
2. **Characters in this scene** — the bible entries for *only* the
   characters whose name appears (case-insensitive substring) in the beat
   text. If none match, the section says so explicitly.
3. **Earlier chapters** — one line per earlier chapter in this book, taken
   from the caller-supplied ``prior_summaries`` mapping.
4. **Continuation** — the last ~800 words of the text written so far,
   verbatim (trimmed to a word boundary by construction), or a "start of the
   chapter" note when nothing has been written yet.
5. **The beat** — the scene to write.
6. **Target length** — ``words_per_chapter // len(beats)`` words.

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
from typing import Any, Dict, List, Optional

import yaml

from storyai.config import Config
from storyai.emotions import normalize_emotion
from storyai.llm import LLMClient, strip_code_fences
from storyai.state import RunState, atomic_write, write_json

__all__ = ["Writer", "load_beats_yaml"]

#: Number of trailing words carried into the continuation section of a scene
#: prompt.
_TAIL_WORDS = 800

#: The five required top-level keys of a continuity ledger.
LEDGER_KEYS = ("locations", "knowledge", "injuries", "items", "relationships")
SCENE_BLOCKS_VERSION = 1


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
        raw_emotion = block.get("emotion")
        emotion = normalize_emotion(raw_emotion)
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
            "scene_break": index == 0 or block["break_before"],
            "emotion": block["emotion"],
        }
        for index, block in enumerate(blocks)
    ]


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


class Writer:
    """Writes chapters scene-by-scene and maintains the continuity ledger.

    *config*, *state* and *llm* are injectable so tests can point the writer
    at a temp output tree and a mocked LLM.
    """

    def __init__(self, config: Config, state: RunState, llm: LLMClient) -> None:
        self.config = config
        self.state = state
        self.llm = llm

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

    def _matching_characters(self, beat: str, bible: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Bible characters whose name appears in *beat* (case-insensitive)."""
        beat_lower = beat.lower()
        characters = bible.get("characters", []) if isinstance(bible, dict) else []
        if not isinstance(characters, list):
            characters = []
        matched: List[Dict[str, Any]] = []
        for character in characters:
            if not isinstance(character, dict):
                continue
            name = character.get("name")
            if isinstance(name, str) and name.strip() and name.lower() in beat_lower:
                matched.append(character)
        return matched

    @staticmethod
    def _format_character(character: Dict[str, Any]) -> str:
        name = character.get("name", "?")
        role = character.get("role", "")
        voice = character.get("voice_description", "")
        if role:
            return f"{name} ({role}): {voice}"
        return f"{name}: {voice}"

    def _scene_prompt(
        self,
        beat: str,
        bible: Optional[Dict[str, Any]],
        prior_summaries: Dict[int, str],
        chapter_num: int,
        existing_text: str,
        target_words: int,
    ) -> str:
        """Build the per-scene prompt (see module docstring for the parts)."""
        cfg = self.config

        # 1. Style rules. The config has no tense field; default to past tense.
        tense = getattr(cfg, "tense", None)
        if not isinstance(tense, str) or not tense.strip():
            tense = "past tense"
        phrases = ", ".join(cfg.avoid_phrases) if cfg.avoid_phrases else "(none)"
        style = (
            "STYLE RULES\n"
            f"- Point of view: {cfg.pov}\n"
            f"- Tense: {tense}\n"
            f"- Tone: {cfg.tone}\n"
            f"- Never use these phrases: {phrases}"
        )

        # 2. Characters named in this beat only.
        matched = self._matching_characters(beat, bible)
        if matched:
            characters_block = "\n".join(
                self._format_character(c) for c in matched
            )
        else:
            characters_block = "No named characters in this beat."

        # 3. Earlier chapters in this book (one line each).
        earlier_lines = [
            f"Chapter {num}: {prior_summaries[num]}"
            for num in range(1, chapter_num)
            if num in prior_summaries and prior_summaries[num]
        ]
        earlier_block = (
            "\n".join(earlier_lines) if earlier_lines else "No earlier chapters in this book."
        )

        # 4. Continuation: the last ~800 words written so far, verbatim.
        if existing_text.strip():
            continuation = (
                "Continue from exactly here (do not repeat this text):\n"
                + self._tail(existing_text)
            )
        else:
            continuation = "This is the start of the chapter."

        characters = bible.get("characters", []) if isinstance(bible, dict) else []
        character_names = [
            character["name"]
            for character in characters
            if isinstance(character, dict)
            and isinstance(character.get("name"), str)
            and character["name"].strip()
        ]
        narration_speaker = _first_person_protagonist(cfg, bible) or "narrator"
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

        # 5. The beat. 6. Target length. Speaker metadata is generated
        # together with the scene so the TTS script needs no later inference.
        return (
            style
            + "\n\n"
            + "CHARACTERS IN THIS SCENE\n"
            + characters_block
            + "\n\n"
            + "EARLIER CHAPTERS\n"
            + earlier_block
            + "\n\n"
            + "CONTINUATION\n"
            + continuation
            + "\n\n"
            + "Write this scene:\n"
            + beat
            + "\n\n"
            + f"Target length: about {target_words} words."
            + "\n\n"
            + "Return ONLY a JSON object with this shape: "
            + '{"blocks":[{"kind":"narration|dialogue","speaker":"...",'
            + '"text":"...","break_before":true,"emotion":"neutral"}]}.\n'
            + "Use one block for each narration passage or spoken turn. "
            + "For dialogue, speaker must be exactly one of: "
            + ", ".join(character_names)
            + ". For narration, speaker must be exactly "
            + repr(narration_speaker)
            + ". Treat direct messages emitted by the game or system, including "
            + "announcements and text displayed in game windows, as dialogue "
            + "spoken by the matching game/system cast character. Use an exact "
            + "name from this list: "
            + (", ".join(game_speakers) if game_speakers else "the cast member identified as the game/system voice")
            + ". Keep Daniel's descriptions, reactions, and unspoken thoughts "
            + "as narration. Only words emitted by another character or the "
            + "game/system belong in dialogue blocks. Give every block a "
            + "concise free-form vocal delivery cue in its emotion field. "
            + "Describe the emotion and how it sounds (for example, "
            + "'angry, controlled and clipped' or 'desperate, breathless and "
            + "urgent'); do not choose from a fixed list. Use neutral only when "
            + "the delivery is genuinely neutral. Choose the delivery conveyed "
            + "by the words and context, not merely the subject matter. Keep one "
            + "cue per narration passage or spoken turn; split a passage if its "
            + "delivery clearly changes. "
            + "Dialogue text must not include the "
            + "outer quotation marks; the renderer adds them. Use break_before "
            + "to mark paragraph breaks; set it false when narration directly "
            + "continues around a spoken line, such as '"
            + '"Great," I said.'
            + "'. Preserve every word and punctuation in the scene."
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
    ) -> str:
        """Write one chapter, one scene per beat, crash-safe and resumable.

        Returns the full chapter text. On a completed chapter the existing
        text is returned without any LLM call.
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

        beats = outline_entry.get("beats")
        if not isinstance(beats, list) or not beats:
            raise ValueError("outline_entry must contain a non-empty 'beats' list")
        prior_summaries = prior_summaries or {}
        target_words = self.config.words_per_chapter // len(beats)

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
        return self._write_structured_chapter(
            book,
            chapter,
            beats,
            bible,
            prior_summaries,
            target_words,
        )

    def _write_structured_chapter(
        self,
        book: int,
        chapter: int,
        beats: List[str],
        bible: Optional[Dict[str, Any]],
        prior_summaries: Dict[int, str],
        target_words: int,
    ) -> str:
        """Generate tagged scene blocks and render Markdown + TTS together."""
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
            if not key.isdigit() or int(key) >= len(beats):
                raise RuntimeError(f"corrupt tagged scene artifact {blocks_path}: invalid scene key {key!r}")
            if not isinstance(record, dict) or set(record) != {"blocks"}:
                raise RuntimeError(f"corrupt tagged scene artifact {blocks_path}: invalid scene {key}")
            record["blocks"] = _validate_scene_blocks(
                {"blocks": record["blocks"]}, character_names, narration_speaker
            )

        if sidecar_path.is_file():
            completed = _load_scene_sidecar(sidecar_path, chapter_path)
            if any(index < 0 or index >= len(beats) for index in completed):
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

        def render_artifacts() -> tuple[str, dict]:
            markdown_scenes: List[str] = []
            tts_segments: List[Dict[str, Any]] = []
            for scene_index in range(len(beats)):
                record = scene_store.get(str(scene_index))
                if record is None:
                    continue
                blocks = record["blocks"]
                markdown_scenes.append(_render_blocks(blocks))
                tts_segments.extend(_tts_segments(blocks))
            markdown = "\n\n".join(text for text in markdown_scenes if text).strip()
            return markdown, {"segments": tts_segments, "source": "writer"}

        def persist() -> str:
            markdown, script = render_artifacts()
            atomic_write(chapter_path, markdown)
            if len(scene_store) == len(beats):
                write_json(script_path, script)
                self.state.mark_done("dialogue", book, chapter, "script")
            return markdown

        existing_text = persist() if scene_store else ""
        if completed != sorted(completed):
            raise RuntimeError(f"invalid scene completion state in {sidecar_path}")
        if completed:
            write_json(sidecar_path, completed)

        for index, beat in enumerate(beats):
            if index in completed:
                continue
            prompt = self._scene_prompt(
                beat, bible, prior_summaries, chapter, existing_text, target_words
            )
            prompt = (
                "Return only valid JSON matching the scene block format in the prompt.\n\n"
                + prompt
            )
            max_tokens = max(2048, int(target_words * 2.5 + 600))
            narration = narration_speaker
            raw = ""
            scene_blocks: Optional[List[Dict[str, Any]]] = None
            last_error = ""
            for attempt in range(3):
                request = prompt
                if last_error:
                    request += f"\n\nYour previous response was invalid: {last_error}. Return corrected JSON only."
                raw = self.llm.complete(
                    request, max_tokens=max_tokens, temperature=0.9
                ).strip()
                try:
                    payload = json.loads(strip_code_fences(raw))
                except json.JSONDecodeError as exc:
                    last_error = str(exc)
                    continue
                try:
                    scene_blocks = _validate_scene_blocks(
                        payload, character_names, narration
                    )
                    break
                except ValueError as exc:
                    last_error = str(exc)
            if scene_blocks is not None:
                scene_store[str(index)] = {"blocks": scene_blocks}
            else:
                raise ValueError(
                    f"could not get valid speaker-tagged scene {index + 1} "
                    f"after 3 attempts: {last_error}"
                )

            # Canonical structured data goes first. Markdown and TTS are
            # reproducible from it if the process stops during these writes.
            write_json(blocks_path, scene_store)
            completed.append(index)
            write_json(sidecar_path, completed)
            existing_text = persist()

        write_json(sidecar_path, list(range(len(beats))))
        self.state.mark_done("write", book, chapter, "chapter")
        return existing_text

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
        text = self.llm.complete(prompt, temperature=0.5).strip()
        self._write_text_step("write", book, chapter, "summary", text)
        return text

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

            previous_block = json.dumps(
                previous or {key: [] for key in LEDGER_KEYS},
                indent=2,
                ensure_ascii=False,
            )
            prompt = (
                "Update the continuity ledger after a new chapter.\n\n"
                "Previous ledger (the latest known state):\n"
                + previous_block
                + "\n\nNew chapter text:\n"
                + chapter_text
                + "\n\nReturn only a compact JSON change set with exactly two "
                "top-level keys: add and remove. Each must contain exactly "
                "these five list keys: locations, knowledge, injuries, items, "
                "relationships. Use this shape: "
                '{"add":{"locations":[],"knowledge":[],"injuries":[],'
                '"items":[],"relationships":[]},"remove":{"locations":[],'
                '"knowledge":[],"injuries":[],"items":[],"relationships":[]}}. '
                "Add only new or changed facts from this chapter; do not repeat "
                "unchanged facts. To change or retire a fact, put its exact "
                "existing entry in remove and its replacement, if any, in add. "
                "Only remove facts that are contradicted, resolved, lost, or no "
                "longer true. Each list entry must be a string or an object."
            )
            delta = self.llm.complete_json(
                prompt,
                schema_validator=_validate_ledger_delta,
                max_tokens=2048,
            )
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

    def book_summary(self, book: int) -> str:
        """Summarize the whole book in one paragraph (is_done guarded).

        Reads the per-chapter ``.summary.md`` sidecars, asks the LLM for one
        paragraph, saves it to ``book_XX/book_summary.md`` and returns it.
        """
        if self.state.is_done("write", book, 0, "book_summary"):
            path = self.state.step_path("write", book, 0, "book_summary")
            return path.read_text(encoding="utf-8").strip()

        lines: List[str] = []
        for chapter in range(1, self.config.chapters_per_book + 1):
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
        text = self.llm.complete(prompt, temperature=0.7).strip()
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
    """Light ledger check: 5 required keys, each a list of strings/objects."""
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object, got " + type(obj).__name__)
    for key in LEDGER_KEYS:
        if key not in obj:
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
    """Validate a compact ledger change set returned by the LLM."""
    if not isinstance(obj, dict) or set(obj) != {"add", "remove"}:
        raise ValueError("expected an object with exactly 'add' and 'remove'")
    for operation in ("add", "remove"):
        changes = obj[operation]
        if not isinstance(changes, dict) or set(changes) != set(LEDGER_KEYS):
            raise ValueError(
                f"{operation} must contain exactly these keys: "
                + ", ".join(LEDGER_KEYS)
            )
        for key in LEDGER_KEYS:
            entries = changes[key]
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
        removals = delta["remove"][key]
        additions = delta["add"][key]
        ledger[key] = [entry for entry in ledger[key] if entry not in removals]
        for entry in additions:
            if entry not in ledger[key]:
                ledger[key].append(entry)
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
