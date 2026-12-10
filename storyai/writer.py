"""Writer: drafts each chapter scene by scene and reviews it.

:class:`Writer` combines:

- :class:`~storyai.scene_prompt.ScenePromptMixin`: the scene prompt;
- :class:`~storyai.chapter_plan.ChapterPlanMixin`: the chapter's scene cards;
- :class:`~storyai.ledger.ContinuityMixin`: summaries and the ledger;
- :class:`~storyai.revision.RevisionMixin`: the review cycles;

and itself holds the chapter loop: draft every scene (plain prose with
``[Name]`` speaker markers, parsed into speaker-tagged blocks in code, with
refusals and notes to the reader rejected), then review the chapter in
batches (:meth:`~storyai.revision.RevisionMixin._batch_review`), then the
chapter audit and quality bar, then render the chapter Markdown and the TTS
script from the same blocks (``chapters/chapter_NN.blocks.json``). Every
step writes its artifact atomically and records completion in the run
state (see :mod:`storyai.state`), so a rerun resumes by re-reading what is
already on disk instead of calling the model again.

Mid-chapter resume
------------------
- If the chapter step is done, the existing chapter text is returned.
- A scene sidecar (``chapter_NN.scenes.json``, the drafted scene indices) is
  validated read-only (:func:`_load_scene_sidecar`) before any model call;
  recorded scenes are skipped and the rest are drafted. A corrupt sidecar,
  out-of-range or duplicate indices, or a sidecar that claims scenes the
  blocks file lacks raise ``RuntimeError`` naming the files.
- Each scene's review stage (``drafted``, ``reviewed``, ``done``) is saved
  in its record, so the batched review resumes at the right scene.

Scene-write ordering: the blocks file (and chapter Markdown) is written
BEFORE the sidecar records the scene, so a crash in between re-drafts at
most one scene; the inverse order could silently drop a scene. Pinned by
``test_scene_file_written_before_sidecar_record``.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from storyai import metrics as prose_metrics
from storyai.budget import shorten_words
from storyai.chapter_plan import ChapterPlanMixin, _positive_int
from storyai.config import Config
from storyai.dialogue_parse import (
    CastIndex,
    clean_draft,
    parse_prose,
    resolve_unresolved,
    text_preserved,
)
from storyai.emotions import normalize_emotion, to_intensity, to_palette
from storyai.ledger import ContinuityMixin, _character_states
from storyai.llm import LLMClient, LLMError, strip_code_fences
from storyai.progress import log_event
from storyai.refusal import refusal_reason
from storyai.revision import RevisionMixin, quoted_issues
from storyai.scene_prompt import (
    _PRESENCE_TAIL_WORDS,
    ScenePromptMixin,
    _first_person_protagonist,
)
from storyai.state import RunState, atomic_write, write_json

__all__ = ["Writer"]

#: Keys a stored scene record may have.
_SCENE_RECORD_KEYS = {"blocks", "prose", "review"}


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
        item = {
            "kind": kind,
            "speaker": speaker,
            "text": text.strip(),
            "break_before": break_before or index == 0,
            "emotion": emotion,
            "intensity": intensity,
        }
        if kind == "dialogue" and block.get("window") is True:
            item["window"] = True
        normalized.append(item)
    return normalized


def _render_blocks(blocks: List[Dict[str, Any]]) -> str:
    """Render tagged blocks as readable prose, adding quotes to speech.

    A game window (a block with ``window``) is a Markdown quote of its own:
    ``> [Class assigned: Janitor]``.
    """
    output = ""
    previous_window = False
    for index, block in enumerate(blocks):
        window = bool(block.get("window"))
        if index:
            new_paragraph = block["break_before"] or window or previous_window
            output += "\n\n" if new_paragraph else " "
        text = block["text"]
        if window:
            output += f"> [{text}]"
        else:
            output += f'"{text}"' if block["kind"] == "dialogue" else text
        previous_window = window
    return output.strip()


def untagged_lines(blocks: List[Dict[str, Any]], present_count: int) -> List[str]:
    """Spoken lines whose paragraph never shows the reader who says them.

    A paragraph that is only speech (no narration with a 'said' or an action)
    relies on the hidden ``[Name]`` marker, unless it comes right after a
    narration-only paragraph (an action beat that leads into the line). With
    three or more people present every other such paragraph counts; with
    two, only the fourth and later in an unbroken run of speech-only
    paragraphs (short back-and-forth exchanges are fine). Game windows never
    count.
    """
    paragraphs: List[List[Dict[str, Any]]] = []
    for block in blocks:
        if not paragraphs or block.get("break_before") or block.get("window"):
            paragraphs.append([])
        paragraphs[-1].append(block)
    found: List[str] = []
    run = 0
    after_beat = False
    for paragraph in paragraphs:
        speech = [b for b in paragraph if b.get("kind") == "dialogue" and not b.get("window")]
        beat = not any(b.get("kind") == "dialogue" for b in paragraph)
        bare = bool(speech) and all(
            b.get("kind") == "dialogue" or not str(b.get("text", "")).strip()
            for b in paragraph
        )
        if bare:
            run += 1
            if (present_count >= 3 and not after_beat) or run >= 4:
                found.append(str(speech[0].get("text", "")))
        else:
            run = 0
        after_beat = beat
    return found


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


def _scene_cards(outline_entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The chapter's scene cards (from :meth:`Writer.plan_chapter`), validated."""
    scenes = outline_entry.get("scenes")
    if not isinstance(scenes, list) or not scenes:
        raise ValueError("outline_entry must contain a non-empty 'scenes' list")
    cards = []
    for index, card in enumerate(scenes):
        if not isinstance(card, dict):
            raise ValueError(f"scenes[{index}] must be an object")
        summary = card.get("summary")
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError(f"scenes[{index}] needs a non-empty 'summary'")
        cards.append(dict(card, summary=summary.strip()))
    return cards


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


class Writer(ScenePromptMixin, ChapterPlanMixin, ContinuityMixin, RevisionMixin):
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
        #: The model that critiques, cuts, audits and scores: the writer's own
        #: model unless ``review_model_path`` sets a second one. Each chapter
        #: is drafted, reviewed and revised in batches (:meth:`_batch_review`),
        #: so two models switch only a few times per chapter.
        self.review_llm = review_llm if review_llm is not None else llm
        #: Model for the small speaker-labelling call (None = the writer).
        self._speaker_llm: Any = None
        #: Optional callback that receives a short activity line (the
        #: progress display's "what is happening now").
        self.report: Optional[Any] = None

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
        """Write one chapter, one scene per card, crash-safe and resumable.

        *outline_entry* holds the chapter's ``scenes`` (scene cards from
        :meth:`plan_chapter`). *ledger* is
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
            )
            record: Dict[str, Any] = {"blocks": blocks, "prose": prose, "review": review}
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
    ) -> tuple[List[Dict[str, Any]], str, Dict[str, Any]]:
        """Draft one scene and resolve its speakers (stage ``drafted``).

        Review, revision and emotion labels come later, for the whole
        chapter at once (:meth:`_batch_review`).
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
        review: Dict[str, Any] = {"stage": "drafted"}
        if notes:
            review["speaker_notes"] = notes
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
        all_text = " ".join(str(block.get("text", "")) for block in blocks)
        for word, name, count in prose_metrics.canon_misses(cfg, all_text):
            issues.append(
                f"'{word}' appears {count} time(s); the fixed name is '{name}'. "
                f"Replace every '{word}' with '{name}'."
            )
        untagged = untagged_lines(blocks, present_count)
        if len(untagged) >= 2:
            examples = "; ".join(f'"{shorten_words(line, 8)}"' for line in untagged[:3])
            issues.append(
                f"{len(untagged)} spoken lines don't show who says them (the reader "
                f"never sees the [Name] markers), for example: {examples}. Add a "
                "'said' or a short action by the speaker in the same paragraph."
            )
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
List at most 4 concrete problems, only real ones, for example: the narrator repeats a feeling or explains a joke; thoughts stall the action; other characters don't push back or act; the narrator only reacts and never makes a choice; a character, class, skill or item changes name; a character is named before the narrator could know the name; something appears or attacks with no sense of where it came from; a game window is mentioned but its text is not shown; a line contradicts the scene card; the ending resolves something the next scene needs.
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
