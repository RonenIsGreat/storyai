"""Configuration loading and validation for StoryAI.

Loads ``config.yaml`` (PyYAML) into a frozen :class:`Config` dataclass and
validates the values:

- ``num_books`` must be a positive integer and ``book_length`` sets each
  book's size;
- ``llm_model_path`` must name a local GGUF model; the optional
  ``review_model_path`` names a second GGUF that reviews, critiques and
  scores the writer's work (``review_context_size`` / ``review_gpu_layers``
  default to the writer's settings);
- missing required keys raise :class:`ConfigError`.

``avoid_phrases`` is optional (style rules the writer must avoid) and
defaults to an empty tuple. ``tense`` (default ``"past tense"``),
``dialogue_share`` (target share of spoken words, default 0.35) and
``sampling`` (``temperature`` / ``min_p`` / ``repeat_penalty`` for scene
drafting) are optional too.

Sections (nested in YAML, stored flat on the dataclass):

- ``book_length`` (required): the planner picks the
  number of chapters (``chapters.min``..``chapters.max``) and each chapter's
  length (``chapter_words.min``..``max``) so a book adds up to
  ``target_words`` (``per_book`` overrides per book number). ``tolerance``
  (default 0.10) is how far a book may drift from its budget: it bounds
  the chapter counts the planner may pick (:func:`chapter_count_range`)
  and, while writing, how far a book may run over its budget before the
  remaining chapters' targets are scaled down (they are never raised).
  ``chapters_per_book`` / ``words_per_chapter`` on :class:`Config` are
  derived from it (``chapters.max`` / ``chapter_words.typical``), for
  range checks and estimates; they are not config keys.
- ``planning.outline_review``: critique-and-revise the book outline.
- ``review``: per-scene checks and revision (``enabled``, ``max_revisions``,
  ``llm_critique``, ``min_scene_dialogue``, ``filter_max_per_1k``,
  ``simile_max_per_1k``, ``thought_run_max``, ``feeling_repeat_max``,
  ``cross_chapter_repeats``).
- ``avoid_patterns``: extra review checks, ``name: {pattern, max_per_1k}``.
- ``canon``: fixed names, ``[{name, never: [...], about}]``: every scene
  prompt lists them and a scene that uses a ``never`` word is revised.
- ``llm_flash_attn``: load the model(s) with flash attention (less GPU
  memory for the context, often faster).
- ``voice_sample`` (narration example for every scene prompt: generated
  once per series when absent or ``auto``, your own text, or ``off``) and
  ``interiority`` (``light`` / ``medium`` / ``heavy``).
- ``sampling.plan`` / ``sampling.json``: sampling for planning calls and
  for critique and ledger calls; ``sampling.dry_multiplier`` for drafting.
- ``tts``: emotion labelling and the emotion voice bank (``label_emotions``,
  ``emotions``, ``narration_emotions``, ``candidates_per_emotion``,
  ``identity_threshold``, ``low_intensity``, ``emotion_pauses``,
  ``whisper_gain_db``, ``shout_gain_db``).
- ``author``, ``narrator``, ``series_title`` (generated when absent) and
  ``cover`` (``enabled``, ``style`` ai | text, ``model``, ``steps``): how
  finished audiobooks are named, tagged and covered.
- ``trial``: ``chapters`` (0 = off) and ``audio``: write (and voice) only
  book 1's first chapters, then stop; a later run continues from there.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from storyai.emotions import (
    ALL_EMOTIONS,
    DEFAULT_EMOTIONS,
    DEFAULT_NARRATION_EMOTIONS,
)

#: Keys that must be present in the YAML file.
REQUIRED_KEYS = (
    "premise",
    "genre",
    "tone",
    "audience",
    "num_books",
    "book_length",
    "pov",
    "llm_model_path",
)
#: Keys of the removed fixed chapter layout (``book_length`` replaced them).
_REMOVED_LENGTH_KEYS = ("chapters_per_book", "words_per_chapter")

#: Defaults for the optional ``review`` section.
DEFAULT_REVIEW: Dict[str, Any] = {
    "enabled": True,
    "max_revisions": 1,
    "llm_critique": True,
    "min_scene_dialogue": 0.20,
    "filter_max_per_1k": 3.0,
    "simile_max_per_1k": 2.5,
    "thought_run_max": 3,
    "feeling_repeat_max": 2,
    "cross_chapter_repeats": True,
    "cut_pass": True,
    "cut_max_share": 0.15,
    "chapter_min_score": 6,
    "chapter_redrafts": 2,
    "continuity_audit": True,
    "book_revision": True,
    "book_revision_max_fixes": 4,
}
#: Defaults for the optional ``planning`` section.
DEFAULT_PLANNING: Dict[str, Any] = {
    "outline_review": True,
    "related_scenes": 3,
    "thread_max_age": 8,
}
#: Defaults for the optional ``tts`` section.
DEFAULT_TTS: Dict[str, Any] = {
    "label_emotions": True,
    "emotions": list(DEFAULT_EMOTIONS),
    "narration_emotions": list(DEFAULT_NARRATION_EMOTIONS),
    "candidates_per_emotion": 4,
    "identity_threshold": 0.70,
    "low_intensity": "emotion",
    "emotion_pauses": True,
    "whisper_gain_db": -4.0,
    "shout_gain_db": 3.0,
}
#: Defaults for the optional ``cover`` section.
DEFAULT_COVER: Dict[str, Any] = {
    "enabled": True,
    "style": "ai",  # ai: illustrated (diffusers, if installed) | text: typographic only
    "model": "stabilityai/stable-diffusion-xl-base-1.0",
    "steps": 30,
}
#: Defaults for the optional ``trial`` section (0 chapters = no trial).
DEFAULT_TRIAL: Dict[str, Any] = {"chapters": 0, "audio": True}
#: Allowed ``interiority`` levels (empty = scene cards decide alone).
INTERIORITY_LEVELS = ("light", "medium", "heavy")
#: Longest ``voice_sample`` accepted, in words (it goes into every scene prompt).
VOICE_SAMPLE_MAX_WORDS = 400


#: Defaults for the optional prose-quality keys.
DEFAULT_TENSE = "past tense"
DEFAULT_DIALOGUE_SHARE = 0.35
DEFAULT_SAMPLING: Dict[str, float] = {
    "temperature": 0.8,
    "min_p": 0.05,
    "repeat_penalty": 1.05,
    "dry_multiplier": 0.0,
}
#: Defaults for ``sampling.plan`` (planning calls) and ``sampling.json``
#: (short labelling, critique and ledger calls).
DEFAULT_PLAN_SAMPLING: Dict[str, float] = {"temperature": 0.7, "min_p": 0.05}
DEFAULT_JSON_SAMPLING: Dict[str, float] = {"temperature": 0.2}
#: Allowed (inclusive) ranges for the ``sampling`` keys.
_SAMPLING_RANGES: Dict[str, Tuple[float, float]] = {
    "temperature": (0.0, 2.0),
    "min_p": (0.0, 1.0),
    "repeat_penalty": (1.0, 2.0),
    "dry_multiplier": (0.0, 5.0),
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


class ConfigError(Exception):
    """Raised when the configuration file is missing, malformed or invalid."""


@dataclass(frozen=True)
class Config:
    """Validated StoryAI configuration (one series run)."""

    premise: str
    genre: str
    tone: str
    audience: str
    num_books: int
    chapters_per_book: int
    words_per_chapter: int
    pov: str
    llm_model_path: str
    llm_context_size: int = 12288
    llm_gpu_layers: int = -1
    llm_flash_attn: bool = False
    # optional second model for critiques, cuts, audits and scores ("" = off)
    review_model_path: str = ""
    review_context_size: Optional[int] = None
    review_gpu_layers: Optional[int] = None
    avoid_phrases: Tuple[str, ...] = ()
    tense: str = DEFAULT_TENSE
    dialogue_share: float = DEFAULT_DIALOGUE_SHARE
    draft_temperature: float = DEFAULT_SAMPLING["temperature"]
    draft_min_p: float = DEFAULT_SAMPLING["min_p"]
    draft_repeat_penalty: float = DEFAULT_SAMPLING["repeat_penalty"]
    draft_dry_multiplier: float = DEFAULT_SAMPLING["dry_multiplier"]
    plan_temperature: float = DEFAULT_PLAN_SAMPLING["temperature"]
    plan_min_p: float = DEFAULT_PLAN_SAMPLING["min_p"]
    json_temperature: float = DEFAULT_JSON_SAMPLING["temperature"]
    # narration
    voice_sample: str = ""
    interiority: str = ""
    # avoid_patterns: (name, regex, max per 1,000 words), checked in review
    avoid_patterns: Tuple[Tuple[str, str, float], ...] = ()
    # canon: (name, words never to use instead, what it names)
    canon: Tuple[Tuple[str, Tuple[str, ...], str], ...] = ()
    # finished audiobooks (Audiobookshelf layout and tags)
    author: str = "StoryAI"
    narrator: str = "StoryAI"
    series_title: str = ""
    cover_enabled: bool = DEFAULT_COVER["enabled"]
    cover_style: str = DEFAULT_COVER["style"]
    cover_model: str = DEFAULT_COVER["model"]
    cover_steps: int = DEFAULT_COVER["steps"]
    # trial run: only the first N chapters of book 1 (0 = off)
    trial_chapters: int = 0
    trial_audio: bool = True
    # book_length (always set by load)
    book_target_words: int = 0
    book_words_overrides: Tuple[Tuple[int, int], ...] = ()
    min_chapters: int = 0
    max_chapters: int = 0
    chapter_words_min: int = 0
    chapter_words_max: int = 0
    length_tolerance: float = 0.10
    # planning
    outline_review: bool = True
    # review
    review_enabled: bool = DEFAULT_REVIEW["enabled"]
    max_revisions: int = DEFAULT_REVIEW["max_revisions"]
    llm_critique: bool = DEFAULT_REVIEW["llm_critique"]
    min_scene_dialogue: float = DEFAULT_REVIEW["min_scene_dialogue"]
    filter_max_per_1k: float = DEFAULT_REVIEW["filter_max_per_1k"]
    simile_max_per_1k: float = DEFAULT_REVIEW["simile_max_per_1k"]
    thought_run_max: int = DEFAULT_REVIEW["thought_run_max"]
    feeling_repeat_max: int = DEFAULT_REVIEW["feeling_repeat_max"]
    cross_chapter_repeats: bool = DEFAULT_REVIEW["cross_chapter_repeats"]
    cut_pass: bool = DEFAULT_REVIEW["cut_pass"]
    cut_max_share: float = DEFAULT_REVIEW["cut_max_share"]
    chapter_min_score: int = DEFAULT_REVIEW["chapter_min_score"]
    chapter_redrafts: int = DEFAULT_REVIEW["chapter_redrafts"]
    continuity_audit: bool = DEFAULT_REVIEW["continuity_audit"]
    book_revision: bool = DEFAULT_REVIEW["book_revision"]
    book_revision_max_fixes: int = DEFAULT_REVIEW["book_revision_max_fixes"]
    # planning: memory
    related_scenes: int = DEFAULT_PLANNING["related_scenes"]
    thread_max_age: int = DEFAULT_PLANNING["thread_max_age"]
    # tts
    label_emotions: bool = DEFAULT_TTS["label_emotions"]
    tts_emotions: Tuple[str, ...] = DEFAULT_EMOTIONS
    narration_emotions: Tuple[str, ...] = DEFAULT_NARRATION_EMOTIONS
    candidates_per_emotion: int = DEFAULT_TTS["candidates_per_emotion"]
    identity_threshold: float = DEFAULT_TTS["identity_threshold"]
    low_intensity: str = DEFAULT_TTS["low_intensity"]
    emotion_pauses: bool = DEFAULT_TTS["emotion_pauses"]
    whisper_gain_db: float = DEFAULT_TTS["whisper_gain_db"]
    shout_gain_db: float = DEFAULT_TTS["shout_gain_db"]

    @classmethod
    def load(cls, path: str | Path) -> "Config":
        """Load and validate the YAML config at *path*."""
        path = Path(path)
        if not path.is_file():
            raise ConfigError(f"config file not found: {path}")
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigError(f"invalid YAML in {path}: {exc}") from exc
        if not isinstance(raw, dict):
            raise ConfigError(
                f"config root must be a mapping of key: value pairs, "
                f"got {type(raw).__name__}"
            )

        if "tts_engine" in raw:
            raise ConfigError(
                "config key 'tts_engine' is no longer supported; "
                "StoryAI uses Qwen3-TTS"
            )

        removed = [key for key in _REMOVED_LENGTH_KEYS if key in raw]
        if removed:
            raise ConfigError(
                f"config key(s) {', '.join(removed)} are no longer used: set the "
                "book size with book_length (target_words, chapters, chapter_words)"
            )
        missing = [key for key in REQUIRED_KEYS if key not in raw]
        if missing:
            raise ConfigError(f"missing required config key(s): {', '.join(missing)}")
        length = _parse_book_length(raw["book_length"])
        raw = dict(raw)
        raw["chapters_per_book"] = length["max_chapters"]
        raw["words_per_chapter"] = length["typical"]

        for key in (
            "premise", "genre", "tone", "audience", "pov", "llm_model_path"
        ):
            if not isinstance(raw[key], str) or not str(raw[key]).strip():
                raise ConfigError(f"config key {key!r} must be a non-empty string")

        for key in ("num_books", "chapters_per_book", "words_per_chapter"):
            value = raw[key]
            # bool is a subclass of int; reject it explicitly.
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ConfigError(
                    f"config key {key!r} must be a positive integer, got {value!r}"
                )

        llm_context_size = raw.get("llm_context_size", 12288)
        if (
            not isinstance(llm_context_size, int)
            or isinstance(llm_context_size, bool)
            or llm_context_size < 1024
        ):
            raise ConfigError(
                "config key 'llm_context_size' must be an integer >= 1024, "
                f"got {llm_context_size!r}"
            )

        llm_model_path = raw["llm_model_path"]
        if not llm_model_path.lower().endswith(".gguf"):
            raise ConfigError(
                f"config key 'llm_model_path' must point to a .gguf file, "
                f"got {llm_model_path!r}"
            )

        llm_gpu_layers = raw.get("llm_gpu_layers", -1)
        if (
            not isinstance(llm_gpu_layers, int)
            or isinstance(llm_gpu_layers, bool)
            or llm_gpu_layers < -1
        ):
            raise ConfigError(
                "config key 'llm_gpu_layers' must be -1 (all) or a non-negative "
                f"integer, got {llm_gpu_layers!r}"
            )

        review_model_path = raw.get("review_model_path") or ""
        if not isinstance(review_model_path, str) or (
            review_model_path and not review_model_path.lower().endswith(".gguf")
        ):
            raise ConfigError(
                "config key 'review_model_path' must point to a .gguf file, "
                f"got {review_model_path!r}"
            )
        review_context_size = raw.get("review_context_size")
        if review_context_size is not None and (
            not isinstance(review_context_size, int)
            or isinstance(review_context_size, bool)
            or review_context_size < 1024
        ):
            raise ConfigError(
                "config key 'review_context_size' must be an integer >= 1024, "
                f"got {review_context_size!r}"
            )
        review_gpu_layers = raw.get("review_gpu_layers")
        if review_gpu_layers is not None and (
            not isinstance(review_gpu_layers, int)
            or isinstance(review_gpu_layers, bool)
            or review_gpu_layers < -1
        ):
            raise ConfigError(
                "config key 'review_gpu_layers' must be -1 (all) or a non-negative "
                f"integer, got {review_gpu_layers!r}"
            )

        llm_flash_attn = raw.get("llm_flash_attn", False)
        if not isinstance(llm_flash_attn, bool):
            raise ConfigError("config key 'llm_flash_attn' must be true or false")
        canon = _parse_canon(raw.get("canon"))

        avoid_phrases = raw.get("avoid_phrases", [])
        if avoid_phrases is None:
            avoid_phrases = []
        if not isinstance(avoid_phrases, list) or not all(
            isinstance(item, str) for item in avoid_phrases
        ):
            raise ConfigError(
                "config key 'avoid_phrases' must be a list of strings"
            )

        tense = raw.get("tense", DEFAULT_TENSE)
        if tense is None:
            tense = DEFAULT_TENSE
        if not isinstance(tense, str) or not tense.strip():
            raise ConfigError("config key 'tense' must be a non-empty string")

        dialogue_share = raw.get("dialogue_share", DEFAULT_DIALOGUE_SHARE)
        if not _is_number(dialogue_share) or not 0.0 <= dialogue_share <= 0.9:
            raise ConfigError(
                "config key 'dialogue_share' must be a number between 0 and 0.9, "
                f"got {dialogue_share!r}"
            )

        sampling_raw = raw.get("sampling") or {}
        if not isinstance(sampling_raw, dict):
            raise ConfigError("config key 'sampling' must be a mapping")
        sampling_raw = dict(sampling_raw)
        plan_sampling = _sampling_group(
            sampling_raw.pop("plan", None), "sampling.plan", DEFAULT_PLAN_SAMPLING
        )
        json_sampling = _sampling_group(
            sampling_raw.pop("json", None), "sampling.json", DEFAULT_JSON_SAMPLING
        )
        unknown = sorted(set(sampling_raw) - set(DEFAULT_SAMPLING))
        if unknown:
            raise ConfigError(
                f"unknown sampling key(s): {', '.join(unknown)}; allowed: "
                + ", ".join(list(DEFAULT_SAMPLING) + ["plan", "json"])
            )
        sampling = _sampling_group(sampling_raw, "sampling", DEFAULT_SAMPLING)

        voice_sample = raw.get("voice_sample") or ""
        if voice_sample is False:
            voice_sample = "off"
        if not isinstance(voice_sample, str):
            raise ConfigError("config key 'voice_sample' must be auto, off or text")
        voice_sample = voice_sample.strip()
        if voice_sample.casefold() in ("auto", "off"):
            voice_sample = voice_sample.casefold().replace("auto", "")
        if len(voice_sample.split()) > VOICE_SAMPLE_MAX_WORDS:
            raise ConfigError(
                f"config key 'voice_sample' is {len(voice_sample.split())} words; "
                f"keep it under {VOICE_SAMPLE_MAX_WORDS} (it goes into every scene prompt)"
            )

        interiority = raw.get("interiority") or ""
        if not isinstance(interiority, str) or (
            interiority and interiority.strip().lower() not in INTERIORITY_LEVELS
        ):
            raise ConfigError(
                "config key 'interiority' must be one of: " + ", ".join(INTERIORITY_LEVELS)
            )
        interiority = interiority.strip().lower()

        avoid_patterns = _parse_avoid_patterns(raw.get("avoid_patterns"))

        names = {}
        for key, default in (("author", "StoryAI"), ("narrator", "StoryAI"), ("series_title", "")):
            value = raw.get(key, default)
            if value is None:
                value = default
            if not isinstance(value, str):
                raise ConfigError(f"config key {key!r} must be text")
            names[key] = " ".join(value.split()) or default
        cover = _section(raw, "cover", DEFAULT_COVER)
        if cover["style"] not in ("ai", "text"):
            raise ConfigError("cover.style must be 'ai' or 'text'")
        if not isinstance(cover["model"], str) or not cover["model"].strip():
            raise ConfigError("cover.model must be a Hugging Face model id")

        trial = _section(raw, "trial", DEFAULT_TRIAL)
        trial_chapters = _int(trial, "chapters", "trial.chapters", 0, 99)
        trial_audio = _flag(trial, "trial.audio", "audio")

        planning = _section(raw, "planning", DEFAULT_PLANNING)
        outline_review = _flag(planning, "planning.outline_review")
        review = _section(raw, "review", DEFAULT_REVIEW)
        tts = _section(raw, "tts", DEFAULT_TTS)
        emotions = _emotion_list(tts["emotions"], "tts.emotions")
        if "neutral" not in emotions:
            emotions = ("neutral",) + emotions
        narration_emotions = _emotion_list(
            tts["narration_emotions"], "tts.narration_emotions"
        )
        stray = [e for e in narration_emotions if e not in emotions]
        if stray:
            raise ConfigError(
                "tts.narration_emotions must be a subset of tts.emotions; "
                f"not in tts.emotions: {', '.join(stray)}"
            )
        if tts["low_intensity"] not in ("emotion", "neutral"):
            raise ConfigError("tts.low_intensity must be 'emotion' or 'neutral'")

        length_fields: Dict[str, Any] = {
            "book_target_words": length["target_words"],
            "book_words_overrides": length["per_book"],
            "min_chapters": length["min_chapters"],
            "max_chapters": length["max_chapters"],
            "chapter_words_min": length["min"],
            "chapter_words_max": length["max"],
            "length_tolerance": length["tolerance"],
        }

        return cls(
            premise=raw["premise"],
            genre=raw["genre"],
            tone=raw["tone"],
            audience=raw["audience"],
            num_books=raw["num_books"],
            chapters_per_book=raw["chapters_per_book"],
            words_per_chapter=raw["words_per_chapter"],
            pov=raw["pov"],
            llm_model_path=llm_model_path,
            llm_context_size=llm_context_size,
            llm_gpu_layers=llm_gpu_layers,
            llm_flash_attn=llm_flash_attn,
            canon=canon,
            review_model_path=review_model_path.strip(),
            review_context_size=review_context_size,
            review_gpu_layers=review_gpu_layers,
            avoid_phrases=tuple(avoid_phrases),
            tense=tense.strip(),
            dialogue_share=float(dialogue_share),
            draft_temperature=sampling["temperature"],
            draft_min_p=sampling["min_p"],
            draft_repeat_penalty=sampling["repeat_penalty"],
            draft_dry_multiplier=sampling["dry_multiplier"],
            plan_temperature=plan_sampling["temperature"],
            plan_min_p=plan_sampling["min_p"],
            json_temperature=json_sampling["temperature"],
            voice_sample=voice_sample,
            interiority=interiority,
            avoid_patterns=avoid_patterns,
            trial_chapters=trial_chapters,
            trial_audio=trial_audio,
            author=names["author"],
            narrator=names["narrator"],
            series_title=names["series_title"],
            cover_enabled=_flag(cover, "cover.enabled", "enabled"),
            cover_style=cover["style"],
            cover_model=cover["model"].strip(),
            cover_steps=_int(cover, "steps", "cover.steps", 1, 150),
            outline_review=outline_review,
            review_enabled=_flag(review, "review.enabled", "enabled"),
            max_revisions=_int(review, "max_revisions", "review.max_revisions", 0, 5),
            llm_critique=_flag(review, "review.llm_critique", "llm_critique"),
            min_scene_dialogue=_float(review, "min_scene_dialogue", "review.min_scene_dialogue", 0.0, 0.9),
            filter_max_per_1k=_float(review, "filter_max_per_1k", "review.filter_max_per_1k", 0.0, 100.0),
            simile_max_per_1k=_float(review, "simile_max_per_1k", "review.simile_max_per_1k", 0.0, 100.0),
            thought_run_max=_int(review, "thought_run_max", "review.thought_run_max", 0, 20),
            feeling_repeat_max=_int(review, "feeling_repeat_max", "review.feeling_repeat_max", 0, 20),
            cross_chapter_repeats=_flag(review, "review.cross_chapter_repeats", "cross_chapter_repeats"),
            cut_pass=_flag(review, "review.cut_pass", "cut_pass"),
            cut_max_share=_float(review, "cut_max_share", "review.cut_max_share", 0.0, 0.4),
            chapter_min_score=_int(review, "chapter_min_score", "review.chapter_min_score", 0, 10),
            chapter_redrafts=_int(review, "chapter_redrafts", "review.chapter_redrafts", 0, 5),
            continuity_audit=_flag(review, "review.continuity_audit", "continuity_audit"),
            book_revision=_flag(review, "review.book_revision", "book_revision"),
            book_revision_max_fixes=_int(review, "book_revision_max_fixes", "review.book_revision_max_fixes", 0, 20),
            related_scenes=_int(planning, "related_scenes", "planning.related_scenes", 0, 10),
            thread_max_age=_int(planning, "thread_max_age", "planning.thread_max_age", 0, 100),
            label_emotions=_flag(tts, "tts.label_emotions", "label_emotions"),
            tts_emotions=emotions,
            narration_emotions=narration_emotions,
            candidates_per_emotion=_int(tts, "candidates_per_emotion", "tts.candidates_per_emotion", 1, 12),
            identity_threshold=_float(tts, "identity_threshold", "tts.identity_threshold", 0.0, 1.0),
            low_intensity=tts["low_intensity"],
            emotion_pauses=_flag(tts, "tts.emotion_pauses", "emotion_pauses"),
            whisper_gain_db=_float(tts, "whisper_gain_db", "tts.whisper_gain_db", -20.0, 0.0),
            shout_gain_db=_float(tts, "shout_gain_db", "tts.shout_gain_db", 0.0, 12.0),
            **length_fields,
        )

    @property
    def has_reviewer(self) -> bool:
        """True when a second model (``review_model_path``) does the reviewing."""
        return bool(self.review_model_path) and (
            self.review_model_path.replace("\\", "/").casefold()
            != self.llm_model_path.replace("\\", "/").casefold()
        )

    @property
    def reviewer_context_size(self) -> int:
        return self.review_context_size or self.llm_context_size

    @property
    def reviewer_gpu_layers(self) -> int:
        return self.llm_gpu_layers if self.review_gpu_layers is None else self.review_gpu_layers

    @property
    def trial_active(self) -> bool:
        """True when ``trial.chapters`` limits the run to book 1's first chapters."""
        return self.trial_chapters > 0

    def chapter_count_range(self, book: int) -> Tuple[int, int]:
        """Chapter counts that can fit *book*'s word budget."""
        return chapter_count_range(
            self.target_words_for_book(book), self.min_chapters, self.max_chapters,
            self.chapter_words_min, self.chapter_words_max, self.length_tolerance,
        )

    def target_words_for_book(self, book: int) -> int:
        """Word budget for *book*."""
        return dict(self.book_words_overrides).get(book, self.book_target_words)

    def to_dict(self) -> Dict[str, Any]:
        """Return the config as a plain dict, in the nested YAML shape ``load`` reads."""
        data = asdict(self)
        data["avoid_phrases"] = list(self.avoid_phrases)
        data["sampling"] = {
            "temperature": data.pop("draft_temperature"),
            "min_p": data.pop("draft_min_p"),
            "repeat_penalty": data.pop("draft_repeat_penalty"),
            "dry_multiplier": data.pop("draft_dry_multiplier"),
            "plan": {"temperature": data.pop("plan_temperature"), "min_p": data.pop("plan_min_p")},
            "json": {"temperature": data.pop("json_temperature")},
        }
        data["avoid_patterns"] = {
            name: {"pattern": pattern, "max_per_1k": limit}
            for name, pattern, limit in data.pop("avoid_patterns")
        } or None
        if data["avoid_patterns"] is None:
            data.pop("avoid_patterns")
        data["cover"] = {
            "enabled": data.pop("cover_enabled"),
            "style": data.pop("cover_style"),
            "model": data.pop("cover_model"),
            "steps": data.pop("cover_steps"),
        }
        if not data["series_title"]:
            data.pop("series_title")
        for key in ("review_model_path", "review_context_size", "review_gpu_layers"):
            if data[key] in ("", None):
                data.pop(key)
        trial = {"chapters": data.pop("trial_chapters"), "audio": data.pop("trial_audio")}
        if self.trial_active:
            data["trial"] = trial
        for key in ("voice_sample", "interiority"):
            if not data[key]:
                data.pop(key)
        length_keys = (
            "book_target_words", "book_words_overrides", "min_chapters",
            "max_chapters", "chapter_words_min", "chapter_words_max",
            "length_tolerance",
        )
        length = {key: data.pop(key) for key in length_keys}
        data.pop("chapters_per_book")
        data.pop("words_per_chapter")
        data["book_length"] = {
            "target_words": length["book_target_words"],
            "per_book": {book: words for book, words in self.book_words_overrides},
            "chapters": {"min": length["min_chapters"], "max": length["max_chapters"]},
            "chapter_words": {
                "min": length["chapter_words_min"],
                "typical": self.words_per_chapter,
                "max": length["chapter_words_max"],
            },
            "tolerance": length["length_tolerance"],
        }
        data["planning"] = {
            "outline_review": data.pop("outline_review"),
            "related_scenes": data.pop("related_scenes"),
            "thread_max_age": data.pop("thread_max_age"),
        }
        data["review"] = {
            "enabled": data.pop("review_enabled"),
            "max_revisions": data.pop("max_revisions"),
            "llm_critique": data.pop("llm_critique"),
            "min_scene_dialogue": data.pop("min_scene_dialogue"),
            "filter_max_per_1k": data.pop("filter_max_per_1k"),
            "simile_max_per_1k": data.pop("simile_max_per_1k"),
            "thought_run_max": data.pop("thought_run_max"),
            "feeling_repeat_max": data.pop("feeling_repeat_max"),
            "cross_chapter_repeats": data.pop("cross_chapter_repeats"),
            "cut_pass": data.pop("cut_pass"),
            "cut_max_share": data.pop("cut_max_share"),
            "chapter_min_score": data.pop("chapter_min_score"),
            "chapter_redrafts": data.pop("chapter_redrafts"),
            "continuity_audit": data.pop("continuity_audit"),
            "book_revision": data.pop("book_revision"),
            "book_revision_max_fixes": data.pop("book_revision_max_fixes"),
        }
        data["tts"] = {
            "label_emotions": data.pop("label_emotions"),
            "emotions": list(data.pop("tts_emotions")),
            "narration_emotions": list(data.pop("narration_emotions")),
            "candidates_per_emotion": data.pop("candidates_per_emotion"),
            "identity_threshold": data.pop("identity_threshold"),
            "low_intensity": data.pop("low_intensity"),
            "emotion_pauses": data.pop("emotion_pauses"),
            "whisper_gain_db": data.pop("whisper_gain_db"),
            "shout_gain_db": data.pop("shout_gain_db"),
        }
        return data

    def dump(self, path: str | Path) -> None:
        """Write the config back to YAML at *path* (round-trip helper)."""
        path = Path(path)
        path.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8"
        )

    @property
    def total_chapters(self) -> int:
        """Estimated chapters in the series (the outlines decide the real count)."""
        return sum(
            max(self.min_chapters, min(self.max_chapters, round(
                self.target_words_for_book(book) / self.words_per_chapter
            )))
            for book in range(1, self.num_books + 1)
        )

    @property
    def total_words(self) -> int:
        """Planned words across the whole series."""
        return sum(
            self.target_words_for_book(book) for book in range(1, self.num_books + 1)
        )


# ---------------------------------------------------------------------------
# Section helpers
# ---------------------------------------------------------------------------


def _section(raw: Dict[str, Any], name: str, defaults: Dict[str, Any]) -> Dict[str, Any]:
    """Merge an optional nested section with its defaults, rejecting unknown keys."""
    value = raw.get(name)
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ConfigError(f"config key {name!r} must be a mapping")
    unknown = sorted(set(value) - set(defaults))
    if unknown:
        raise ConfigError(
            f"unknown {name} key(s): {', '.join(unknown)}; allowed: "
            + ", ".join(defaults)
        )
    merged = dict(defaults)
    merged.update(value)
    return merged


def _flag(section: Dict[str, Any], label: str, key: Optional[str] = None) -> bool:
    value = section[key or label.split(".")[-1]]
    if not isinstance(value, bool):
        raise ConfigError(f"config key {label!r} must be true or false")
    return value


def _int(section: Dict[str, Any], key: str, label: str, low: int, high: int) -> int:
    value = section[key]
    if not isinstance(value, int) or isinstance(value, bool) or not low <= value <= high:
        raise ConfigError(
            f"config key {label!r} must be an integer between {low} and {high}, got {value!r}"
        )
    return value


def _float(section: Dict[str, Any], key: str, label: str, low: float, high: float) -> float:
    value = section[key]
    if not _is_number(value) or not low <= value <= high:
        raise ConfigError(
            f"config key {label!r} must be a number between {low} and {high}, got {value!r}"
        )
    return float(value)


def _emotion_list(value: Any, label: str) -> Tuple[str, ...]:
    if not isinstance(value, list) or not value or not all(isinstance(v, str) for v in value):
        raise ConfigError(f"config key {label!r} must be a non-empty list of emotion names")
    names = tuple(dict.fromkeys(v.strip().casefold() for v in value))
    unknown = [name for name in names if name not in ALL_EMOTIONS]
    if unknown:
        raise ConfigError(
            f"unknown emotion(s) in {label}: {', '.join(unknown)}; known: "
            + ", ".join(ALL_EMOTIONS)
        )
    return names


def _positive_int(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ConfigError(f"config key {label!r} must be a positive integer, got {value!r}")
    return value


def _sampling_group(value: Any, label: str, defaults: Dict[str, float]) -> Dict[str, float]:
    """Validate one sampling mapping against *defaults* and the allowed ranges."""
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ConfigError(f"config key {label!r} must be a mapping")
    unknown = sorted(set(value) - set(defaults))
    if unknown:
        raise ConfigError(
            f"unknown {label} key(s): {', '.join(unknown)}; allowed: " + ", ".join(defaults)
        )
    merged = dict(defaults)
    for key, raw_value in value.items():
        low, high = _SAMPLING_RANGES[key]
        if not _is_number(raw_value) or not low <= raw_value <= high:
            raise ConfigError(
                f"config key '{label}.{key}' must be a number between "
                f"{low} and {high}, got {raw_value!r}"
            )
        merged[key] = float(raw_value)
    return merged


def _parse_canon(value: Any) -> Tuple[Tuple[str, Tuple[str, ...], str], ...]:
    """``canon``: a list of ``{name, never: [...], about}`` (never/about optional)."""
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ConfigError("config key 'canon' must be a list of {name, never, about}")
    entries = []
    for index, item in enumerate(value):
        if isinstance(item, str):
            item = {"name": item}
        if not isinstance(item, dict):
            raise ConfigError(f"canon[{index}] must be a {{name, never, about}} mapping")
        name = item.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ConfigError(f"canon[{index}] needs a non-empty 'name'")
        never = item.get("never") or []
        if isinstance(never, str):
            never = [never]
        if not isinstance(never, list) or not all(
            isinstance(word, str) and word.strip() for word in never
        ):
            raise ConfigError(f"canon[{index}].never must be a list of words")
        about = item.get("about") or ""
        if not isinstance(about, str):
            raise ConfigError(f"canon[{index}].about must be text")
        entries.append((name.strip(), tuple(w.strip() for w in never), about.strip()))
    return tuple(entries)


def _parse_avoid_patterns(value: Any) -> Tuple[Tuple[str, str, float], ...]:
    """Validate ``avoid_patterns``: ``name: {pattern: <regex>, max_per_1k: <number>}``.

    Patterns are matched case-insensitively against narration. A name of
    ``filter_words`` or ``similes`` replaces the built-in check of that name.
    """
    if value is None:
        return ()
    if not isinstance(value, dict):
        raise ConfigError("config key 'avoid_patterns' must map names to {pattern, max_per_1k}")
    patterns = []
    for name, spec in value.items():
        label = f"avoid_patterns.{name}"
        if not isinstance(spec, dict) or set(spec) - {"pattern", "max_per_1k"}:
            raise ConfigError(f"config key {label!r} must be a mapping with pattern and max_per_1k")
        pattern = spec.get("pattern")
        if not isinstance(pattern, str) or not pattern.strip():
            raise ConfigError(f"config key '{label}.pattern' must be a regular expression")
        try:
            re.compile(pattern, re.IGNORECASE)
        except re.error as exc:
            raise ConfigError(f"config key '{label}.pattern' is not a valid regex: {exc}") from None
        limit = spec.get("max_per_1k", 1.0)
        if not _is_number(limit) or not 0.0 <= limit <= 100.0:
            raise ConfigError(f"config key '{label}.max_per_1k' must be a number between 0 and 100")
        patterns.append((str(name), pattern, float(limit)))
    return tuple(patterns)


def chapter_count_range(
    words: int, min_chapters: int, max_chapters: int,
    chapter_min: int, chapter_max: int, tolerance: float,
) -> Tuple[int, int]:
    """Smallest and largest chapter count that can reach *words* within *tolerance*.

    *n* chapters of ``chapter_min..chapter_max`` words can add up to
    anything in ``n * chapter_min .. n * chapter_max``; a count is usable
    when that span meets ``words * (1 - tolerance) .. words * (1 + tolerance)``.
    The result is clipped to ``min_chapters..max_chapters`` and is empty
    (low > high) when no count fits.
    """
    eps = 1e-9
    low = max(min_chapters, math.ceil(words * (1 - tolerance) / chapter_max - eps))
    high = min(max_chapters, math.floor(words * (1 + tolerance) / chapter_min + eps))
    return low, high


def _parse_book_length(value: Any) -> Dict[str, Any]:
    """Validate the ``book_length`` section."""
    if not isinstance(value, dict):
        raise ConfigError("config key 'book_length' must be a mapping")
    allowed = {"target_words", "per_book", "chapters", "chapter_words", "tolerance"}
    unknown = sorted(set(value) - allowed)
    if unknown:
        raise ConfigError(f"unknown book_length key(s): {', '.join(unknown)}")
    if "target_words" not in value:
        raise ConfigError("book_length.target_words is required")
    target = _positive_int(value["target_words"], "book_length.target_words")

    per_book_raw = value.get("per_book") or {}
    if not isinstance(per_book_raw, dict):
        raise ConfigError("book_length.per_book must map book numbers to word counts")
    per_book = []
    for book, words in sorted(per_book_raw.items(), key=lambda item: int(item[0])):
        try:
            book_num = int(book)
        except (TypeError, ValueError):
            raise ConfigError(f"book_length.per_book key {book!r} must be a book number") from None
        per_book.append((
            _positive_int(book_num, "book_length.per_book book"),
            _positive_int(words, f"book_length.per_book.{book}"),
        ))

    chapters = value.get("chapters") or {}
    if not isinstance(chapters, dict):
        raise ConfigError("book_length.chapters must be a mapping with min and max")
    min_ch = _positive_int(chapters.get("min", 12), "book_length.chapters.min")
    max_ch = _positive_int(chapters.get("max", 40), "book_length.chapters.max")
    if min_ch > max_ch:
        raise ConfigError("book_length.chapters.min must not exceed chapters.max")
    if max_ch > 99:
        raise ConfigError("book_length.chapters.max must be at most 99")

    words = value.get("chapter_words") or {}
    if not isinstance(words, dict):
        raise ConfigError("book_length.chapter_words must be a mapping")
    typical = _positive_int(words.get("typical", 3000), "book_length.chapter_words.typical")
    low = _positive_int(words.get("min", max(1, typical // 2)), "book_length.chapter_words.min")
    high = _positive_int(words.get("max", typical * 2), "book_length.chapter_words.max")
    if not low <= typical <= high:
        raise ConfigError("book_length.chapter_words must satisfy min <= typical <= max")

    tolerance = value.get("tolerance", 0.10)
    if not _is_number(tolerance) or not 0.0 <= tolerance <= 0.5:
        raise ConfigError("book_length.tolerance must be a number between 0 and 0.5")

    for book, words_for_book in [(0, target)] + per_book:
        if words_for_book < min_ch * low or words_for_book > max_ch * high:
            raise ConfigError(
                f"book_length: {words_for_book} words cannot be split into "
                f"{min_ch}-{max_ch} chapters of {low}-{high} words"
            )
        fewest, most = chapter_count_range(
            words_for_book, min_ch, max_ch, low, high, float(tolerance)
        )
        if fewest > most:
            raise ConfigError(
                f"book_length: no chapter count between {min_ch} and {max_ch} "
                f"with {low}-{high} words each comes within {float(tolerance):.0%} "
                f"of {words_for_book} words; widen chapter_words or tolerance"
            )
    return {
        "target_words": target,
        "per_book": tuple(per_book),
        "min_chapters": min_ch,
        "max_chapters": max_ch,
        "typical": typical,
        "min": low,
        "max": high,
        "tolerance": float(tolerance),
    }
