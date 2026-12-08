"""Configuration loading and validation for StoryAI.

Loads ``config.yaml`` (PyYAML) into a frozen :class:`Config` dataclass and
validates the values:

- ``num_books`` / ``chapters_per_book`` / ``words_per_chapter`` must be
  positive integers;
- ``llm_model_path`` must name a local GGUF model;
- missing required keys raise :class:`ConfigError`.

``avoid_phrases`` is optional (style rules the writer must avoid) and
defaults to an empty tuple.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, Tuple

import yaml

#: Keys that must be present in the YAML file.
REQUIRED_KEYS = (
    "premise",
    "genre",
    "tone",
    "audience",
    "num_books",
    "chapters_per_book",
    "words_per_chapter",
    "pov",
    "llm_model_path",
)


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
    avoid_phrases: Tuple[str, ...] = ()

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

        missing = [key for key in REQUIRED_KEYS if key not in raw]
        if missing:
            raise ConfigError(f"missing required config key(s): {', '.join(missing)}")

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

        avoid_phrases = raw.get("avoid_phrases", [])
        if avoid_phrases is None:
            avoid_phrases = []
        if not isinstance(avoid_phrases, list) or not all(
            isinstance(item, str) for item in avoid_phrases
        ):
            raise ConfigError(
                "config key 'avoid_phrases' must be a list of strings"
            )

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
            avoid_phrases=tuple(avoid_phrases),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return the config as a plain dict (YAML-friendly)."""
        data = asdict(self)
        data["avoid_phrases"] = list(self.avoid_phrases)
        return data

    def dump(self, path: str | Path) -> None:
        """Write the config back to YAML at *path* (round-trip helper)."""
        path = Path(path)
        path.write_text(
            yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8"
        )

    @property
    def total_chapters(self) -> int:
        """Total number of chapters across the whole series."""
        return self.num_books * self.chapters_per_book
