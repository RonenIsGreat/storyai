"""Helpers for free-form per-line vocal emotion cues used by TTS."""

from __future__ import annotations


# The transcript paired with a generated expressive reference clip. Qwen Base
# uses this exact text when cloning lines from the clip.
REFERENCE_TEXT = "I understand. I will be ready when you are."


def normalize_emotion(value: object) -> str:
    """Normalize a free-form emotion/delivery cue for prompts and cache keys."""
    if not isinstance(value, str) or not value.strip():
        return "neutral"
    return " ".join(value.casefold().split())
