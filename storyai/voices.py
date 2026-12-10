"""Qwen3-TTS voice references and engine construction."""

from __future__ import annotations

import abc
import json
from pathlib import Path
from typing import Dict

from storyai.state import RunState, write_json

__all__ = ["cast_voices", "TtsEngine", "create_engine"]


class TtsEngine(abc.ABC):
    """Interface implemented by the configured text-to-speech engine."""

    @abc.abstractmethod
    def synthesize(self, text: str, voice_ref: str, out_path: Path) -> None:
        """Synthesize text with a character voice into a WAV file."""


def cast_voices(bible: dict, state: RunState) -> Dict[str, dict]:
    """Save one Qwen reference path and voice persona per character.

    Existing Qwen reference paths are retained for stable cross-book voice
    identity. Descriptions always come from the current series bible.
    """
    path = state.step_path("audio", 0, 0, "voices")
    if state.is_done("audio", 0, 0, "voices"):
        mapping = json.loads(path.read_text(encoding="utf-8"))
        # A character added to the bible later (e.g. The System) gets a voice too.
        added = False
        for character in bible.get("characters", []):
            name = character.get("name") if isinstance(character, dict) else None
            if isinstance(name, str) and name.strip() and name.strip() not in mapping:
                mapping[name.strip()] = {
                    "qwen3_voice": f"voices/{name.strip().lower()}.wav",
                    "description": character.get("voice_description") or "",
                }
                added = True
        if added:
            write_json(path, mapping)
        return mapping

    existing: Dict[str, dict] = {}
    if path.is_file():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                existing = loaded
        except json.JSONDecodeError:
            pass

    mapping: Dict[str, dict] = {}
    for character in bible.get("characters", []):
        if not isinstance(character, dict):
            continue
        name = character.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        name = name.strip()
        old_entry = existing.get(name)
        voice_path = (
            old_entry.get("qwen3_voice")
            if isinstance(old_entry, dict)
            and isinstance(old_entry.get("qwen3_voice"), str)
            else None
        )
        mapping[name] = {
            "qwen3_voice": voice_path or f"voices/{name.lower()}.wav",
            "description": character.get("voice_description") or "",
        }

    mapping["narrator"] = {
        "qwen3_voice": "voices/narrator.wav",
        "description": (
            "adult male narrator with a calm, steady delivery and a "
            "naturally low-to-mid pitch"
        ),
    }

    write_json(path, mapping)
    state.mark_done("audio", 0, 0, "voices")
    return mapping


def create_engine(config) -> TtsEngine:
    """Construct the project's Qwen3-TTS engine."""
    from storyai.tts import Qwen3TtsEngine

    return Qwen3TtsEngine(config)
