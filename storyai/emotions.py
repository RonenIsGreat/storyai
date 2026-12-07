"""Emotion labels and reference speech used for expressive TTS."""

from __future__ import annotations

from typing import Dict, Tuple


# Each reference line is used to design one expressive voice clip per
# character/emotion pair. The transcript is passed to the clone model as-is.
EMOTION_REFERENCES: Dict[str, Tuple[str, str]] = {
    "neutral": (
        "I understand. I will be ready when you are.",
        "Speak in a natural, conversational, emotionally neutral manner.",
    ),
    "happy": (
        "You did it! I knew you could. That's wonderful!",
        "Speak with genuine happiness and warmth, with a light, lively pace.",
    ),
    "sad": (
        "I thought we had more time. I miss them so much.",
        "Speak with restrained sadness, softer volume, and a slower, heavier pace.",
    ),
    "angry": (
        "Don't you dare touch them. I warned you. Get out!",
        "Speak with controlled anger, firm emphasis, and sharper articulation.",
    ),
    "afraid": (
        "Wait. Did you hear that? Please, stay close to me.",
        "Speak with fear and tension, slightly breathless, without shouting.",
    ),
    "excited": (
        "We made it! Look at that! This is incredible!",
        "Speak with energetic excitement, quicker pace, and bright emphasis.",
    ),
    "sarcastic": (
        "Oh, brilliant. Exactly what I needed. What could possibly go wrong?",
        "Speak with dry sarcasm, deliberate timing, and a wry tone.",
    ),
    "curious": (
        "What is that? How does it work? Can I see?",
        "Speak with curious interest, clear questions, and an attentive tone.",
    ),
    "disgusted": (
        "That smells awful. Get it away from me. I can't look at it.",
        "Speak with clear disgust, pulling back slightly on the unpleasant words.",
    ),
    "embarrassed": (
        "I didn't mean to say that out loud. Can we forget it happened?",
        "Speak with embarrassment, hesitant starts, and a quieter delivery.",
    ),
}

EMOTION_LABELS = frozenset(EMOTION_REFERENCES)


def normalize_emotion(value: object) -> str:
    """Return a supported emotion label, defaulting missing values to neutral."""
    if not isinstance(value, str):
        return "neutral"
    normalized = value.strip().casefold()
    return normalized if normalized in EMOTION_LABELS else "neutral"
