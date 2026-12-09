"""The emotion palette shared by the emotion labeller and the TTS voice bank.

Every line in a chapter script carries an ``emotion`` from a fixed palette
and an ``intensity`` (``low`` or ``high``). A fixed palette, instead of
free-form cues, is what lets the TTS engine keep one reference clip per
character and emotion: Qwen3-TTS Base copies the delivery of its reference
clip, so an angry clip produces angry lines.

For each emotion this module holds the VoiceDesign direction used to render
the reference clip and the line spoken in it (Base needs the transcript of
the clip it clones from).
"""

from __future__ import annotations

from typing import Dict, Tuple

#: Transcript of the neutral identity reference clip. Qwen Base uses this
#: exact text when cloning lines from the clip.
REFERENCE_TEXT = "I understand. I will be ready when you are."

#: emotion -> (VoiceDesign delivery direction, reference line).
EMOTION_DIRECTIONS: Dict[str, Tuple[str, str]] = {
    "neutral": (
        "natural, conversational baseline delivery",
        REFERENCE_TEXT,
    ),
    "amused": (
        "amused and playful, a smile in the voice, a light chuckle",
        "Oh, that's actually pretty funny. I did not see that coming.",
    ),
    "excited": (
        "excited and energetic, quicker pace, bright and lifted",
        "Yes! That worked! Did you see that? We actually did it!",
    ),
    "angry": (
        "angry, tense and raised, hard emphasis on the words",
        "No. Stop. I'm done listening to this, do you hear me?",
    ),
    "annoyed": (
        "irritated and impatient, clipped, with a flat sigh",
        "Great. Just great. Can we please not do this right now?",
    ),
    "scared": (
        "frightened, shaky and breathless, quick uneven pace",
        "Wait, wait. Did you hear that? Something is out there.",
    ),
    "sad": (
        "sad and heavy, slow and quiet, the voice close to breaking",
        "I keep thinking I could have done something. Anything.",
    ),
    "sarcastic": (
        "dry and sarcastic, deadpan, drawn-out mocking emphasis",
        "Oh, sure. Because that plan worked so well last time.",
    ),
    "tense": (
        "tense and focused, low, controlled and urgent",
        "Stay low. Move when I move. Not a sound.",
    ),
    "whisper": (
        "whispering, very quiet and breathy, close to the listener",
        "Keep your voice down. They're right on the other side.",
    ),
    "shout": (
        "shouting loudly across a distance, forceful and strained",
        "Get down! Everybody get down, now!",
    ),
}

#: Every emotion the palette knows, in display order.
ALL_EMOTIONS: Tuple[str, ...] = tuple(EMOTION_DIRECTIONS)

#: Default palettes (config ``tts.emotions`` / ``tts.narration_emotions``).
DEFAULT_EMOTIONS: Tuple[str, ...] = ALL_EMOTIONS
DEFAULT_NARRATION_EMOTIONS: Tuple[str, ...] = ("neutral", "tense", "amused")

#: Valid intensities.
INTENSITIES: Tuple[str, ...] = ("low", "high")

#: Common synonyms the labeller may answer with, mapped onto the palette.
_SYNONYMS: Dict[str, str] = {
    "calm": "neutral",
    "flat": "neutral",
    "happy": "excited",
    "joyful": "excited",
    "thrilled": "excited",
    "eager": "excited",
    "playful": "amused",
    "teasing": "amused",
    "laughing": "amused",
    "furious": "angry",
    "rage": "angry",
    "irritated": "annoyed",
    "frustrated": "annoyed",
    "impatient": "annoyed",
    "afraid": "scared",
    "fearful": "scared",
    "nervous": "scared",
    "panicked": "scared",
    "terrified": "scared",
    "anxious": "tense",
    "urgent": "tense",
    "serious": "tense",
    "focused": "tense",
    "grief": "sad",
    "sorrowful": "sad",
    "upset": "sad",
    "mocking": "sarcastic",
    "dry": "sarcastic",
    "deadpan": "sarcastic",
    "ironic": "sarcastic",
    "quiet": "whisper",
    "whispering": "whisper",
    "hushed": "whisper",
    "yelling": "shout",
    "shouting": "shout",
    "screaming": "shout",
}


def normalize_emotion(value: object) -> str:
    """Normalize a free-form emotion/delivery cue for prompts and cache keys."""
    if not isinstance(value, str) or not value.strip():
        return "neutral"
    return " ".join(value.casefold().split())


def to_palette(value: object, palette: Tuple[str, ...] = ALL_EMOTIONS) -> str:
    """Map a label onto *palette*: exact name, known synonym, or ``neutral``.

    Only the first word or comma-separated part is considered, so cues like
    ``"angry, clipped"`` map to ``angry``.
    """
    text = normalize_emotion(value)
    first = text.replace(",", " ").split()[0] if text.split() else "neutral"
    for candidate in (text, first):
        if candidate in palette:
            return candidate
        mapped = _SYNONYMS.get(candidate)
        if mapped in palette:
            return mapped
    return "neutral"


def to_intensity(value: object) -> str:
    """Normalize an intensity to ``low`` or ``high`` (default ``low``)."""
    text = normalize_emotion(value)
    return "high" if text in {"high", "strong", "intense", "very"} else "low"
