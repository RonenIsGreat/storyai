"""Voice casting: deterministic Kokoro preset matching for each character.

Produces ``output/series/voices.json`` — a mapping of character name (plus
``"narrator"``) to a TTS voice reference::

    {
      "Mara": {"engine": "kokoro", "preset": "CATHY",
                "kokoro_voice": "af_river",
                "qwen3_voice": "voices/mara.wav", "description": "..."},
      "narrator": {"engine": "kokoro", "preset": "SAM",
                   "kokoro_voice": "am_michael",
                   "qwen3_voice": "voices/narrator.wav",
                   "description": "adult male narrator with a calm, steady delivery and a naturally low-to-mid pitch"}
    }

Each entry's ``kokoro_voice`` field holds the real Kokoro voice ID (e.g.
``"af_heart"``) that ``storyai.tts`` passes to the model; the ``preset``
key is the internal preset name used for matching; ``qwen3_voice`` is the
per-character wav path (``"voices/<name>.wav"``) used by the qwen3tts
engine.

Matching is pure and deterministic (no LLM, no randomness):
:func:`parse_description` extracts gender, age bucket and style keywords
from the bible's ``voice_description``; :func:`score_preset` scores every
preset in :data:`KOKORO_PRESETS` against that parse (a known gender
mismatch makes a preset ineligible; the age bucket and shared style
keywords add points); the highest-scoring preset wins, and ties break to
the alphabetically first preset name.

The preset metadata (gender/age/style) is an approximation of the real
Kokoro voices, embedded statically because the ``kokoro`` package is not
installed at this stage; it is used ONLY for deterministic matching.

Every character gets a UNIQUE real voice ID: no two entries (including the
narrator) share a ``kokoro_voice``. The pool holds at most 10 voices per
gender, so beyond that the best eligible preset may repeat (soft
constraint).

Cross-book stability: if ``voices.json`` already exists, characters that
are already mapped KEEP their assignment (even without a state.json
entry), but an existing entry is re-cast when its gender mismatches the
character's current description or its voice was claimed by a
higher-priority character. Priority order: the narrator reserves its
fixed voice first, then kept existing entries in file order, then
re-cast existing entries in file order, then new characters in bible
order.

The narrator always gets the fixed male preset :data:`NARRATOR_PRESET`.
"""

from __future__ import annotations

import abc
import json
import re
from pathlib import Path
from typing import Any, Dict, Optional

from storyai.state import RunState, write_json

__all__ = [
    "KOKORO_PRESETS",
    "NARRATOR_PRESET",
    "parse_description",
    "score_preset",
    "cast_voices",
    "TtsEngine",
    "create_engine",
]

#: Kokoro preset voices with approximate metadata (see module docstring).
#: ``kokoro_voice`` is the real Kokoro voice ID passed to the model.
KOKORO_PRESETS: Dict[str, dict] = {
    "AMY": {"gender": "female", "age": "middle", "style": ["warm", "calm"], "kokoro_voice": "af_heart"},
    "ALICE": {"gender": "female", "age": "young", "style": ["bright", "playful"], "kokoro_voice": "af_alloy"},
    "ALESSIA": {"gender": "female", "age": "young", "style": ["soft", "gentle"], "kokoro_voice": "af_aoede"},
    "ARIA": {"gender": "female", "age": "young", "style": ["energetic", "bright"], "kokoro_voice": "af_bella"},
    "ARIEL": {"gender": "female", "age": "young", "style": ["youthful", "playful"], "kokoro_voice": "af_jessica"},
    "AURELIA": {"gender": "female", "age": "middle", "style": ["warm", "confident"], "kokoro_voice": "af_kore"},
    "BELLAMY": {"gender": "male", "age": "young", "style": ["smooth", "youthful"], "kokoro_voice": "am_adam"},
    "BELLA": {"gender": "female", "age": "young", "style": ["bright", "energetic"], "kokoro_voice": "af_nicole"},
    "BERT": {"gender": "male", "age": "older", "style": ["serious", "gravelly"], "kokoro_voice": "am_onyx"},
    "BENJAMIN": {"gender": "male", "age": "middle", "style": ["calm", "confident"], "kokoro_voice": "am_echo"},
    "BRIAN": {"gender": "male", "age": "young", "style": ["energetic", "bright"], "kokoro_voice": "am_fenrir"},
    "BETH": {"gender": "female", "age": "middle", "style": ["calm", "gentle"], "kokoro_voice": "af_nova"},
    "CARL": {"gender": "male", "age": "middle", "style": ["deep", "serious"], "kokoro_voice": "am_liam"},
    "CATHY": {"gender": "female", "age": "young", "style": ["soft", "warm"], "kokoro_voice": "af_river"},
    "CECIL": {"gender": "male", "age": "older", "style": ["wise", "gravelly"], "kokoro_voice": "am_puck"},
    "CLAIRE": {"gender": "female", "age": "middle", "style": ["gentle", "calm"], "kokoro_voice": "af_sarah"},
    "COLE": {"gender": "male", "age": "young", "style": ["confident", "bright"], "kokoro_voice": "am_santa"},
    "DAN": {"gender": "male", "age": "middle", "style": ["warm", "calm"], "kokoro_voice": "am_adam"},
    "ERIC": {"gender": "male", "age": "young", "style": ["energetic", "confident"], "kokoro_voice": "am_echo"},
    "ERNEST": {"gender": "male", "age": "older", "style": ["deep", "serious"], "kokoro_voice": "am_fenrir"},
    "FRED": {"gender": "male", "age": "older", "style": ["gravelly", "raspy"], "kokoro_voice": "am_liam"},
    "FRIDA": {"gender": "female", "age": "middle", "style": ["warm", "melancholy"], "kokoro_voice": "af_sky"},
    "GISELLE": {"gender": "female", "age": "young", "style": ["soft", "bright"], "kokoro_voice": "af_alloy"},
    "HENRY": {"gender": "male", "age": "middle", "style": ["deep", "calm"], "kokoro_voice": "am_puck"},
    "HUGH": {"gender": "male", "age": "older", "style": ["deep", "gravelly"], "kokoro_voice": "am_santa"},
    "HUGO": {"gender": "male", "age": "young", "style": ["playful", "bright"], "kokoro_voice": "am_adam"},
    "JESSICA": {"gender": "female", "age": "young", "style": ["bright", "energetic"], "kokoro_voice": "af_aoede"},
    "JOAN": {"gender": "female", "age": "older", "style": ["calm", "wise"], "kokoro_voice": "af_bella"},
    "JOE": {"gender": "male", "age": "middle", "style": ["warm", "confident"], "kokoro_voice": "am_echo"},
    "JOHN": {"gender": "male", "age": "middle", "style": ["calm", "deep"], "kokoro_voice": "am_fenrir"},
    "JON": {"gender": "male", "age": "young", "style": ["smooth", "youthful"], "kokoro_voice": "am_liam"},
    "JUDY": {"gender": "female", "age": "middle", "style": ["warm", "calm"], "kokoro_voice": "af_kore"},
    "JULIE": {"gender": "female", "age": "young", "style": ["soft", "gentle"], "kokoro_voice": "af_jessica"},
    "KEN": {"gender": "male", "age": "middle", "style": ["confident", "serious"], "kokoro_voice": "am_puck"},
    "LIA": {"gender": "female", "age": "young", "style": ["youthful", "playful"], "kokoro_voice": "af_nicole"},
    "LIBBY": {"gender": "female", "age": "young", "style": ["bright", "warm"], "kokoro_voice": "af_nova"},
    "LILY": {"gender": "female", "age": "young", "style": ["soft", "youthful"], "kokoro_voice": "af_river"},
    "LIAM": {"gender": "male", "age": "young", "style": ["bright", "youthful"], "kokoro_voice": "am_santa"},
    "LOUISE": {"gender": "female", "age": "middle", "style": ["gentle", "calm"], "kokoro_voice": "af_sarah"},
    "MARCUS": {"gender": "male", "age": "middle", "style": ["deep", "confident"], "kokoro_voice": "am_adam"},
    "MARTHA": {"gender": "female", "age": "older", "style": ["gentle", "wise"], "kokoro_voice": "af_sky"},
    "MATILDA": {"gender": "female", "age": "older", "style": ["warm", "melancholy"], "kokoro_voice": "af_alloy"},
    "MATTHEW": {"gender": "male", "age": "young", "style": ["calm", "smooth"], "kokoro_voice": "am_echo"},
    "MEGAN": {"gender": "female", "age": "young", "style": ["energetic", "bright"], "kokoro_voice": "af_aoede"},
    "NORA": {"gender": "female", "age": "middle", "style": ["calm", "melancholy"], "kokoro_voice": "af_bella"},
    "OLIVER": {"gender": "male", "age": "young", "style": ["bright", "youthful"], "kokoro_voice": "am_eric"},
    "PAUL": {"gender": "male", "age": "middle", "style": ["calm", "serious"], "kokoro_voice": "am_fenrir"},
    "RUTH": {"gender": "female", "age": "older", "style": ["gentle", "wise"], "kokoro_voice": "af_jessica"},
    "SAM": {"gender": "male", "age": "middle", "style": ["calm", "smooth"], "kokoro_voice": "am_michael"},
    "SHARON": {"gender": "female", "age": "middle", "style": ["confident", "calm"], "kokoro_voice": "af_kore"},
    "STEVE": {"gender": "male", "age": "middle", "style": ["warm", "calm"], "kokoro_voice": "am_liam"},
    "SUE": {"gender": "female", "age": "older", "style": ["calm", "gentle"], "kokoro_voice": "af_nicole"},
    "THOMAS": {"gender": "male", "age": "middle", "style": ["deep", "serious"], "kokoro_voice": "am_puck"},
    "TOM": {"gender": "male", "age": "middle", "style": ["warm", "confident"], "kokoro_voice": "am_santa"},
    "VICTORIA": {"gender": "female", "age": "middle", "style": ["confident", "smooth"], "kokoro_voice": "af_nova"},
    "WILLIAM": {"gender": "male", "age": "older", "style": ["deep", "wise"], "kokoro_voice": "am_adam"},
    "ZOE": {"gender": "female", "age": "young", "style": ["bright", "playful"], "kokoro_voice": "af_river"},
}

#: Fixed neutral narrator preset (documented choice: mid-range male, calm).
NARRATOR_PRESET = "SAM"

_MALE_WORDS = r"male|man|boy|he|him"
_FEMALE_WORDS = r"female|woman|girl|she|her"
_YOUNG_WORDS = r"young|teen|child|youth|teenager"
_OLDER_WORDS = r"older|old|elderly|senior|mature|aging"
_MIDDLE_WORDS = r"middle-aged|midlife"

_ALL_STYLE_KEYWORDS = set(
    kw for meta in KOKORO_PRESETS.values() for kw in meta["style"]
)


def parse_description(description: str) -> Dict[str, Any]:
    """Parse a voice_description into gender, age bucket and style keywords.

    Word-boundary regexes are used so e.g. "her" inside another word never
    matches. Returns ``{"gender": ..., "age": ..., "styles": set(...)}``
    where gender/age are ``None`` when undetectable.
    """
    text = (description or "").lower()
    gender = None
    if re.search(rf"\b{_MALE_WORDS}\b", text):
        gender = "male"
    if re.search(rf"\b{_FEMALE_WORDS}\b", text):
        # Female signal wins on conflict (rare in practice).
        gender = "female"
    age = None
    if re.search(rf"\b{_OLDER_WORDS}\b", text):
        age = "older"
    if re.search(rf"\b{_YOUNG_WORDS}\b", text):
        # Younger signal wins on conflict (e.g. "young old-timer" is rare).
        age = "young"
    if re.search(rf"\b{_MIDDLE_WORDS}\b", text):
        age = "middle"
    words = set(re.findall(r"[a-z]+", text))
    return {"gender": gender, "age": age, "styles": words & _ALL_STYLE_KEYWORDS}


def score_preset(preset_meta: dict, parsed: dict) -> int:
    """Score *preset_meta* against a parsed description (deterministic).

    A known gender mismatch returns -1 (ineligible). Otherwise: +2 if the
    age buckets match, +1 if either side's age is unknown, +0 if both are
    known and differ; plus +1 per shared style keyword.
    """
    if parsed["gender"] is not None and parsed["gender"] != preset_meta["gender"]:
        return -1
    score = 0
    p_age, m_age = parsed["age"], preset_meta["age"]
    if p_age == m_age:
        score += 2
    elif p_age is None or m_age is None:
        score += 1
    score += len(parsed["styles"] & set(preset_meta["style"]))
    return score


def _best_preset(parsed: dict) -> str:
    """Highest-scoring eligible preset; alpha-first tie-break; documented fallback."""
    best_name: Optional[str] = None
    best_score = -1
    for name in sorted(KOKORO_PRESETS):
        score = score_preset(KOKORO_PRESETS[name], parsed)
        if score > best_score:
            best_name, best_score = name, score
    if best_name is None:
        # No eligible preset (shouldn't happen): first preset of the parsed
        # gender, else "AMY".
        for name in sorted(KOKORO_PRESETS):
            if KOKORO_PRESETS[name]["gender"] == parsed["gender"]:
                return name
        return "AMY"
    return best_name


def cast_voices(bible: dict, state: RunState) -> Dict[str, dict]:
    """Assign a unique Kokoro voice to every bible character and save voices.json.

    Runs the (is_done-guarded) ``("audio", 0, 0, "voices")`` step: on a
    completed step the saved mapping is read back and returned unchanged.
    Otherwise every character gets a UNIQUE real voice ID: the narrator
    reserves its fixed :data:`NARRATOR_PRESET` voice first, then existing
    ``voices.json`` entries are kept in file order (cross-book stability)
    as long as their gender matches the character's current description
    and their voice is still free; conflicting or stale entries are
    re-cast, and new characters are scored. Scoring picks the highest
    scoring eligible preset whose voice is unused (alpha-first tie-break);
    if no free eligible preset remains the best eligible preset wins even
    if its voice is already used (soft constraint). Each entry also carries
    a ``qwen3_voice`` wav path (``"voices/<name>.wav"``).
    """
    if state.is_done("audio", 0, 0, "voices"):
        path = state.step_path("audio", 0, 0, "voices")
        return json.loads(path.read_text(encoding="utf-8"))

    path = state.step_path("audio", 0, 0, "voices")
    existing: Dict[str, dict] = {}
    if path.is_file():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}

    # Bible characters in bible order: (name, current description).
    characters: list[tuple[str, str]] = []
    for character in bible.get("characters", []):
        if not isinstance(character, dict):
            continue
        name = character.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        characters.append((name, character.get("voice_description") or ""))
    names = {name for name, _ in characters}
    descriptions = dict(characters)

    # The narrator reserves its real voice before any character assignment.
    used: set = {KOKORO_PRESETS[NARRATOR_PRESET]["kokoro_voice"]}

    mapping: Dict[str, dict] = {}
    recast: list[str] = []  # existing names to re-score, in file order
    for name, entry in existing.items():
        if name == "narrator" or name not in names:
            continue
        description = descriptions[name]
        valid = (
            isinstance(entry, dict)
            and entry.get("preset") in KOKORO_PRESETS
            and entry.get("kokoro_voice")
            == KOKORO_PRESETS[entry["preset"]]["kokoro_voice"]
        )
        if not valid:
            recast.append(name)
            continue
        parsed_gender = parse_description(description)["gender"]
        gender_ok = (
            parsed_gender is None
            or parsed_gender == KOKORO_PRESETS[entry["preset"]]["gender"]
        )
        if gender_ok and entry["kokoro_voice"] not in used:
            mapping[name] = entry
            used.add(entry["kokoro_voice"])
        else:
            recast.append(name)

    def score_into(name: str, description: str) -> None:
        """Assign *name* a unique voice by scoring; soft fallback if none free."""
        parsed = parse_description(description)
        scored = [
            (score_preset(meta, parsed), pname)
            for pname, meta in sorted(KOKORO_PRESETS.items())
            if score_preset(meta, parsed) >= 0
        ]
        scored.sort(key=lambda item: (-item[0], item[1]))
        chosen = next(
            (pname for _score, pname in scored
             if KOKORO_PRESETS[pname]["kokoro_voice"] not in used),
            scored[0][1] if scored else _best_preset(parsed),
        )
        mapping[name] = {
            "engine": "kokoro",
            "preset": chosen,
            "kokoro_voice": KOKORO_PRESETS[chosen]["kokoro_voice"],
            "qwen3_voice": f"voices/{name.lower()}.wav",
            "description": description,
        }
        used.add(KOKORO_PRESETS[chosen]["kokoro_voice"])

    # Re-cast conflicting existing entries (file order) before new characters.
    for name in recast:
        score_into(name, descriptions[name])
    for name, description in characters:
        if name not in mapping:
            score_into(name, description)

    mapping["narrator"] = {
        "engine": "kokoro",
        "preset": NARRATOR_PRESET,
        "kokoro_voice": KOKORO_PRESETS[NARRATOR_PRESET]["kokoro_voice"],
        "qwen3_voice": "voices/narrator.wav",
        "description": (
            "adult male narrator with a calm, steady delivery and a "
            "naturally low-to-mid pitch"
        ),
    }

    write_json(path, mapping)
    state.mark_done("audio", 0, 0, "voices")
    return mapping


class TtsEngine(abc.ABC):
    """Common interface for TTS engines (see ``storyai.tts``)."""

    @abc.abstractmethod
    def synthesize(self, text: str, voice_ref: str, out_path: Path) -> None:
        """Synthesize *text* with the voice named by *voice_ref* (a character
        name or ``"narrator"``) to *out_path*."""


def create_engine(config) -> TtsEngine:
    """Select the TTS engine from ``config.tts_engine`` (lazy import).

    The engine classes are imported from ``storyai.tts`` inside this
    function so that ``import storyai.voices`` works while ``tts.py`` is
    still a stub. Any other value raises :class:`ValueError`.
    """
    engine = config.tts_engine
    if engine == "kokoro":
        from storyai.tts import KokoroEngine

        return KokoroEngine(config)
    if engine == "qwen3tts":
        from storyai.tts import Qwen3TtsEngine

        return Qwen3TtsEngine(config)
    raise ValueError(
        f"unknown tts_engine {engine!r}; allowed values: "
        + ", ".join(("kokoro", "qwen3tts"))
    )
