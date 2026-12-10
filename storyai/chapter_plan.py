"""Chapter plans: the scene cards a chapter is written from.

:class:`ChapterPlanMixin` (mixed into :class:`storyai.writer.Writer`) makes
each chapter's scene cards right before the chapter is written, from its
outline entry, the next chapter, what actually happened so far and the
continuity ledger, and saves them to ``chapters/chapter_NN.plan.json``.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence

from storyai.budget import fit_prompt, ledger_text
from storyai.dialogue_parse import (
    CastIndex,
)
from storyai.llm import LLMError
from storyai.metrics import canon_text
from storyai.progress import log_event
from storyai.scene_prompt import _INTERIORITY, _first_person_protagonist
from storyai.state import write_json

#: Longest scene a chapter plan may ask for (keeps prompts within context).
_MAX_SCENE_WORDS = 1500

#: How the chapter planner should spread interiority, per ``interiority`` setting.
_INTERIORITY_RULES = {
    "light": '"low" for almost every scene; "medium" only for a short sequel; never "high"',
    "medium": '"low" for action and dialogue scenes, "medium" for mixed, "high" only for a rare quiet turning point',
    "heavy": '"medium" for most scenes, "high" for quiet turning points, "low" for fights and chases',
}


def _positive_int(value: Any) -> Optional[int]:
    """A positive int from an int or digit string, else ``None``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if isinstance(value, int) and value > 0:
        return value
    return None


def _thread_ids(value: Any) -> List[str]:
    """Thread IDs (``T<n>``) named in a card field (a list or a string)."""
    items = value if isinstance(value, list) else [value] if isinstance(value, str) else []
    found: List[str] = []
    for item in items:
        for match in re.findall(r"\bT\d+\b", str(item), re.IGNORECASE):
            match = match.upper()
            if match not in found:
                found.append(match)
    return found


_DEAD = re.compile(r"\b(dead|deceased|killed|died)\b", re.IGNORECASE)


def dead_characters(ledger: Optional[Dict[str, Any]]) -> List[str]:
    """Names the continuity ledger marks as dead (``condition`` or ``where``)."""
    found: List[str] = []
    characters = (ledger or {}).get("characters") if isinstance(ledger, dict) else None
    for entry in characters if isinstance(characters, list) else []:
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
            continue
        state = " ".join(str(entry.get(key, "")) for key in ("condition", "where"))
        if _DEAD.search(state) and entry["name"] not in found:
            found.append(entry["name"])
    return found


def _validate_chapter_plan(obj: Any, max_scenes: int) -> None:
    """``{"scenes": [...]}``: 1..max_scenes cards, each with a summary."""
    if not isinstance(obj, dict) or not isinstance(obj.get("scenes"), list):
        raise ValueError("expected an object with a 'scenes' list")
    scenes = obj["scenes"]
    if not 1 <= len(scenes) <= max(1, max_scenes) + 1:
        raise ValueError(f"'scenes' must have 1 to {max_scenes} entries, got {len(scenes)}")
    for index, card in enumerate(scenes):
        if not isinstance(card, dict):
            raise ValueError(f"scenes[{index}] must be an object")
        for key in ("summary", "pov_goal", "turn"):
            if not isinstance(card.get(key), str) or not card[key].strip():
                raise ValueError(f"scenes[{index}] missing non-empty {key!r}")


class ChapterPlanMixin:
    """Scene cards for :class:`storyai.writer.Writer` (see module docstring)."""

    def plan_chapter(
        self,
        book: int,
        chapter: int,
        outline: Dict[str, Any],
        bible: Optional[Dict[str, Any]],
        ledger: Optional[Dict[str, Any]] = None,
        prior_summaries: Optional[Dict[int, str]] = None,
        threads_block: str = "",
        required_threads: Sequence[str] = (),
    ) -> Dict[str, Any]:
        """Create (or re-read) the scene cards for one chapter.

        Made right before the chapter is written, from the chapter's outline
        entry, the next chapter (so this one sets it up), what actually
        happened so far (summaries) and the current continuity ledger.
        Saved to ``chapters/chapter_NN.plan.json`` as ``{"scenes": [...]}``.

        *threads_block* lists the open threads and set-ups by ID (see
        :mod:`storyai.threads`); each card may name the IDs it ``advances``
        or ``resolves``. Every ID in *required_threads* (overdue, or due to
        be resolved now) must appear in some card; a plan that misses one is
        retried, and if the model still can't manage it the plan is accepted
        without the requirement and the miss is logged.
        """
        if self.state.is_done("write", book, chapter, "plan"):
            path = self.state.step_path("write", book, chapter, "plan")
            return json.loads(path.read_text(encoding="utf-8"))
        from storyai.planner import compact_cast, normalize_targets

        chapters = outline["chapters"]
        entry = chapters[chapter - 1]
        upcoming = chapters[chapter] if chapter < len(chapters) else None
        target = _positive_int(entry.get("target_words")) or self.config.words_per_chapter
        prior_summaries = prior_summaries or {}
        recent = [
            f"Chapter {num}: {prior_summaries[num]}"
            for num in range(max(1, chapter - 3), chapter)
            if prior_summaries.get(num)
        ]
        earlier_count = max(0, chapter - 4)
        narration_speaker = _first_person_protagonist(self.config, bible) or "narrator"
        pov = narration_speaker if narration_speaker != "narrator" else "the viewpoint character"
        # Scenes stay at or under _MAX_SCENE_WORDS so a scene, its revision
        # prompt and its output fit the model's context.
        min_scenes = max(1 if target < 1200 else 2, -(-target // _MAX_SCENE_WORDS))
        max_scenes = max(min_scenes, min(6, round(target / 600)))
        characters_list = bible.get("characters", []) if isinstance(bible, dict) else []
        plan_cast = CastIndex.from_characters(
            characters_list if isinstance(characters_list, list) else [], narration_speaker
        )
        dead = [plan_cast.resolve(name) or name for name in dead_characters(ledger)]

        def _check_no_dead(obj: Any) -> None:
            """A scene card may not bring a dead character back."""
            for index, card in enumerate(obj["scenes"]):
                names = card.get("characters") if isinstance(card.get("characters"), list) else []
                for name in names:
                    who = plan_cast.resolve(str(name)) or str(name)
                    if who in dead:
                        raise ValueError(
                            f"scenes[{index}] lists {who}, who is dead; leave them out "
                            "of 'characters' (others may still talk about them)"
                        )

        interiority_rule = _INTERIORITY_RULES.get(
            self.config.interiority, _INTERIORITY_RULES["medium"]
        )
        opening = (
            "\nThis is the first chapter: within its first scene the reader must learn "
            "what has happened, the rules that matter and what is at stake, shown "
            "through events (in a game story, also the game's own windows and "
            "announcements), not a lecture. "
            "Show what the viewpoint character's class or problem actually is.\n"
            if chapter == 1 else ""
        )
        head = (
            f"Plan the scenes of chapter {chapter} (about {target} words).\n\n"
            f"Genre: {self.config.genre}\nPoint of view: {pov} (first person)\n"
            if narration_speaker != "narrator" else
            f"Plan the scenes of chapter {chapter} (about {target} words).\n\n"
            f"Genre: {self.config.genre}\n"
        ) + opening
        build = lambda budget: head + (  # noqa: E731 - rebuilt per ledger budget

            "\nCast:\n" + compact_cast(bible)
            + (
                "\n\nFixed names, always exactly these words: " + canon_text(self.config)
                if canon_text(self.config) else ""
            )
            + (
                "\n\nDead (they never appear alive again; others may mention them): "
                + ", ".join(dead) if dead else ""
            )
            + "\n\nThis chapter (from the outline):\n" + json.dumps(entry, ensure_ascii=False)
            + (
                "\n\nNext chapter (set it up, don't play it out):\n"
                + json.dumps(
                    {k: upcoming.get(k) for k in ("title", "summary", "purpose") if upcoming.get(k)},
                    ensure_ascii=False,
                )
                if upcoming else "\n\nThis is the last chapter of the book."
            )
            + "\n\nWhat actually happened so far"
            + (f" ({earlier_count} earlier chapters not shown)" if earlier_count else "")
            + ":\n" + ("\n".join(recent) if recent else "Nothing yet; this is the start of the book.")
            + "\n\nContinuity ledger (current facts, open threads, jokes already used):\n"
            + (ledger_text(ledger, budget) if ledger else "{}")
            + f"""

Respond with a JSON object: {{"scenes": [{min_scenes} to {max_scenes} scene objects, in order]}}
Each scene object MUST have:
- "kind": "scene" (a goal meets opposition and ends in a turn) or "sequel" (a short, quieter reaction that ends in a decision). Mostly scenes; a sequel only after a big turn.
- "summary": 1-2 sentences: who does what, where, and what goes wrong or changes
- "pov_goal": what {pov} wants in this scene
- "opposition": who or what gets in the way (other characters should want things too)
- "turn": what changes or goes wrong by the end
- "characters": names of the characters who appear, exactly as in the cast list
- "location": where it happens
- "interiority": {interiority_rule}
- "target_words": this scene's length; the scenes add up to about {target} words
- "ends_with": the line of action or tension the scene ends on
- "advances" and "resolves": lists of thread IDs (like "T3") from the open threads below that this scene moves forward or settles; empty lists if none
Scenes connect by cause and effect. A named character dies only if this chapter's outline entry says so, and then that scene's "turn" says it plainly. In at least one scene {pov} makes a choice or takes an action that changes what happens; {pov} is never only pushed around. A character's name is used only after {pov} learns it (in the scene where that happens, say how). Don't reuse jokes or situations from the ledger. Don't resolve open threads early unless this chapter's summary does or the thread list says it must be resolved now."""
            + ("\n\nOpen threads and set-ups (IDs):\n" + threads_block if threads_block else "")
        )
        prompt = fit_prompt(self.llm, build, 2048, budgets=(12000, 8000, 5000, 2500, 1200))
        required = [str(t) for t in required_threads]

        def validate(obj: Any) -> None:
            _validate_chapter_plan(obj, max_scenes)
            _check_no_dead(obj)
            if required:
                named = set()
                for card in obj["scenes"]:
                    for key in ("advances", "resolves"):
                        named.update(_thread_ids(card.get(key)))
                missing = [t for t in required if t not in named]
                if missing:
                    raise ValueError(
                        "these threads must be advanced or resolved in this chapter: "
                        + ", ".join(missing)
                    )

        try:
            payload = self.llm.complete_json(
                prompt,
                schema_validator=validate,
                max_tokens=2048,
                temperature=self.config.plan_temperature,
                min_p=self.config.plan_min_p,
            )
        except LLMError as exc:
            # Second try: no thread requirement and a much shorter ledger.
            if required:
                log_event(
                    self.state.root, "threads",
                    "chapter plan could not place required threads " + ", ".join(required),
                    book, chapter,
                )
            log_event(
                self.state.root, "fallback",
                f"chapter plan retried with less context: {exc}"[:200], book, chapter,
            )
            payload = self.llm.complete_json(
                build(1200),
                schema_validator=lambda obj: (
                    _validate_chapter_plan(obj, max_scenes), _check_no_dead(obj)
                ),
                max_tokens=2048,
                temperature=self.config.plan_temperature,
                min_p=self.config.plan_min_p,
            )
        characters = bible.get("characters", []) if isinstance(bible, dict) else []
        cast = CastIndex.from_characters(
            characters if isinstance(characters, list) else [], narration_speaker
        )
        scenes = []
        for card in payload["scenes"]:
            card = dict(card)
            card["kind"] = "sequel" if str(card.get("kind", "")).strip().lower() == "sequel" else "scene"
            level = str(card.get("interiority", "")).strip().lower()
            level = level if level in _INTERIORITY else "low"
            if self.config.interiority == "light" and level == "high":
                level = "medium"  # light interiority: no long reflection at all
            card["interiority"] = level
            for key in ("advances", "resolves"):
                card[key] = _thread_ids(card.get(key))
            names = card.get("characters") if isinstance(card.get("characters"), list) else []
            resolved = [cast.resolve(str(n)) for n in names]
            card["characters"] = list(dict.fromkeys(n for n in resolved if n))
            card["target_words"] = _positive_int(card.get("target_words")) or target // len(payload["scenes"])
            scenes.append(card)
        low = max(150, int(target * 0.12))
        high = min(_MAX_SCENE_WORDS, max(low, int(target * 0.8)) if len(scenes) > 1 else max(low, target))
        for card, words in zip(scenes, normalize_targets(
            [c["target_words"] for c in scenes], target, low, high
        )):
            card["target_words"] = max(50, words)
        plan = {"scenes": scenes}
        write_json(self.state.step_path("write", book, chapter, "plan"), plan)
        self.state.mark_done("write", book, chapter, "plan")
        return plan
