"""Review cycles after drafting: scene cuts, chapter audit and quality bar,
and whole-book revision.

:class:`RevisionMixin` is mixed into :class:`storyai.writer.Writer` and uses
its drafting helpers (``_scene_prompt``, ``_complete_scene``,
``_blocks_from_draft``, ``_scene_checks``, ``_label_emotions``...). Every
cycle is automatic and every LLM verdict is checked in code before it is
acted on:

- **Quoted critiques** (:func:`quoted_issues`): an editor issue must quote
  the sentence it is about; issues whose quote is not in the draft are
  dropped (at most one whole-scene issue without a quote is kept).
- **Cut pass** (:meth:`RevisionMixin._cut_pass`): an editor names narration
  sentences to delete, up to ``review.cut_max_share`` of the scene; code
  removes the ones that really exist and keeps the result only if the scene
  fails no more checks than before.
- **Chapter cycle** (:meth:`RevisionMixin._post_process_chapter`), after
  the last scene of a chapter: a continuity audit against the ledger as it
  stood before the chapter, then a quality bar (``review.chapter_min_score``)
  that redrafts the weakest scene up to ``review.chapter_redrafts`` times.
  Progress is saved to ``chapter_NN.post.json`` so a resumed run does not
  repeat it.
- **Book revision** (:meth:`RevisionMixin.revise_book`), after every
  chapter of a book is written and before audio: a book editor reads all
  chapter summaries, scene cards and metrics and asks for up to
  ``review.book_revision_max_fixes`` single-scene rewrites that keep every
  event and fact. Progress is saved to ``book_review.json``.

A scene rewrite (:meth:`RevisionMixin._rewrite_scene`) sees the scenes
before it and the opening of the scene after it, so the chapter still reads
through, and it is kept only if it fails no more checks and keeps at least
half the length.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional

from storyai.llm import LLMError
from storyai.progress import log_event
from storyai.state import write_json

__all__ = ["RevisionMixin", "find_quote", "quoted_issues"]

_MARKER = re.compile(r"\[[^\[\]\n]{1,60}\]\s*")
_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"})


def _normalize(text: str) -> str:
    text = _MARKER.sub("", str(text)).translate(_QUOTES).casefold()
    return " ".join(text.split())


def find_quote(text: str, quote: str) -> bool:
    """True when *quote* (3+ words) appears in *text*, ignoring case,
    whitespace, curly quotes, surrounding quote marks and speaker markers."""
    needle = _normalize(quote).strip(" \"'").rstrip(".!?,;:").strip()
    if len(needle.split()) < 3:
        return False
    return needle in _normalize(text)


def quoted_issues(items: List[Any], prose: str) -> List[str]:
    """Editor issues as strings, keeping only those that quote the draft.

    Each item is ``{"quote", "problem"}`` (or a bare string). An issue whose
    quote is not in *prose* is dropped as invented; one issue without a
    quote (a problem with the whole scene) is kept.
    """
    issues: List[str] = []
    unquoted = 0
    for item in items:
        if isinstance(item, dict):
            quote = str(item.get("quote", "") or "").strip()
            problem = str(item.get("problem", "") or item.get("issue", "") or "").strip()
        elif isinstance(item, str):
            quote, problem = "", item.strip()
        else:
            continue
        if not problem:
            continue
        if quote:
            if find_quote(prose, quote):
                issues.append(f'"{quote}": {problem}')
        elif unquoted < 1:
            unquoted += 1
            issues.append(problem)
    return issues


def _remove_sentence(text: str, sentence: str) -> Optional[str]:
    """*text* without the first occurrence of *sentence* (flexible whitespace)."""
    words = sentence.split()
    pattern = r"\s+".join(re.escape(word) for word in words)
    match = re.search(pattern, text)
    if match is None:
        return None
    updated = text[: match.start()] + text[match.end():]
    updated = re.sub(r"[ \t]{2,}", " ", updated)
    updated = "\n".join(line.strip() for line in updated.splitlines())
    return re.sub(r"\n{3,}", "\n\n", updated).strip()


def _load(path) -> Dict[str, Any]:
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _words(text: Any, limit: int) -> str:
    """*text* cut to at most *limit* words."""
    words = str(text or "").split()
    return " ".join(words[:limit]) + (" ..." if len(words) > limit else "")


def _as_int(value: Any) -> Optional[int]:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return None


class RevisionMixin:
    """Review cycles for :class:`storyai.writer.Writer` (see module docstring)."""

    # ------------------------------------------------------------------
    # Scene level
    # ------------------------------------------------------------------

    def _cut_pass(
        self,
        prose: str,
        blocks: List[Dict[str, Any]],
        card: Dict[str, Any],
        target_words: int,
        cast: Any,
        character_names: set,
        narration_speaker: str,
        present_names: List[str],
    ) -> tuple:
        """Delete padding sentences an editor names; see module docstring."""
        cfg = self.config
        words = sum(len(block["text"].split()) for block in blocks)
        budget = int(words * cfg.cut_max_share)
        if words < 200 or budget < 5:
            return blocks, prose, None
        prompt = (
            "You are a strict fiction editor cutting padding from a scene.\n"
            f"Point of view: {cfg.pov}\n\n"
            "Scene ([Name] markers show who speaks):\n"
            + prose
            + '\n\nRespond with JSON: {"cuts": ["...", ...]}\n'
            f"List narration sentences to delete, each copied word for word, about {budget} "
            "words in total at most: sentences that repeat a feeling or thought already "
            "given, restate what just happened, explain a joke, or describe something "
            "that does nothing for the scene. Never list spoken lines (anything in "
            "quotes) or a sentence the plot needs. Return {\"cuts\": []} if nothing "
            "should go."
        )
        try:
            payload = self.review_llm.complete_json(
                prompt, max_tokens=700, temperature=cfg.json_temperature
            )
        except (LLMError, ValueError, TypeError):
            return blocks, prose, None
        cuts = payload.get("cuts") if isinstance(payload, dict) else None
        if not isinstance(cuts, list):
            return blocks, prose, None
        new_prose, removed, applied = prose, 0, 0
        for sentence in cuts:
            sentence = " ".join(str(sentence).split()).strip()
            if not sentence or any(mark in sentence for mark in ('"', "“", "”", "[")):
                continue
            count = len(sentence.split())
            if count < 3 or removed + count > budget:
                continue
            updated = _remove_sentence(new_prose, sentence)
            if updated is None:
                continue
            new_prose, removed, applied = updated, removed + count, applied + 1
        if not applied:
            return blocks, prose, None
        try:
            new_blocks, new_prose, _notes = self._blocks_from_draft(
                new_prose, cast, character_names, narration_speaker, present_names
            )
        except ValueError:
            return blocks, prose, None
        present = len(set(present_names))
        old_checks = self._scene_checks(blocks, card, target_words, present)
        new_checks = self._scene_checks(new_blocks, card, target_words, present)
        if len(new_checks) > len(old_checks):
            return blocks, prose, None
        return new_blocks, new_prose, {"sentences": applied, "words": removed}

    def _rewrite_scene(self, ctx: Any, index: int, problems: List[str], reason: str) -> bool:
        """Rewrite scene *index* of an open chapter to fix *problems*; True if kept."""
        record = ctx.scene_store.get(str(index))
        if record is None or not problems:
            return False
        self._say(f"Rewriting scene {index + 1} ({reason})")
        card = ctx.cards[index]
        target = ctx.targets[index]
        before = "\n\n".join(
            self._scene_text(ctx.scene_store[str(i)])
            for i in range(index)
            if str(i) in ctx.scene_store
        )
        following = ctx.scene_store.get(str(index + 1))
        next_text = ""
        if following is not None:
            next_text = " ".join(self._scene_text(following).split()[:80]) + " ..."
        prompt = self._scene_prompt(
            card["summary"], ctx.bible, ctx.prior_summaries, ctx.chapter, before, target,
            beat_index=index, beats=ctx.summaries, chapter_title=ctx.chapter_title,
            chapter_summary=ctx.chapter_summary, card=card, used_bits=ctx.used_bits,
            next_text=next_text,
        )
        current = record.get("prose") or self._scene_text(record)
        request = (
            prompt
            + "\n\nCURRENT VERSION OF THIS SCENE\n"
            + current
            + "\n\nRewrite this scene to fix these problems:\n- "
            + "\n- ".join(problems)
            + "\nKeep every event and fact, and roughly the same length. Keep the "
            "speaker markers. Return only the rewritten scene."
        )
        present = self._present_names(ctx, card, before)
        try:
            raw = self._complete_scene(request, self._scene_max_tokens(target))
            new_blocks, new_prose, notes = self._blocks_from_draft(
                raw, ctx.cast, ctx.character_names, ctx.narration_speaker, present
            )
        except (LLMError, ValueError) as exc:
            log_event(self.state.root, "rewrite", f"{reason}: failed ({exc})"[:200],
                      ctx.book, ctx.chapter, index + 1)
            return False
        count = len(set(present))
        old_checks = self._scene_checks(record["blocks"], card, target, count)
        new_checks = self._scene_checks(new_blocks, card, target, count)
        old_words = sum(len(b["text"].split()) for b in record["blocks"])
        new_words = sum(len(b["text"].split()) for b in new_blocks)
        if len(new_checks) > len(old_checks) or new_words < old_words * 0.5:
            log_event(self.state.root, "rewrite", f"{reason}: kept the old scene (rewrite was worse)",
                      ctx.book, ctx.chapter, index + 1)
            return False
        new_blocks = self._label_emotions(new_blocks)
        review = dict(record.get("review") or {})
        review.setdefault("rewrites", []).append({"reason": reason, "problems": problems[:5]})
        review["speaker_notes"] = list(notes)
        review["remaining"] = new_checks
        ctx.scene_store[str(index)] = {"blocks": new_blocks, "prose": new_prose, "review": review}
        write_json(ctx.blocks_path, ctx.scene_store)
        for note in notes:
            log_event(self.state.root, "speaker", note, ctx.book, ctx.chapter, index + 1)
        log_event(self.state.root, "rewrite", f"{reason}: scene rewritten", ctx.book, ctx.chapter, index + 1)
        return True

    # ------------------------------------------------------------------
    # Scene review, in batches per chapter
    # ------------------------------------------------------------------

    def _batch_review(self, ctx: Any) -> None:
        """Review, revise and label a fully drafted chapter in two batches.

        The chapter's scenes are drafted first (stage ``drafted``), then the
        reviewer cuts padding and critiques every scene (stage
        ``reviewed``), then the writer revises the scenes that the checks or
        the critique found problems in, up to ``review.max_revisions``
        times, and labels emotions (stage ``done``). With a separate
        reviewer model (``review_model_path``) this keeps the two models
        from switching for every scene. Each scene's stage is saved in its
        record, so a resumed run continues at the right scene and batch.
        """
        cfg = self.config

        def stage(index: int) -> str:
            record = ctx.scene_store.get(str(index)) or {}
            return str((record.get("review") or {}).get("stage") or "done")

        def before(index: int) -> str:
            return "\n\n".join(
                self._scene_text(ctx.scene_store[str(i)])
                for i in range(index) if str(i) in ctx.scene_store
            )

        # Reviewer batch: cut padding (applied in code), then critique.
        drafted = [i for i in range(len(ctx.cards)) if stage(i) == "drafted"]
        if drafted and cfg.review_enabled:
            self._speaker_llm = self.review_llm  # relabelling after a cut stays on this model
            try:
                for index in drafted:
                    self._say(f"Reviewing scene {index + 1} of {len(ctx.cards)}")
                    record = ctx.scene_store[str(index)]
                    review = dict(record.get("review") or {})
                    card, target = ctx.cards[index], ctx.targets[index]
                    blocks, prose = record["blocks"], record.get("prose") or self._scene_text(record)
                    if cfg.cut_pass:
                        present = self._present_names(ctx, card, before(index))
                        blocks, prose, cut = self._cut_pass(
                            prose, blocks, card, target, ctx.cast, ctx.character_names,
                            ctx.narration_speaker, present,
                        )
                        if cut:
                            review["cuts"] = cut
                    review["critique"] = self._critique(prose, card) if cfg.llm_critique else []
                    review["stage"] = "reviewed"
                    ctx.scene_store[str(index)] = {"blocks": blocks, "prose": prose, "review": review}
                    write_json(ctx.blocks_path, ctx.scene_store)
            finally:
                self._speaker_llm = None
        elif drafted:
            for index in drafted:
                ctx.scene_store[str(index)]["review"]["stage"] = "reviewed"
            write_json(ctx.blocks_path, ctx.scene_store)

        # Writer batch: revise what the checks and the critique found, label emotions.
        for index in range(len(ctx.cards)):
            if stage(index) != "reviewed":
                continue
            record = ctx.scene_store[str(index)]
            review = dict(record.get("review") or {})
            card, target = ctx.cards[index], ctx.targets[index]
            present = self._present_names(ctx, card, before(index))
            present_count = len(set(present))
            checks = self._scene_checks(record["blocks"], card, target, present_count)
            issues = list(checks) + list(review.get("critique") or [])
            review["issues"] = issues
            ctx.scene_store[str(index)] = dict(record, review=review)
            revisions = 0
            while cfg.review_enabled and issues and revisions < cfg.max_revisions:
                if not self._rewrite_scene(ctx, index, issues, "review"):
                    break
                revisions += 1
                checks = self._scene_checks(
                    ctx.scene_store[str(index)]["blocks"], card, target, present_count
                )
                issues = list(checks)  # later rounds fix what the checks still find
            record = ctx.scene_store[str(index)]
            review = dict(record.get("review") or review)
            review["revisions"] = revisions
            review["remaining"] = checks
            if not revisions:
                self._say(f"Labelling emotions in scene {index + 1}")
                record = dict(record, blocks=self._label_emotions(record["blocks"]))
            review["stage"] = "done"
            ctx.scene_store[str(index)] = dict(record, review=review)
            write_json(ctx.blocks_path, ctx.scene_store)

    # ------------------------------------------------------------------
    # Chapter level
    # ------------------------------------------------------------------

    def _scenes_text(self, ctx: Any) -> str:
        parts = []
        for index in range(len(ctx.cards)):
            record = ctx.scene_store.get(str(index))
            if record is not None:
                parts.append(f"SCENE {index + 1}\n{self._scene_text(record)}")
        return "\n\n".join(parts)

    def _post_process_chapter(self, ctx: Any) -> None:
        """Continuity audit, then the quality bar (see module docstring)."""
        cfg = self.config
        path = self.state.step_path("write", ctx.book, ctx.chapter, "post")
        post = _load(path)

        def save() -> None:
            write_json(path, post)

        if cfg.continuity_audit and ctx.ledger and "audit" not in post:
            self._say("Checking the chapter's continuity")
            post["audit"] = self._continuity_audit(ctx)
            save()
        if cfg.chapter_min_score and not post.get("quality", {}).get("done"):
            self._quality_bar(ctx, post, save)

    def _continuity_audit(self, ctx: Any) -> Dict[str, Any]:
        # The newest entries of each list, so long series still fit the context.
        facts = {
            key: (value[-25:] if isinstance(value, list) else value)
            for key, value in (ctx.ledger or {}).items()
            if key not in ("used_bits", "open_threads", "setups_open", "clues_revealed") and value
        }
        if not facts:
            return {"contradictions": [], "fixed": []}
        prompt = (
            "Check this chapter for continuity errors against the story facts as "
            "they stood before it.\n\nFacts before this chapter:\n"
            + json.dumps(facts, ensure_ascii=False)
            + "\n\nChapter:\n"
            + self._scenes_text(ctx)
            + '\n\nRespond with JSON: {"contradictions": [{"scene": <number>, "quote": "...", '
            '"fact": "...", "fix": "..."}]}\n'
            "List at most 5 real contradictions where the chapter does not show the "
            "change happening: a character somewhere they can't be, using an item they "
            "lost or never had, ignoring an injury, knowing something they never "
            "learned, or treating someone against how things stood between them. "
            "\"quote\" must copy the sentence word for word. Return "
            "{\"contradictions\": []} if there are none."
        )
        try:
            payload = self.review_llm.complete_json(
                prompt, max_tokens=900, temperature=self.config.json_temperature
            )
        except (LLMError, ValueError, TypeError) as exc:
            log_event(self.state.root, "audit", f"skipped: {exc}"[:200], ctx.book, ctx.chapter)
            return {"error": str(exc)[:200]}
        items = payload.get("contradictions") if isinstance(payload, dict) else None
        groups: Dict[int, List[str]] = {}
        found = []
        for item in items if isinstance(items, list) else []:
            if not isinstance(item, dict):
                continue
            quote = str(item.get("quote", "") or "").strip()
            fact = str(item.get("fact", "") or "").strip()
            fix = str(item.get("fix", "") or "").strip()
            index = self._scene_with_quote(ctx, quote, _as_int(item.get("scene")))
            if index is None or not fact:
                continue
            found.append({"scene": index + 1, "quote": quote, "fact": fact})
            groups.setdefault(index, []).append(
                f'"{quote}" contradicts the facts: {fact}.' + (f" {fix}" if fix else "")
            )
        fixed = [
            index + 1 for index, problems in sorted(groups.items())
            if self._rewrite_scene(ctx, index, problems, "continuity")
        ]
        return {"contradictions": found, "fixed": fixed}

    def _scene_with_quote(self, ctx: Any, quote: str, hint: Optional[int]) -> Optional[int]:
        """Index of the scene containing *quote* (the hinted 1-based scene first)."""
        if not quote:
            return None
        order = list(range(len(ctx.cards)))
        if hint is not None and 1 <= hint <= len(order):
            order.remove(hint - 1)
            order.insert(0, hint - 1)
        for index in order:
            record = ctx.scene_store.get(str(index))
            if record is not None and find_quote(self._scene_text(record), quote):
                return index
        return None

    def _quality_bar(self, ctx: Any, post: Dict[str, Any], save: Callable[[], None]) -> None:
        cfg = self.config
        quality = post.setdefault("quality", {"rounds": []})
        while True:
            self._say("Scoring the chapter")
            verdict = self._score_chapter(ctx)
            quality["rounds"].append(verdict or {"error": "no usable score"})
            save()
            if (
                verdict is None
                or verdict["score"] >= cfg.chapter_min_score
                or len(quality["rounds"]) > cfg.chapter_redrafts
            ):
                break
            problems = [verdict["problem"]]
            if verdict.get("quote"):
                problems = [f'"{verdict["quote"]}": {verdict["problem"]}']
            verdict["redrafted"] = self._rewrite_scene(
                ctx, verdict["weakest_scene"] - 1, problems, "quality"
            )
            save()
        quality["done"] = True
        save()

    def _score_chapter(self, ctx: Any) -> Optional[Dict[str, Any]]:
        cfg = self.config
        known = []
        for index in range(len(ctx.cards)):
            record = ctx.scene_store.get(str(index)) or {}
            remaining = (record.get("review") or {}).get("remaining") or []
            if remaining:
                known.append(f"Scene {index + 1}: " + "; ".join(str(r) for r in remaining[:3]))
        prompt = (
            f"Score this chapter of a {cfg.genre} novel like a demanding editor.\n"
            f"Point of view: {cfg.pov}\n"
            f"What the chapter must do: {ctx.chapter_summary or ctx.chapter_title}\n\n"
            + self._scenes_text(ctx)
            + ("\n\nProblems the automatic checks found:\n" + "\n".join(known) if known else "")
            + '\n\nRespond with JSON: {"score": <1-10>, "weakest_scene": <number>, '
            '"problem": "...", "quote": "..."}\n'
            "Score 1-10: does every scene change something, do other characters push "
            "back, is the dialogue lively, are thoughts short, is there no padding or "
            "repetition, does it end on a hook? 7 means solid published genre fiction. "
            "\"weakest_scene\" is the scene that most needs a rewrite, \"problem\" says "
            "what to fix in it, and \"quote\" copies one sentence from it that shows the "
            "problem."
        )
        try:
            payload = self.review_llm.complete_json(
                prompt, max_tokens=400, temperature=cfg.json_temperature
            )
        except (LLMError, ValueError, TypeError) as exc:
            log_event(self.state.root, "quality", f"skipped: {exc}"[:200], ctx.book, ctx.chapter)
            return None
        if not isinstance(payload, dict):
            return None
        score = _as_int(payload.get("score"))
        weakest = _as_int(payload.get("weakest_scene"))
        problem = str(payload.get("problem", "") or "").strip()
        if score is None or not 1 <= score <= 10:
            return None
        if weakest is None or not 1 <= weakest <= len(ctx.cards):
            weakest = 1
        quote = str(payload.get("quote", "") or "").strip()
        record = ctx.scene_store.get(str(weakest - 1))
        if quote and (record is None or not find_quote(self._scene_text(record), quote)):
            quote = ""
        log_event(self.state.root, "quality", f"score {score}/10, weakest scene {weakest}",
                  ctx.book, ctx.chapter)
        return {"score": score, "weakest_scene": weakest,
                "problem": problem or "Tighten it and raise the stakes.", "quote": quote}

    # ------------------------------------------------------------------
    # Book level
    # ------------------------------------------------------------------

    def revise_book(
        self,
        book: int,
        outline: Dict[str, Any],
        bible: Optional[Dict[str, Any]],
        ledger: Optional[Dict[str, Any]],
        threads_block: str = "",
    ) -> Dict[str, Any]:
        """Whole-book revision before audio (see module docstring)."""
        from storyai import metrics as prose_metrics

        cfg = self.config
        if not (cfg.review_enabled and cfg.book_revision and cfg.book_revision_max_fixes):
            return {}
        path = self.state.step_path("write", book, 0, "book_review")
        record = _load(path)
        if record.get("complete"):
            return record
        chapters = outline["chapters"]
        plans = {}
        for number in range(1, len(chapters) + 1):
            plan_path = self.state.step_path("write", book, number, "plan")
            if plan_path.is_file():
                plans[number] = json.loads(plan_path.read_text(encoding="utf-8")).get("scenes", [])

        if "issues" not in record:
            overview = []
            for number, entry in enumerate(chapters, start=1):
                summary_path = self.state.step_path("write", book, number, "summary")
                summary = (
                    summary_path.read_text(encoding="utf-8").strip()
                    if summary_path.is_file() else str(entry.get("summary", ""))
                )
                # Kept short so a 30-chapter book fits a 12k context.
                lines = [f"CHAPTER {number}: {entry.get('title', '')} ({entry.get('type', '')})",
                         f"What happened: {_words(summary, 70)}"]
                for scene_number, card in enumerate(plans.get(number, []), start=1):
                    lines.append(f"  Scene {scene_number}: {_words(card.get('summary', ''), 22)}")
                blocks_path = self._blocks_path(book, number)
                if blocks_path.is_file():
                    store = json.loads(blocks_path.read_text(encoding="utf-8"))
                    row = prose_metrics.chapter_quality(str(number), store, cfg)
                    lines.append(
                        f"  Metrics: {row['words']} words, {row['dialogue']}% dialogue, "
                        f"{row['thought_runs']} thought runs"
                    )
                overview.append("\n".join(lines))
            prompt = (
                f"You are the editor of a whole novel: book {book} of {cfg.num_books}. "
                "Below is every chapter: what happened, its scenes and its prose "
                "metrics. Find the book-level problems a reader would notice: the same "
                "situation or joke repeated in different chapters, a stretch where "
                "nothing changes, a chapter that drags or ends flat, a set-up or thread "
                "that is dropped, a character who disappears. Each fix must be a rewrite "
                "of ONE scene that keeps every event and fact, because later chapters "
                "depend on them: tighten it, sharpen it, vary it, add a mention or a "
                "callback, or strengthen its ending.\n\n"
                + "\n\n".join(overview)
                + (f"\n\nOpen threads:\n{threads_block}" if threads_block else "")
                + '\n\nRespond with JSON: {"issues": [{"chapter": <number>, "scene": '
                '<number>, "problem": "...", "fix": "..."}]}, at most '
                f"{cfg.book_revision_max_fixes} issues, most important first. Return "
                '{"issues": []} if the book needs none.'
            )
            try:
                payload = self.review_llm.complete_json(
                    prompt, max_tokens=1200, temperature=cfg.json_temperature
                )
                items = payload.get("issues") if isinstance(payload, dict) else None
            except (LLMError, ValueError, TypeError) as exc:
                log_event(self.state.root, "book_revision", f"skipped: {exc}"[:200], book)
                items = []
            issues = []
            for item in items if isinstance(items, list) else []:
                if not isinstance(item, dict):
                    continue
                number = _as_int(item.get("chapter"))
                scene = _as_int(item.get("scene")) or 1
                problem = str(item.get("problem", "") or "").strip()
                if number is None or not 1 <= number <= len(chapters) or not problem:
                    continue
                if not 1 <= scene <= max(1, len(plans.get(number, [])) or 1):
                    scene = 1
                issues.append({"chapter": number, "scene": scene, "problem": problem,
                               "fix": str(item.get("fix", "") or "").strip()})
            record = {"issues": issues[: cfg.book_revision_max_fixes], "done": []}
            write_json(path, record)

        if "issues" in record and not record.get("done"):
            self._say(f"Book editor asked for {len(record['issues'])} rewrites")
        for position, issue in enumerate(record["issues"]):
            if position in record["done"]:
                continue
            number = issue["chapter"]
            ctx = self._session_for(book, number, chapters[number - 1], bible, ledger)
            if ctx is not None:
                problem = issue["problem"] + (f" Fix: {issue['fix']}" if issue.get("fix") else "")
                issue["applied"] = self._rewrite_scene(ctx, issue["scene"] - 1, [problem], "book revision")
                if issue["applied"]:
                    ctx.persist()
            record["done"].append(position)
            write_json(path, record)
        record["complete"] = True
        write_json(path, record)
        return record
