"""Prose metrics: measure dialogue share, over-thinking tics and repetition.

Run it on one or more chapter files or folders to compare runs::

    python -m storyai.metrics output/book_01/chapters
    python -m storyai.metrics --config config.yaml chapter_01.md chapter_02.md

For each chapter it reads ``chapter_NN.blocks.json`` when present (exact
dialogue/narration split from the writer) and otherwise the ``.md`` file
(words inside double quotes count as dialogue). The report shows, per
chapter and in total:

- words and dialogue share (spoken words / all words)
- filter phrases per 1,000 words (``I felt``, ``I saw``, ``I realized`` ...)
- ``I felt`` / ``I wanted`` / ``like a`` per 1,000 words
- hits of the config's ``avoid_phrases`` (when ``--config`` is given),
  including variants with up to two extra words inside the phrase
  ("let out a long breath" counts as "let out a breath")
- the config's ``avoid_patterns`` per 1,000 words, against their limits
- runs of more than ``review.thought_run_max`` thought sentences in a row
- the most repeated 4-word phrases across all the files

The same functions drive the writer's per-scene review checks.

No LLM is involved, so it is safe to run at any time.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = [
    "ChapterMetrics", "measure_text", "measure_blocks", "load_chapter", "main",
    "avoid_pattern", "default_patterns", "review_patterns", "thought_runs",
    "repeated_feelings", "ngram_counts", "repeats_from_earlier",
    "canon_text", "canon_misses",
]

#: Narration phrases that filter the experience through the narrator.
FILTER_PATTERN = re.compile(
    r"\bI (?:felt|feel|saw|see|heard|hear|noticed|notice|realized|realised|"
    r"could feel|could see|could hear|wondered|thought)\b",
    re.IGNORECASE,
)
#: Individual tics tracked separately (label -> pattern).
TIC_PATTERNS: Dict[str, re.Pattern[str]] = {
    "I felt": re.compile(r"\bI felt\b", re.IGNORECASE),
    "I wanted": re.compile(r"\bI wanted\b", re.IGNORECASE),
    "like a": re.compile(r"\blike an? \b", re.IGNORECASE),
}
_QUOTE_PATTERN = re.compile(r"[\"“]([^\"“”]*)[\"”]")
_WORD_PATTERN = re.compile(r"[A-Za-z0-9']+")
#: A narration sentence that reports thinking or feeling rather than action.
THOUGHT_PATTERN = re.compile(
    r"\b(?:I (?:felt|feel|wanted|want|wondered|wonder|thought|think|knew|know|"
    r"hoped|hope|wished|wish|worried|worry|guessed|guess|figured|realized|realised|"
    r"supposed|imagined|remembered|needed|need|couldn't believe|didn't know|had no idea|"
    r"was (?:sure|scared|afraid|angry|tired|worried|embarrassed|nervous))|"
    r"maybe|probably|part of me|what if|why (?:did|would|was|were|do|does|is|am))\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
#: Feeling words whose repetition within one scene reads as over-thinking.
FEELING_WORDS = frozenset(
    "scared afraid terrified fear angry furious rage embarrassed embarrassment "
    "humiliated humiliation ashamed shame stupid sick nervous anxious panic dread "
    "relief relieved guilty guilt helpless hopeless numb dizzy disgusted disgust "
    "jealous lonely miserable desperate".split()
)
#: Common words ignored when deciding whether a 4-word phrase is distinctive.
_STOPWORDS = frozenset(
    "a an the and or but if of to in on at by for with from as is was were be been "
    "it its it's i i'm i'd i'll me my we us our you your he him his she her they them "
    "their this that there then than so not no do did didn't don't just like what "
    "had have has up down out into over".split()
)


def canon_text(config: object) -> str:
    """``canon`` as one prompt line: ``Janitor (Daniel's class; never Custodian); ...``."""
    parts = []
    for name, never, about in getattr(config, "canon", ()) or ():
        notes = [about] if about else []
        if never:
            notes.append("never " + " or ".join(never))
        parts.append(name + (f" ({'; '.join(notes)})" if notes else ""))
    return "; ".join(parts)


def canon_misses(config: object, text: str) -> List[Tuple[str, str, int]]:
    """``(wrong word, right name, count)`` for each ``canon`` never-word in *text*."""
    found = []
    for name, never, _about in getattr(config, "canon", ()) or ():
        for word in never:
            count = len(re.findall(rf"(?<![\w-]){re.escape(word)}(?![\w-])", text, re.IGNORECASE))
            if count:
                found.append((word, name, count))
    return found


def _words(text: str) -> List[str]:
    return _WORD_PATTERN.findall(text)


@dataclass
class ChapterMetrics:
    """Counts for one chapter (or a total over several)."""

    name: str
    words: int = 0
    dialogue_words: int = 0
    filter_hits: int = 0
    tics: Dict[str, int] = field(default_factory=dict)
    avoid_hits: Dict[str, int] = field(default_factory=dict)
    narration_text: str = ""
    #: ``avoid_patterns`` name -> hits in narration.
    pattern_hits: Dict[str, int] = field(default_factory=dict)
    #: Narration between spoken lines, in order (for thought-run checks).
    narration_stretches: List[str] = field(default_factory=list)

    @property
    def dialogue_share(self) -> float:
        return self.dialogue_words / self.words if self.words else 0.0

    def per_1k(self, count: int) -> float:
        return count * 1000 / self.words if self.words else 0.0

    def add(self, other: "ChapterMetrics") -> None:
        self.words += other.words
        self.dialogue_words += other.dialogue_words
        self.filter_hits += other.filter_hits
        for key, value in other.tics.items():
            self.tics[key] = self.tics.get(key, 0) + value
        for key, value in other.avoid_hits.items():
            self.avoid_hits[key] = self.avoid_hits.get(key, 0) + value
        for key, value in other.pattern_hits.items():
            self.pattern_hits[key] = self.pattern_hits.get(key, 0) + value
        self.narration_stretches.extend(other.narration_stretches)


def avoid_pattern(phrase: str) -> Optional[re.Pattern[str]]:
    """Regex for an avoid-phrase that also catches variants.

    Up to two extra words may sit between the phrase's words, so "let out
    a long, shaky breath" matches "let out a breath". Whole words only:
    "orbs" does not match "absorbs".
    """
    words = _words(phrase)
    if not words:
        return None
    gap = r"[^A-Za-z0-9']+(?:[A-Za-z0-9']+[^A-Za-z0-9']+){0,2}"
    body = gap.join(re.escape(word) for word in words)
    return re.compile(rf"(?<![A-Za-z0-9']){body}(?![A-Za-z0-9'])", re.IGNORECASE)


def default_patterns(
    filter_max: float = 3.0, simile_max: float = 2.5
) -> List[Tuple[str, str, float]]:
    """The built-in review patterns: filter phrases and ``like a`` similes."""
    return [
        ("filter_words", FILTER_PATTERN.pattern, filter_max),
        ("similes", TIC_PATTERNS["like a"].pattern, simile_max),
    ]


def review_patterns(config: object) -> List[Tuple[str, str, float]]:
    """Built-in patterns with the config's ``avoid_patterns`` added or replacing them."""
    patterns = {
        name: (name, pattern, limit)
        for name, pattern, limit in default_patterns(
            float(getattr(config, "filter_max_per_1k", 3.0)),
            float(getattr(config, "simile_max_per_1k", 2.5)),
        )
    }
    for name, pattern, limit in getattr(config, "avoid_patterns", ()) or ():
        patterns[name] = (name, pattern, float(limit))
    return list(patterns.values())


def _count_narration(
    metrics: ChapterMetrics,
    narration: str,
    avoid: Sequence[str],
    patterns: Sequence[Tuple[str, str, float]] = (),
) -> None:
    metrics.filter_hits = len(FILTER_PATTERN.findall(narration))
    metrics.tics = {label: len(p.findall(narration)) for label, p in TIC_PATTERNS.items()}
    metrics.narration_text = narration
    metrics.pattern_hits = {
        name: len(re.findall(pattern, narration, re.IGNORECASE))
        for name, pattern, _limit in patterns
    }


def _count_avoid(metrics: ChapterMetrics, full_text: str, avoid: Sequence[str]) -> None:
    hits: Dict[str, int] = {}
    for phrase in avoid:
        pattern = avoid_pattern(phrase)
        if pattern is None:
            continue
        count = len(pattern.findall(full_text))
        if count:
            hits[phrase] = count
    metrics.avoid_hits = hits


def thought_runs(stretches: Iterable[str], max_run: int = 3) -> List[str]:
    """Runs of more than *max_run* thought sentences in a row.

    *stretches* are pieces of narration between spoken lines; a spoken line
    ends a run. A thought sentence reports thinking or feeling
    (:data:`THOUGHT_PATTERN`) or is a question asked in narration. Returns
    the opening words of each run (empty list = none, or *max_run* 0).
    """
    if max_run <= 0:
        return []
    found: List[str] = []
    for stretch in stretches:
        run: List[str] = []
        for sentence in _SENTENCE_SPLIT.split(" ".join(stretch.split())):
            sentence = sentence.strip()
            if not sentence:
                continue
            if THOUGHT_PATTERN.search(sentence) or sentence.endswith("?"):
                run.append(sentence)
                continue
            if len(run) > max_run:
                found.append(" ".join(run)[:80])
            run = []
        if len(run) > max_run:
            found.append(" ".join(run)[:80])
    return found


def repeated_feelings(narration: str, max_count: int = 2) -> Dict[str, int]:
    """Feeling words used more than *max_count* times in *narration*."""
    if max_count <= 0:
        return {}
    counts = Counter(
        w for w in (word.casefold() for word in _words(narration)) if w in FEELING_WORDS
    )
    return {word: count for word, count in counts.items() if count > max_count}


def _distinctive(gram: Tuple[str, ...]) -> bool:
    return sum(1 for word in gram if word not in _STOPWORDS) >= 2


def ngram_counts(texts: Iterable[str], n: int = 4) -> Counter[str]:
    """Counts of distinctive *n*-word phrases (lower-cased) across *texts*."""
    counts: Counter[str] = Counter()
    for text in texts:
        words = [w.casefold() for w in _words(text)]
        for i in range(len(words) - n + 1):
            gram = tuple(words[i:i + n])
            if _distinctive(gram):
                counts[" ".join(gram)] += 1
    return counts


def repeats_from_earlier(
    narration: str, earlier: Counter[str], min_earlier: int = 2, top: int = 3
) -> List[Tuple[str, int]]:
    """Distinctive 4-word phrases in *narration* already used *min_earlier*+ times.

    *earlier* comes from :func:`ngram_counts` over the book's earlier
    chapters. Returns ``(phrase, earlier count)``, most-used first.
    """
    found = {
        gram: earlier[gram]
        for gram in ngram_counts([narration])
        if earlier.get(gram, 0) >= min_earlier
    }
    return sorted(found.items(), key=lambda item: (-item[1], item[0]))[:top]


def measure_text(
    name: str,
    text: str,
    avoid: Sequence[str] = (),
    patterns: Sequence[Tuple[str, str, float]] = (),
) -> ChapterMetrics:
    """Measure a Markdown chapter: quoted words count as dialogue."""
    metrics = ChapterMetrics(name=name)
    metrics.words = len(_words(text))
    quoted = _QUOTE_PATTERN.findall(text)
    metrics.dialogue_words = sum(len(_words(q)) for q in quoted)
    narration = _QUOTE_PATTERN.sub(" ", text)
    _count_narration(metrics, narration, avoid, patterns)
    _count_avoid(metrics, text, avoid)
    metrics.narration_stretches = [
        part for part in _QUOTE_PATTERN.split(text)[::2] if part.strip()
    ]
    return metrics


def measure_blocks(
    name: str,
    scene_store: dict,
    avoid: Sequence[str] = (),
    patterns: Sequence[Tuple[str, str, float]] = (),
) -> ChapterMetrics:
    """Measure a writer ``blocks.json`` scene store (exact dialogue split)."""
    metrics = ChapterMetrics(name=name)
    narration_parts: List[str] = []
    all_parts: List[str] = []
    stretches: List[str] = []
    for key in sorted(scene_store, key=lambda k: int(k) if str(k).isdigit() else 0):
        record = scene_store[key]
        blocks = record.get("blocks", []) if isinstance(record, dict) else []
        stretch: List[str] = []
        for block in blocks:
            text = block.get("text", "") if isinstance(block, dict) else ""
            count = len(_words(text))
            metrics.words += count
            all_parts.append(text)
            if block.get("window"):
                # A game window is neither speech nor the narrator's thoughts.
                if stretch:
                    stretches.append(" ".join(stretch))
                stretch = []
                continue
            if block.get("kind") == "dialogue":
                metrics.dialogue_words += count
                if stretch:
                    stretches.append(" ".join(stretch))
                stretch = []
            else:
                narration_parts.append(text)
                stretch.append(text)
        if stretch:
            stretches.append(" ".join(stretch))
    _count_narration(metrics, "\n".join(narration_parts), avoid, patterns)
    _count_avoid(metrics, "\n".join(all_parts), avoid)
    metrics.narration_stretches = stretches
    return metrics


def chapter_quality(name: str, scene_store: dict, config: object) -> Dict[str, object]:
    """One dashboard row for a written chapter (from its ``blocks.json`` store).

    Rates are per 1,000 words; ``revisions`` counts scene revisions kept and
    ``fallbacks`` the speaker notes (lines whose speaker had to be guessed).
    """
    patterns = review_patterns(config)
    measured = measure_blocks(
        name, scene_store, getattr(config, "avoid_phrases", ()) or (), patterns
    )
    revisions = fallbacks = 0
    for record in scene_store.values():
        review = record.get("review") if isinstance(record, dict) else None
        if isinstance(review, dict):
            revisions += int(review.get("revisions", 0) or 0)
            fallbacks += len(review.get("speaker_notes", []) or [])
    limits = {pattern_name: limit for pattern_name, _p, limit in patterns}
    return {
        "name": name,
        "words": measured.words,
        "dialogue": round(measured.dialogue_share * 100, 1),
        "dialogue_target": round(float(getattr(config, "dialogue_share", 0.35)) * 100),
        "filter_per_1k": round(measured.per_1k(measured.pattern_hits.get("filter_words", 0)), 1),
        "filter_max": limits.get("filter_words"),
        "simile_per_1k": round(measured.per_1k(measured.pattern_hits.get("similes", 0)), 1),
        "simile_max": limits.get("similes"),
        "avoid_hits": sum(measured.avoid_hits.values()),
        "thought_runs": len(
            thought_runs(measured.narration_stretches, int(getattr(config, "thought_run_max", 3)))
        ),
        "revisions": revisions,
        "fallbacks": fallbacks,
    }


def load_chapter(
    path: Path,
    avoid: Sequence[str] = (),
    patterns: Sequence[Tuple[str, str, float]] = (),
) -> ChapterMetrics:
    """Measure one chapter, preferring its ``.blocks.json`` sidecar."""
    path = Path(path)
    stem = path.name.split(".")[0]
    blocks_path = path.with_name(stem + ".blocks.json")
    if blocks_path.is_file():
        try:
            store = json.loads(blocks_path.read_text(encoding="utf-8"))
            if isinstance(store, dict):
                return measure_blocks(stem, store, avoid, patterns)
        except (OSError, json.JSONDecodeError):
            pass
    md_path = path.with_name(stem + ".md") if path.suffix != ".md" else path
    return measure_text(stem, md_path.read_text(encoding="utf-8"), avoid, patterns)


def _chapter_files(paths: Iterable[Path]) -> List[Path]:
    """Expand folders to chapter files; skip summaries and duplicates."""
    found: Dict[str, Path] = {}
    for path in paths:
        path = Path(path)
        candidates = (
            sorted(path.glob("chapter_*.md")) + sorted(path.glob("chapter_*.blocks.json"))
            if path.is_dir()
            else [path]
        )
        for candidate in candidates:
            if candidate.name.endswith(".summary.md"):
                continue
            key = str(candidate.with_name(candidate.name.split(".")[0]))
            found.setdefault(key, candidate)
    return [found[key] for key in sorted(found)]


def repeated_ngrams(texts: Iterable[str], n: int = 4, top: int = 10) -> List[Tuple[str, int]]:
    """The most frequent *n*-word phrases (lower-cased) across *texts*."""
    counts: Counter[str] = Counter()
    for text in texts:
        words = [w.casefold() for w in _words(text)]
        counts.update(" ".join(words[i:i + n]) for i in range(len(words) - n + 1))
    return [(gram, count) for gram, count in counts.most_common(top) if count > 1]


def format_report(
    chapters: List[ChapterMetrics],
    target_share: Optional[float] = None,
    patterns: Sequence[Tuple[str, str, float]] = (),
    thought_run_max: int = 3,
) -> str:
    total = ChapterMetrics(name="TOTAL")
    for chapter in chapters:
        total.add(chapter)
    rows = chapters + [total]
    tic_labels = list(TIC_PATTERNS)
    header = ["chapter", "words", "dialogue", "filter/1k"] + [f"{t}/1k" for t in tic_labels]
    lines = ["  ".join(f"{h:>11}" for h in header)]
    for row in rows:
        cells = [
            row.name,
            str(row.words),
            f"{row.dialogue_share * 100:.1f}%",
            f"{row.per_1k(row.filter_hits):.1f}",
        ] + [f"{row.per_1k(row.tics.get(t, 0)):.1f}" for t in tic_labels]
        lines.append("  ".join(f"{c:>11}" for c in cells))
    if target_share is not None:
        lines.append("")
        lines.append(
            f"Dialogue target: {target_share * 100:.0f}% "
            f"(measured {total.dialogue_share * 100:.1f}%)"
        )
    if total.avoid_hits:
        lines.append("")
        lines.append("Avoid-phrase hits: " + ", ".join(
            f"{phrase!r} x{count}" for phrase, count in sorted(total.avoid_hits.items())
        ))
    if patterns:
        lines.append("")
        lines.append("Patterns (per 1,000 words of the whole text, limit in brackets):")
        for name, _pattern, limit in patterns:
            rate = total.per_1k(total.pattern_hits.get(name, 0))
            flag = "  OVER" if rate > limit else ""
            lines.append(f"  {name:<16} {rate:5.1f}  ({limit:g}){flag}")
    runs = thought_runs(total.narration_stretches, thought_run_max)
    if thought_run_max > 0:
        lines.append("")
        lines.append(
            f"Thought runs (more than {thought_run_max} thought sentences in a row): {len(runs)}"
        )
        lines.extend(f"  - {run}..." for run in runs[:5])
    grams = repeated_ngrams(c.narration_text for c in chapters)
    if grams:
        lines.append("")
        lines.append("Most repeated 4-word phrases in narration:")
        lines.extend(f"  {count:>4}  {gram}" for gram, count in grams)
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="storyai.metrics", description="Measure prose quality of chapters."
    )
    parser.add_argument("paths", nargs="+", type=Path, help="chapter files or folders")
    parser.add_argument("--config", type=Path, help="config YAML (for avoid_phrases and dialogue_share)")
    args = parser.parse_args(argv)

    avoid: Sequence[str] = ()
    target: Optional[float] = None
    patterns: Sequence[Tuple[str, str, float]] = default_patterns()
    run_max = 3
    if args.config is not None:
        from storyai.config import Config

        config = Config.load(args.config)
        avoid = config.avoid_phrases
        target = config.dialogue_share
        patterns = review_patterns(config)
        run_max = config.thought_run_max

    files = _chapter_files(args.paths)
    if not files:
        print("error: no chapter files found", file=sys.stderr)
        return 1
    chapters = [load_chapter(path, avoid, patterns) for path in files]
    print(format_report(chapters, target, patterns, run_max))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
