"""Prose metrics: measure dialogue share, over-thinking tics and repetition.

Run it on one or more chapter files or folders to compare runs::

    python -m storyai.metrics output/book_01/chapters
    python -m storyai.metrics --config storyai/config.yaml chapter_01.md chapter_02.md

For each chapter it reads ``chapter_NN.blocks.json`` when present (exact
dialogue/narration split from the writer) and otherwise the ``.md`` file
(words inside double quotes count as dialogue). The report shows, per
chapter and in total:

- words and dialogue share (spoken words / all words)
- filter phrases per 1,000 words (``I felt``, ``I saw``, ``I realized`` ...)
- ``I felt`` / ``I wanted`` / ``like a`` per 1,000 words
- hits of the config's ``avoid_phrases`` (when ``--config`` is given)
- the most repeated 4-word phrases across all the files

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

__all__ = ["ChapterMetrics", "measure_text", "measure_blocks", "load_chapter", "main"]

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


def _count_narration(metrics: ChapterMetrics, narration: str, avoid: Sequence[str]) -> None:
    metrics.filter_hits = len(FILTER_PATTERN.findall(narration))
    metrics.tics = {label: len(p.findall(narration)) for label, p in TIC_PATTERNS.items()}
    metrics.narration_text = narration


def _count_avoid(metrics: ChapterMetrics, full_text: str, avoid: Sequence[str]) -> None:
    lowered = full_text.casefold()
    metrics.avoid_hits = {
        phrase: lowered.count(phrase.casefold())
        for phrase in avoid
        if phrase.strip() and phrase.casefold() in lowered
    }


def measure_text(name: str, text: str, avoid: Sequence[str] = ()) -> ChapterMetrics:
    """Measure a Markdown chapter: quoted words count as dialogue."""
    metrics = ChapterMetrics(name=name)
    metrics.words = len(_words(text))
    quoted = _QUOTE_PATTERN.findall(text)
    metrics.dialogue_words = sum(len(_words(q)) for q in quoted)
    narration = _QUOTE_PATTERN.sub(" ", text)
    _count_narration(metrics, narration, avoid)
    _count_avoid(metrics, text, avoid)
    return metrics


def measure_blocks(name: str, scene_store: dict, avoid: Sequence[str] = ()) -> ChapterMetrics:
    """Measure a writer ``blocks.json`` scene store (exact dialogue split)."""
    metrics = ChapterMetrics(name=name)
    narration_parts: List[str] = []
    all_parts: List[str] = []
    for key in sorted(scene_store, key=lambda k: int(k) if str(k).isdigit() else 0):
        record = scene_store[key]
        blocks = record.get("blocks", []) if isinstance(record, dict) else []
        for block in blocks:
            text = block.get("text", "") if isinstance(block, dict) else ""
            count = len(_words(text))
            metrics.words += count
            all_parts.append(text)
            if block.get("kind") == "dialogue":
                metrics.dialogue_words += count
            else:
                narration_parts.append(text)
    _count_narration(metrics, "\n".join(narration_parts), avoid)
    _count_avoid(metrics, "\n".join(all_parts), avoid)
    return metrics


def load_chapter(path: Path, avoid: Sequence[str] = ()) -> ChapterMetrics:
    """Measure one chapter, preferring its ``.blocks.json`` sidecar."""
    path = Path(path)
    stem = path.name.split(".")[0]
    blocks_path = path.with_name(stem + ".blocks.json")
    if blocks_path.is_file():
        try:
            store = json.loads(blocks_path.read_text(encoding="utf-8"))
            if isinstance(store, dict):
                return measure_blocks(stem, store, avoid)
        except (OSError, json.JSONDecodeError):
            pass
    md_path = path.with_name(stem + ".md") if path.suffix != ".md" else path
    return measure_text(stem, md_path.read_text(encoding="utf-8"), avoid)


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


def format_report(chapters: List[ChapterMetrics], target_share: Optional[float] = None) -> str:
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
    if args.config is not None:
        from storyai.config import Config

        config = Config.load(args.config)
        avoid = config.avoid_phrases
        target = config.dialogue_share

    files = _chapter_files(args.paths)
    if not files:
        print("error: no chapter files found", file=sys.stderr)
        return 1
    chapters = [load_chapter(path, avoid) for path in files]
    print(format_report(chapters, target))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
