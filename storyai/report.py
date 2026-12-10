"""What went wrong (or was worked around) while a book was made.

An unattended run keeps going when a step fails: it falls back, trims a
prompt, skips a review. Every such moment is a line in
``output/progress.log``. This module turns that log, the chapter metrics and
the open threads into:

- :func:`run_health`: live counts and the latest issues for the dashboard;
- :func:`book_report` / :func:`report_markdown`: a ``report.md`` written into
  each finished book's library folder (and ``output/series/report_book_NN``
  ``.md``/``.json``), so after the run you can see what to look at.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from .state import RunState

__all__ = ["EVENTS", "parse_log", "run_health", "book_report", "report_markdown"]

#: Event name -> (label, kind). ``issue``: something was skipped or worked
#: around and may show in the book; ``note``: routine and worth a glance.
EVENTS: Dict[str, tuple] = {
    "fallback": ("Steps that used a fallback", "issue"),
    "truncated": ("Scenes cut short at the context limit", "issue"),
    "audit": ("Continuity checks skipped", "issue"),
    "book_revision": ("Book review problems", "issue"),
    "refusal": ("Refusals or notes to the reader caught (redrafted)", "issue"),
    "rewrite": ("Scene rewrites (kept, rejected or failed)", "note"),
    "threads": ("Threads a chapter plan could not place", "issue"),
    "manuscript": ("Manuscript export problems", "issue"),
    "finalize": ("Finalize problems", "issue"),
    "preflight": ("Start-of-run warnings", "issue"),
    "context": ("Scene prompts trimmed to fit", "note"),
    "quality": ("Chapter quality redrafts", "note"),
    "emotion_fallback": ("Emotion voices using the neutral clip", "note"),
    "audio_regenerated": ("Lines re-voiced (length looked wrong)", "note"),
    "speaker": ("Speaker guesses", "note"),
    "cover": ("Cover notes", "note"),
}

_LINE = re.compile(r"^(\S+) event=(\S+)((?: (?:book|chapter|scene)=\d+)*) ?(.*)$")
_FIELD = re.compile(r"(book|chapter|scene)=(\d+)")
_cache: Dict[str, Any] = {}


def parse_log(root: Path | str) -> List[Dict[str, Any]]:
    """Every event line in ``<root>/progress.log`` (cached until it changes)."""
    path = Path(root) / "progress.log"
    try:
        stat = path.stat()
    except OSError:
        return []
    key = (str(path), stat.st_mtime_ns, stat.st_size)
    if _cache.get("key") == key:
        return _cache["events"]
    events: List[Dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8", errors="replace") as fh:
            for line in fh:
                match = _LINE.match(line.rstrip("\n"))
                if not match:
                    continue
                event = {"time": match.group(1), "event": match.group(2), "message": match.group(4)}
                for name, value in _FIELD.findall(match.group(3)):
                    event[name] = int(value)
                events.append(event)
    except OSError:
        return []
    _cache.update(key=key, events=events)
    return events


def _label(event: str) -> str:
    return EVENTS.get(event, (event.replace("_", " ").capitalize(), "note"))[0]


def _kind(event: str) -> str:
    return EVENTS.get(event, ("", "note"))[1]


def _issue_text(event: Dict[str, Any]) -> str:
    where = []
    if event.get("book"):
        where.append(f"book {event['book']}")
    if event.get("chapter"):
        where.append(f"ch {event['chapter']}")
    if event.get("scene"):
        where.append(f"scene {event['scene']}")
    return (", ".join(where) + ": " if where else "") + event["message"]


#: Logged at every start (see :func:`storyai.main.run_preflight`).
RUN_START = "run_start"


def _current_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """*events* without start markers, and without start-of-run warnings
    from before the latest start (they described an earlier start)."""
    starts = [i for i, e in enumerate(events) if e["event"] == RUN_START]
    latest = starts[-1] if starts else -1
    return [
        e for i, e in enumerate(events)
        if e["event"] != RUN_START and (e["event"] != "preflight" or i > latest)
    ]


def run_health(root: Path | str, recent: int = 8) -> Dict[str, Any]:
    """Counts per event type and book, and the newest issues (dashboard).

    Start-of-run warnings count only for the latest start.
    """
    events = _current_events(parse_log(root))
    books = sorted({e["book"] for e in events if e.get("book")})
    rows: Dict[str, Dict[str, Any]] = {}
    for event in events:
        row = rows.setdefault(event["event"], {
            "event": event["event"], "label": _label(event["event"]),
            "kind": _kind(event["event"]), "total": 0, "books": {},
        })
        row["total"] += 1
        book = str(event.get("book") or "-")
        row["books"][book] = row["books"].get(book, 0) + 1
    order = list(EVENTS)
    table = sorted(
        rows.values(),
        key=lambda r: (r["kind"] != "issue", order.index(r["event"]) if r["event"] in order else 99),
    )
    issues = [e for e in events if _kind(e["event"]) == "issue"]
    return {
        "books": books,
        "rows": table,
        "issues": sum(r["total"] for r in table if r["kind"] == "issue"),
        "recent": [
            {"time": e["time"], "label": _label(e["event"]), "text": _issue_text(e)}
            for e in issues[-recent:][::-1]
        ],
    }


def _chapter_score(post_path: Path) -> Optional[int]:
    try:
        post = json.loads(post_path.read_text(encoding="utf-8"))
        rounds = post.get("quality", {}).get("rounds", [])
    except (OSError, ValueError, AttributeError):
        return None
    scores = [r.get("score") for r in rounds if isinstance(r, dict) and isinstance(r.get("score"), int)]
    return scores[-1] if scores else None


def book_report(
    state: RunState,
    config: Any,
    book: int,
    num_chapters: int,
    title: str = "",
) -> Dict[str, Any]:
    """Everything :func:`report_markdown` shows for *book*."""
    from . import metrics as prose_metrics

    chapters = []
    for number in range(1, num_chapters + 1):
        md_path = state.step_path("write", book, number, "chapter")
        blocks = md_path.with_name(f"chapter_{number:02d}.blocks.json")
        row: Dict[str, Any] = {"chapter": number}
        try:
            store = json.loads(blocks.read_text(encoding="utf-8"))
            row.update(prose_metrics.chapter_quality(f"{book}.{number}", store, config))
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        row["score"] = _chapter_score(md_path.with_name(f"chapter_{number:02d}.post.json"))
        chapters.append(row)

    events = [
        e for e in parse_log(state.root)
        if e.get("book") == book or (not e.get("book") and e["event"] == "emotion_fallback")
    ]
    counts: Dict[str, int] = {}
    for event in events:
        counts[event["event"]] = counts.get(event["event"], 0) + 1
    issues = [_issue_text(e) for e in events if _kind(e["event"]) == "issue"]

    open_threads: List[str] = []
    try:
        data = json.loads(state.step_path("series", 0, 0, "threads").read_text(encoding="utf-8"))
        open_threads = [
            f"{t['id']}: {t['text']}" for t in data.get("threads", [])
            if t.get("status") == "open"
        ]
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        pass

    review: Dict[str, Any] = {}
    try:
        review = json.loads(state.step_path("write", book, 0, "book_review").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass

    return {
        "book": book,
        "title": title,
        "chapters": chapters,
        "events": {e: {"label": _label(e), "kind": _kind(e), "count": n} for e, n in counts.items()},
        "issues": issues,
        "open_threads": open_threads,
        "book_review": {
            "asked": len(review.get("issues", []) or []),
            "applied": sum(1 for i in review.get("issues", []) or [] if isinstance(i, dict) and i.get("applied")),
        },
    }


def report_markdown(report: Dict[str, Any]) -> str:
    """The report as Markdown (``report.md`` in the book's folder)."""
    lines = [f"# Run report: book {report['book']}" + (f" — {report['title']}" if report["title"] else ""), ""]
    events = report["events"]
    issue_count = sum(v["count"] for v in events.values() if v["kind"] == "issue")
    lines.append(
        "No steps had to be skipped or worked around."
        if not issue_count else
        f"{issue_count} step(s) were skipped or worked around; they are listed below."
    )
    lines.append("")
    if events:
        lines += ["## What happened", "", "| | Count |", "|---|---:|"]
        for event, info in sorted(events.items(), key=lambda kv: (kv[1]["kind"] != "issue", kv[1]["label"])):
            mark = "⚠ " if info["kind"] == "issue" else ""
            lines.append(f"| {mark}{info['label']} | {info['count']} |")
        lines.append("")
    if report["issues"]:
        lines += ["## Issues", ""]
        lines += [f"- {text}" for text in report["issues"][:60]]
        if len(report["issues"]) > 60:
            lines.append(f"- … and {len(report['issues']) - 60} more in output/progress.log")
        lines.append("")
    rows = [r for r in report["chapters"] if "words" in r]
    if rows:
        lines += [
            "## Chapters", "",
            "| Ch | Words | Dialogue | Filter /1k | Like a /1k | Thought runs | Revisions | Speaker guesses | Score |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            lines.append(
                f"| {r['chapter']} | {r['words']:,} | {r['dialogue']}% | {r['filter_per_1k']} | "
                f"{r['simile_per_1k']} | {r['thought_runs']} | {r['revisions']} | "
                f"{r['fallbacks']} | {r['score'] if r['score'] is not None else '–'} |"
            )
        total = sum(r["words"] for r in rows)
        lines += ["", f"Total: {total:,} words in {len(rows)} chapters.", ""]
    review = report.get("book_review") or {}
    if review.get("asked"):
        lines += [
            f"Book editor: asked for {review['asked']} scene rewrite(s), "
            f"{review['applied']} kept.", "",
        ]
    if report["open_threads"]:
        lines += ["## Threads still open after this book", ""]
        lines += [f"- {t}" for t in report["open_threads"][:40]]
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"
