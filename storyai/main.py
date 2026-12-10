"""StoryAI CLI: per-book pipeline (write, audio, finalize) with resume.

``run`` drives the whole series: planning (bible, arc), then per book —
outline, book title, per chapter (write, summarize, tag dialogue), book
summary, the ledger fold, then the audio phase (voice casting, synthesis,
MP3 encode) and finalize (move the chapter MP3s into
``final/<title-slug>/``).

Resume: every step is guarded by ``RunState.is_done`` (artifact exists
AND recorded in ``state.json``), so an interrupted run re-enters at the
first incomplete step and skips everything already done — including the
ledger fold, which is a per-chapter loop (one
``update_ledger(book, chapter, final=...)`` call per chapter; each folds
the chapter into its own ``ledger_chNN.json`` sub-step, chaining from the
previous chapter's sub-step) that resumes at the first unfolded chapter
after a crash. The last chapter's fold (``final=True``) writes the
book-level ``ledger.json`` and marks the book-level ledger step done.
On a fully completed rerun the writing phase makes zero LLM calls and
the audio phase zero synthesis calls.

The audio phase needs no LLM at all (the in-process GGUF is unloaded):
voice casting is deterministic and synthesis is pure TTS.

The TTS model is loaded lazily by Qwen3-TTS during audio synthesis, so the
writing CLI works without ``qwen-tts`` installed.

Trial runs (``trial`` in the config, or ``run --chapters N``) plan book 1,
write and optionally voice only its first N chapters, and stop before the
book summary and finalize; a later run continues with everything reused.
Finalize keeps each book's summary and final ledger under ``series/`` so
the next book is still planned from them after the work tree is deleted,
and finalized books are skipped on later runs.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from datetime import datetime
import sys
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

from .assemble import assemble_chapter
from .announce import announcement_segments
from .config import Config
from .dashboard import ProgressDashboard
from .cover import make_cover
from .finalize import BookMeta, finalize_book
from . import memory as scene_memory
from . import metrics as prose_metrics
from .threads import ThreadBook
from .llm import LLMClient, ModelPool, RoleLLM
from .planner import Planner, rebalance_targets
from .preflight import preflight
from .progress import ProgressReporter, log_event
from .report import book_report, report_markdown, run_health
from .state import RunState, atomic_write, write_json
from .tts import (
    TtsEngine,
    _cache_matches,
    _chapter_fingerprint,
    _write_cache_record,
)
from .voices import cast_voices, create_engine
from .writer import Writer, load_beats_yaml

#: The config in the project folder (next to the ``storyai`` package).
DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_text_if_exists(path: Path) -> Optional[str]:
    return path.read_text(encoding="utf-8") if path.is_file() else None


def _release_model(runtime: Any) -> None:
    """Release a model runtime when it offers explicit cleanup."""
    close = getattr(runtime, "close", None)
    if callable(close):
        close()


def _chapter_count(state: RunState, config: Config, book: int) -> int:
    """Chapters in *book*: the outline decides (adaptive planning), else the config."""
    count = state.book_chapter_count(book)
    return count if count else config.chapters_per_book


def _prior_book_context(
    state: RunState, book: int
) -> tuple[Optional[str], Optional[Dict[str, Any]]]:
    """Book *book - 1*'s summary and final ledger, for planning *book*.

    Read from the previous book's work tree, or from the copies finalize
    keeps under ``series/`` once that tree has been deleted.
    """
    if book <= 1:
        return None, None
    previous = book - 1

    def first_existing(step: str) -> Optional[Path]:
        for path in (
            state.step_path("write", previous, 0, step),
            state.step_path("series", previous, 0, step),
        ):
            if path.is_file():
                return path
        return None

    summary_path = first_existing("book_summary")
    summary = _read_text_if_exists(summary_path) if summary_path else None
    ledger_path = first_existing("ledger")
    ledger = None
    if ledger_path is not None:
        try:
            ledger = _read_json(ledger_path)
        except json.JSONDecodeError as exc:
            raise RuntimeError(
                f"prior book ledger is corrupt: {ledger_path} — "
                "inspect or delete it and re-run"
            ) from exc
    return summary, ledger


def _trial_message(config: Config, state: RunState, written: int, voiced: bool) -> str:
    """What a finished trial run produced and how to carry on."""
    chapters_dir = state.step_path("write", 1, 1, "chapter").parent
    lines = [
        f"Trial run finished: book 1, chapters 1-{written}"
        + (" with audio." if voiced else " (writing only, no audio)."),
        f"  Chapters: {chapters_dir}",
    ]
    if voiced:
        lines.append(f"  Audio:    {state.step_path('audio', 1, 1, 'mp3').parent}")
    cover = state.step_path("audio", 1, 0, "cover")
    if cover.is_file():
        lines.append(f"  Cover:    {cover}")
    report = state.root / "book_01" / "report.md"
    if report.is_file():
        lines.append(f"  Report:   {report}")
    lines += [
        "  Measure:  python -m storyai.metrics "
        f"{chapters_dir} --config <your config>",
        "To continue (everything done so far is reused):",
        "  - more trial chapters: raise trial.chapters, or run --chapters N",
        "  - voice the trial chapters: python -m storyai.main audio",
        "  - the whole series: remove the trial section, or run --full",
    ]
    return "\n".join(lines)


def _report_quality(reporter: Any, writer: Writer, config: Config, book: int, chapter: int) -> None:
    """Send a written chapter's prose metrics to the progress display."""
    add = getattr(reporter, "add_chapter_quality", None)
    path = writer._blocks_path(book, chapter)
    if not callable(add) or not path.is_file():
        return
    try:
        store = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    if isinstance(store, dict):
        add(book, chapter, prose_metrics.chapter_quality(f"{book}.{chapter}", store, config))


def _title_record(state: RunState, book: int) -> Dict[str, Any]:
    path = state.step_path("plan", book, 0, "title")
    try:
        record = _read_json(path)
        return record if isinstance(record, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _remember_series_name(config: Config, state: RunState, book: int, book_title: str) -> None:
    """Fix the series name once: the arc's choice, else book 1's title."""
    path = state.step_path("plan", 0, 0, "series")
    if not config.series_title and not path.is_file() and book == 1:
        write_json(path, {"title": book_title})


def _make_book_cover(
    config: Config, state: RunState, planner: Planner, book: int, book_title: str
) -> Optional[Path]:
    """Make ``book_XX/cover.jpg`` (see :mod:`storyai.cover`); ``None`` if off."""
    if not config.cover_enabled:
        return None
    out = state.step_path("audio", book, 0, "cover")
    result = make_cover(
        out,
        title=book_title,
        author=config.author,
        series=planner.series_name(book_title) if config.num_books > 1 else "",
        book_number=book if config.num_books > 1 else None,
        cover_art=str(_title_record(state, book).get("cover_art", "")),
        genre=config.genre.split(",")[0].strip(),
        style=config.cover_style,
        model=config.cover_model,
        steps=config.cover_steps,
        log=lambda message: log_event(state.root, "cover", message, book),
    )
    if result is None:
        return None
    log_event(state.root, "cover", f"cover ready ({result['art']}): {result['path']}", book)
    return Path(result["path"])


def _write_book_report(
    config: Config, state: RunState, book: int, num_chapters: int, book_title: str
) -> None:
    """Write the book's run report (see :mod:`storyai.report`).

    ``book_XX/report.md`` goes into the library folder with the book;
    ``series/report_book_XX.md`` and ``.json`` stay in ``output/``. A report
    problem is logged and never stops the run.
    """
    try:
        report = book_report(state, config, book, num_chapters, book_title)
        text = report_markdown(report)
        atomic_write(state.root / f"book_{book:02d}" / "report.md", text)
        atomic_write(state.root / "series" / f"report_book_{book:02d}.md", text)
        write_json(state.root / "series" / f"report_book_{book:02d}.json", report)
    except Exception as exc:  # noqa: BLE001 - a report must never stop a run
        log_event(state.root, "finalize", f"run report failed: {exc}"[:300], book)


def _book_meta(
    config: Config,
    state: RunState,
    planner: Planner,
    book: int,
    book_title: str,
    outline: Dict[str, Any],
    cover: Optional[Path],
) -> BookMeta:
    """How the finished book is named and tagged (Audiobookshelf)."""
    record = _title_record(state, book)
    series = planner.series_name(book_title) if config.num_books > 1 else ""
    return BookMeta(
        title=book_title,
        author=config.author,
        series=series,
        sequence=book if series else None,
        narrator=config.narrator,
        chapter_titles=[
            " ".join(str(c.get("title", "") or "").split()) for c in outline.get("chapters", [])
        ],
        description=str(record.get("blurb", "") or ""),
        genre=config.genre,
        year=datetime.now().year,
        cover=cover,
    )


def _track(reporter: Any, method: str, *args: Any, **kwargs: Any) -> None:
    """Send a progress event if the reporter supports it (tests may pass doubles)."""
    handler = getattr(reporter, method, None)
    if callable(handler):
        handler(*args, **kwargs)


def _setup_progress(reporter: Any, config: Config, state: RunState) -> None:
    """Declare the run's books to the progress model and mark work already on disk.

    Planned books use their outline's chapter targets; unplanned books an
    estimate from the config. Finished steps found in ``state.json`` (a
    resumed run, or an ``audio`` run after writing) count as done.
    """
    if not callable(getattr(reporter, "progress_setup", None)):
        return
    books = [1] if config.trial_active else list(range(1, config.num_books + 1))
    plans: Dict[int, List[int]] = {}
    for book in books:
        targets: List[int] = []
        outline_path = state.step_path("plan", book, 0, "outline")
        if state.is_done("plan", book, 0, "outline") and outline_path.is_file():
            try:
                targets = [
                    int(c.get("target_words") or config.words_per_chapter)
                    for c in _read_json(outline_path)["chapters"]
                ]
            except (OSError, ValueError, KeyError, TypeError):
                targets = []
        if not targets:
            total = config.target_words_for_book(book)
            count = max(1, _estimated_chapters(config, book))
            targets = [max(1, total // count)] * count
        if config.trial_active:
            targets = targets[: config.trial_chapters]
        plans[book] = targets
    reporter.progress_setup(
        plans,
        audio=(config.trial_audio if config.trial_active else True),
        review=config.review_enabled and config.book_revision and config.adaptive_planning,
        trial=config.trial_active,
    )
    if state.is_done("plan", 0, 0, "arc"):
        reporter.progress_done("series_plan")
    for book, targets in plans.items():
        finalized = state.is_done("audio", book, 0, "finalized")
        if finalized or state.is_done("plan", book, 0, "title"):
            reporter.progress_done("book_plan", book)
        review_path = state.step_path("write", book, 0, "book_review")
        if finalized or (review_path.is_file() and '"complete": true' in review_path.read_text(encoding="utf-8")):
            reporter.progress_done("book_review", book)
        for chapter in range(1, len(targets) + 1):
            if finalized or state.is_done("write", book, chapter, "ledger_ch"):
                reporter.progress_done("write", book, chapter, _chapter_words(state, book, chapter))
            if finalized or state.is_done("audio", book, chapter, "mp3"):
                reporter.progress_done("audio", book, chapter)


def _estimated_chapters(config: Config, book: int) -> int:
    if not config.adaptive_planning:
        return config.chapters_per_book
    low, high = config.chapter_count_range(book)
    guess = round(config.target_words_for_book(book) / config.words_per_chapter)
    return max(low, min(high, guess))


def _chapter_words(state: RunState, book: int, chapter: int) -> Optional[int]:
    path = state.step_path("write", book, chapter, "chapter")
    try:
        return len(path.read_text(encoding="utf-8").split())
    except OSError:
        return None


def _rebalance_outline(
    config: Config, outline: Dict[str, Any], book: int, chapter: int, written: int
) -> Dict[str, Any]:
    """Outline with chapters *chapter*.. retargeted after *written* words.

    Adaptive planning only. When the words already written plus the
    remaining outline targets run more than ``book_length.tolerance``
    over the book budget, the remaining targets are scaled down
    (:func:`~storyai.planner.rebalance_targets`); they never grow. The result depends only
    on chapters already on disk, so a resumed run gets the same targets.
    The saved ``outline.json`` is not changed.
    """
    chapters = outline["chapters"]
    planned = [
        int(c.get("target_words") or config.words_per_chapter)
        for c in chapters[chapter - 1:]
    ]
    targets = rebalance_targets(
        planned,
        written,
        config.target_words_for_book(book),
        config.chapter_words_min,
        config.chapter_words_max,
        config.length_tolerance,
    )
    if targets == planned:
        return outline
    updated = [dict(c) for c in chapters]
    for entry, words in zip(updated[chapter - 1:], targets):
        entry["target_words"] = words
    return dict(outline, chapters=updated)


def run_pipeline(
    config: Config,
    state: RunState,
    llm: LLMClient,
    engine: Optional[TtsEngine] = None,
    reporter: Optional[ProgressReporter] = None,
    run=None,
    export: str = "m4b",
    review_llm: Any = None,
    final_root: Path = Path("final"),
) -> None:
    """Run the full pipeline (write, audio, finalize) for the series.

    *review_llm* (optional) is the reviewer model's client; see
    :func:`make_models`. Finished books go under *final_root*.

    With ``config.trial_active`` only book 1 runs: it is fully planned
    (book plan, outline, title), then only its first ``trial_chapters``
    chapters are written and, with ``trial_audio``, voiced. The book is
    not summarized or finalized, so a later run (more trial chapters, or
    no trial) continues from there with everything reused.

    Per book: plan (with ``book_length`` set: book plan, then an outline
    whose chapter count and lengths the planner chooses, then a
    critique-and-revise pass), title, then per chapter: scene cards (adaptive
    planning only), write, summarize and fold into the continuity ledger, so
    each chapter is planned and written from the latest state. Then the
    book summary, voicing (per-chapter synthesis + MP3 encode) and
    finalization (chapter MP3s moved to ``final/<slug>/``). ``export`` is a
    legacy argument kept for compatibility: it has no effect.
    """
    if engine is None:
        engine = create_engine(config)
    if reporter is None:
        reporter = ProgressReporter(
            root=state.root,
            total_words=config.total_words,
        )
        reporter.start(config.num_books, config.total_chapters)

    planner = Planner(config, state, llm, review_llm)
    writer = Writer(config, state, llm, review_llm)
    writer.report = getattr(reporter, "set_detail", None)
    _setup_progress(reporter, config, state)

    reporter.set_step("plan")
    series_planned = state.is_done("plan", 0, 0, "arc")
    if not series_planned:
        _track(reporter, "progress_begin", "series_plan")
    reporter.set_detail("Building series bible")
    bible = planner.series_bible()
    reporter.set_detail("Writing a sample of the narration voice")
    planner.voice_sample(bible)
    reporter.set_detail("Planning the book arc")
    arc = planner.series_arc(bible)
    if not series_planned:
        _track(reporter, "progress_end", "series_plan")

    books = [1] if config.trial_active else range(1, config.num_books + 1)
    for book in books:
        if state.is_done("audio", book, 0, "finalized"):
            continue  # voiced and moved to final/ by an earlier run
        reporter.set_book(book, config.num_books)
        arc_entry = arc[book - 1]
        prior_book_summary, final_ledger = _prior_book_context(state, book)
        book_planned = state.is_done("plan", book, 0, "title")
        if not book_planned:
            _track(reporter, "progress_begin", "book_plan", book)
        if config.adaptive_planning:
            reporter.set_detail("Planning the book")
            book_plan = planner.book_plan(
                book, arc_entry, prior_book_summary=prior_book_summary,
                final_ledger=final_ledger,
            )
            reporter.set_detail("Outlining chapters")
            outline = planner.adaptive_outline(
                book, arc_entry, book_plan,
                prior_book_summary=prior_book_summary, final_ledger=final_ledger,
            )
        else:
            outline = planner.book_outline(
                book,
                arc_entry,
                prior_book_summary=prior_book_summary,
                final_ledger=final_ledger,
            )
        book_title = planner.book_title(
            book,
            arc_entry,
            prior_book_summary=prior_book_summary,
        )
        _remember_series_name(config, state, book, book_title)
        threads = ThreadBook(state)
        threads.add_arc_setups(book, arc_entry)
        threads.save()
        num_chapters = len(outline["chapters"])
        last_chapter = (
            min(num_chapters, config.trial_chapters) if config.trial_active else num_chapters
        )
        _track(
            reporter, "progress_plan_book", book,
            [int(c.get("target_words") or config.words_per_chapter)
             for c in outline["chapters"][:last_chapter]],
        )
        if book_planned:
            _track(reporter, "progress_done", "book_plan", book)
        else:
            _track(reporter, "progress_end", "book_plan", book)
        ledger = final_ledger
        written_words = 0  # words in this book's chapters so far
        for chapter in range(1, last_chapter + 1):
            reporter.set_chapter(chapter, num_chapters)
            chapter_done = state.is_done("write", book, chapter, "ledger_ch")
            # A chapter resumed part-way is finished but not timed.
            chapter_resumed = writer._sidecar_path(book, chapter).is_file()
            if not chapter_done:
                _track(reporter, "progress_begin", "write", book, chapter)
            prior_summaries: Dict[int, str] = {}
            for prev in range(1, chapter):
                text = _read_text_if_exists(
                    state.step_path("write", book, prev, "summary")
                )
                if text is not None:
                    prior_summaries[prev] = text

            if config.adaptive_planning:
                outline = _rebalance_outline(
                    config, outline, book, chapter, written_words
                )
            entry = outline["chapters"][chapter - 1]
            if config.adaptive_planning:
                reporter.set_step("plan_chapter")
                threads_block, required = threads.schedule(
                    book, chapter, num_chapters,
                    final_book=(book == config.num_books),
                    max_age=config.thread_max_age,
                )
                chapter_plan = writer.plan_chapter(
                    book, chapter, outline, bible, ledger=ledger,
                    prior_summaries=prior_summaries,
                    threads_block=threads_block, required_threads=required,
                )
                threads.touch(chapter_plan["scenes"], book, chapter)
                threads.save()
                entry = dict(entry, scenes=chapter_plan["scenes"])

            reporter.set_step("write_scene")
            chapter_was_cached = state.is_done("write", book, chapter, "chapter")
            text = writer.write_chapter(
                book,
                chapter,
                entry,
                bible,
                prior_summaries=prior_summaries,
                ledger=ledger,
            )
            written_words += len(text.split())
            if entry.get("scenes"):
                scene_memory.record_chapter(state, book, chapter, entry["scenes"])
            _report_quality(reporter, writer, config, book, chapter)
            reporter.add_words(
                len(text.split()), count_for_rate=not chapter_was_cached
            )

            reporter.set_step("summarize")
            writer.summarize_chapter(book, chapter)

            # Fold this chapter into the continuity ledger right away, so the
            # next chapter is planned and written from the latest facts. Each
            # fold is its own resumable sub-step (ledger_chNN.json); the last
            # chapter's fold also writes the book-level ledger.json.
            reporter.set_step("ledger")
            ledger = writer.update_ledger(
                book,
                chapter,
                ledger_before=final_ledger if chapter == 1 else None,
                final=(chapter == num_chapters),
            )
            threads.sync_from_ledger(ledger, book, chapter)
            threads.save()
            if chapter_done:
                _track(reporter, "progress_done", "write", book, chapter, len(text.split()))
            else:
                _track(reporter, "progress_end", "write", book, chapter, len(text.split()),
                       measured=not chapter_resumed)

        if config.trial_active:
            _release_model(llm)
            if config.trial_audio:
                try:
                    _audio_phase(
                        config, state, engine, reporter=reporter, run=run,
                        export=export, book=book, last_chapter=last_chapter,
                    )
                finally:
                    _release_model(engine)
            reporter.set_step("cover")
            _make_book_cover(config, state, planner, book, book_title)
            _write_book_report(config, state, book, last_chapter, book_title)
            reporter.finish()
            print(_trial_message(config, state, last_chapter, config.trial_audio))
            return

        if config.adaptive_planning:
            reporter.set_step("book_revision")
            reporter.set_detail("Reviewing the whole book")
            review_path = state.step_path("write", book, 0, "book_review")
            resumed = review_path.is_file()
            _track(reporter, "progress_begin", "book_review", book)
            writer.revise_book(
                book, outline, bible, ledger, threads_block=threads.summary_block()
            )
            _track(reporter, "progress_end", "book_review", book, measured=not resumed)

        reporter.set_step("book_summary")
        writer.book_summary(book, num_chapters)

        _release_model(llm)
        try:
            _audio_phase(
                config,
                state,
                engine,
                reporter=reporter,
                run=run,
                export=export,
                book=book,
            )
        finally:
            _release_model(engine)
        reporter.set_step("cover")
        reporter.set_detail("Making the cover")
        cover = _make_book_cover(config, state, planner, book, book_title)
        reporter.set_step("finalize")
        _write_book_report(config, state, book, num_chapters, book_title)
        finalize_book(
            state, book, book_title, final_root=final_root, num_chapters=num_chapters,
            meta=_book_meta(config, state, planner, book, book_title, outline, cover),
        )

    reporter.finish()


def _audio_phase(
    config: Config,
    state: RunState,
    engine: TtsEngine,
    reporter: Optional[ProgressReporter] = None,
    run=None,
    export: str = "m4b",
    book: Optional[int] = None,
    last_chapter: Optional[int] = None,
) -> None:
    """Audio phase: cast voices, synthesize, encode per-chapter MP3s.

    *last_chapter* stops after that chapter (trial runs voice only the
    chapters written so far). Books already finalized are skipped.

    Makes ZERO LLM calls — safe to run without the writing model loaded. With
    ``book`` given, only that book is processed; without it, every book
    is processed (legacy ``audio`` subcommand). ``export`` is a legacy
    argument kept for compatibility: it has no effect (the combined
    m4b/mp3 audiobook file was removed).
    """
    bible_path = state.step_path("plan", 0, 0, "bible")
    if not bible_path.is_file():
        raise RuntimeError("bible.json missing — run the writing phase first")
    bible = _read_json(bible_path)
    if reporter is not None:
        setter = getattr(engine, "set_progress_reporter", None)
        if callable(setter):
            setter(reporter)
        reporter.set_step("cast_voices")
        reporter.set_detail("Assigning character voices")
    voices = cast_voices(bible, state)

    books = [book] if book is not None else range(1, config.num_books + 1)
    for book in books:
        if state.is_done("audio", book, 0, "finalized"):
            continue
        if reporter is not None:
            reporter.set_book(book, config.num_books)

        title_path = state.step_path("plan", book, 0, "title")
        if not title_path.is_file():
            raise RuntimeError(
                f"missing book title {title_path} — "
                "run the writing phase first"
            )
        book_title = _read_json(title_path)["title"]

        num_chapters = _chapter_count(state, config, book)
        if last_chapter is not None:
            num_chapters = min(num_chapters, last_chapter)
        for chapter in range(1, num_chapters + 1):
            if reporter is not None:
                reporter.set_chapter(chapter, num_chapters)
            script_path = state.step_path("dialogue", book, chapter, "script")
            if not script_path.is_file():
                raise RuntimeError(
                    f"missing dialogue script {script_path} — "
                    "run the writing phase first"
                )
            script = _read_json(script_path)
            # Prepend the narrator announcement segments in memory only;
            # the saved chapter_NN.script.json on disk stays untouched.
            script["segments"] = (
                announcement_segments(book_title, book, chapter)
                + script["segments"]
            )
            raw_wav = state.step_path("audio", book, chapter, "synth")
            fingerprint = _chapter_fingerprint(type(engine).__name__, script, voices)
            chapter_words = sum(len(str(s.get("text", "")).split()) for s in script["segments"])
            audio_done = state.is_done("audio", book, chapter, "mp3") and state.is_done(
                "audio", book, chapter, "synth"
            ) and _cache_matches(raw_wav, fingerprint)
            if not audio_done:
                _track(reporter, "progress_begin", "audio", book, chapter)
            if reporter is not None:
                reporter.set_step("synthesize")
            if not (
                state.is_done("audio", book, chapter, "synth")
                and _cache_matches(raw_wav, fingerprint)
            ):
                if reporter is not None:
                    reporter.set_detail("Synthesizing chapter audio")
                try:
                    previous_raw = (raw_wav.stat().st_mtime_ns, raw_wav.stat().st_size)
                except FileNotFoundError:
                    previous_raw = None
                raw_wav = engine.synthesize_chapter(
                    script,
                    voices,
                    out_path=raw_wav,
                    book=book,
                    chapter=chapter,
                    state=state,
                )
                _write_cache_record(raw_wav, fingerprint)
                try:
                    current_raw = (raw_wav.stat().st_mtime_ns, raw_wav.stat().st_size)
                except FileNotFoundError:
                    current_raw = None
                if current_raw != previous_raw:
                    # The source audio changed, so a previously encoded MP3
                    # no longer represents this script/voice assignment.
                    state.step_path("audio", book, chapter, "mp3").unlink(missing_ok=True)
            elif reporter is not None:
                reporter.start_work(0, unit="chars")
                reporter.set_detail("Using cached chapter audio")

            mp3_path = state.step_path("audio", book, chapter, "mp3")
            if not state.is_done("audio", book, chapter, "mp3"):
                if reporter is not None:
                    reporter.set_step("encode_mp3")
                    reporter.set_detail("Encoding chapter MP3")
                assemble_chapter(raw_wav, mp3_path, run=run)
                state.mark_done("audio", book, chapter, "mp3")
            if audio_done:
                _track(reporter, "progress_done", "audio", book, chapter, chapter_words)
            else:
                _track(reporter, "progress_end", "audio", book, chapter, chapter_words)


def write_beats(
    config: Config,
    state: RunState,
    llm: LLMClient,
    beats_path: Path | str,
    book: int = 1,
    chapter: int = 1,
    reporter: Optional[ProgressReporter] = None,
) -> Path:
    """Write a single chapter from a hand-written beats file (tuning mode)."""
    beats = load_beats_yaml(beats_path)
    bible_path = state.step_path("plan", 0, 0, "bible")
    bible = _read_json(bible_path) if bible_path.is_file() else None
    writer = Writer(config, state, llm)
    if reporter is not None:
        reporter.set_book(book, config.num_books)
        reporter.set_chapter(chapter, config.chapters_per_book)
        reporter.set_step("write_scene")
    text = writer.write_chapter_from_beats(book, chapter, beats, bible)
    if reporter is not None:
        reporter.add_words(len(text.split()))
    path = state.step_path("write", book, chapter, "chapter")
    print(f"Wrote chapter {book:02d}.{chapter:02d} from {beats_path}: {path}")
    return path


def preview_voices(config: Config, state: RunState, engine: Optional[TtsEngine] = None, run=None) -> List[Path]:
    """Render every character's emotion clips into one MP3 per character."""
    bible_path = state.step_path("plan", 0, 0, "bible")
    if not bible_path.is_file():
        raise RuntimeError("bible.json missing — run the writing phase first")
    voices = cast_voices(_read_json(bible_path), state)
    engine = engine or create_engine(config)
    out_dir = state.root / "series" / "voices" / "preview"
    mp3s: List[Path] = []
    try:
        for wav in engine.preview_voices(voices, out_dir, state.root / "series"):
            mp3 = wav.with_suffix(".mp3")
            assemble_chapter(wav, mp3, run=run)
            mp3s.append(mp3)
            print(f"Voice preview: {mp3}")
    finally:
        _release_model(engine)
    return mp3s


def show_status(state: RunState) -> None:
    """Print one line per pipeline step (done/pending) plus a count line."""
    counts = {
        book: state.book_chapter_count(book) or state.chapters_per_book
        for book in range(1, (state.num_books or 0) + 1)
    }
    steps = state.all_steps(counts)
    done_count = 0
    for phase, book, chapter, step in steps:
        done = state.is_done(phase, book, chapter, step)
        done_count += 1 if done else 0
        label = f"{phase}:{book}:{chapter}:{step}"
        print(f"[{'x' if done else ' '}] {label} ({'done' if done else 'pending'})")
    print(f"{done_count} of {len(steps)} done")


def make_models(config: Config) -> tuple:
    """``(writer, reviewer)`` clients for a run.

    Without ``review_model_path`` the reviewer is ``None`` and one
    :class:`LLMClient` does everything. With it, both roles share a
    :class:`ModelPool`, so only one model is on the GPU at a time.
    """
    writer = LLMClient(
        config.llm_model_path,
        context_size=config.llm_context_size,
        gpu_layers=config.llm_gpu_layers,
    )
    if not config.has_reviewer:
        return writer, None
    reviewer = LLMClient(
        config.review_model_path,
        context_size=config.reviewer_context_size,
        gpu_layers=config.reviewer_gpu_layers,
    )
    pool = ModelPool({"writer": writer, "reviewer": reviewer})
    return RoleLLM(pool, "writer"), RoleLLM(pool, "reviewer")


def ping(config: Config) -> str:
    """Send a trivial prompt to the LLM and print the reply."""
    llm = LLMClient(
        config.llm_model_path,
        context_size=config.llm_context_size,
        gpu_layers=config.llm_gpu_layers,
    )
    try:
        reply = llm.complete("Say hello")
        print(reply)
    finally:
        _release_model(llm)
    if config.has_reviewer:
        reviewer = LLMClient(
            config.review_model_path,
            context_size=config.reviewer_context_size,
            gpu_layers=config.reviewer_gpu_layers,
        )
        try:
            print(f"Reviewer: {reviewer.complete('Say hello')}")
        finally:
            _release_model(reviewer)
    return reply


def _apply_run_options(config: Config, args: argparse.Namespace) -> Config:
    """Fold the ``run`` / ``audio`` trial flags into the config."""
    if getattr(args, "full", False):
        return dataclasses.replace(config, trial_chapters=0)
    chapters = getattr(args, "chapters", None)
    if chapters is not None:
        if chapters < 1:
            raise ValueError("--chapters must be 1 or more")
        config = dataclasses.replace(config, trial_chapters=chapters)
    if getattr(args, "no_audio", False):
        if not config.trial_active:
            raise ValueError(
                "--no-audio is for trial runs: add --chapters N or a trial section"
            )
        config = dataclasses.replace(config, trial_audio=False)
    return config


def _progress_totals(config: Config) -> tuple[int, int, int]:
    """(books, chapters, words) the progress display should expect."""
    if config.trial_active:
        return 1, config.trial_chapters, config.trial_chapters * config.words_per_chapter
    return config.num_books, config.total_chapters, config.total_words


def run_preflight(config: Config, state: RunState, *, writing: bool, audio: bool) -> None:
    """Check the machine before a long run (see :mod:`storyai.preflight`).

    Warnings are printed and logged; problems that would stop the run later
    stop it now, before anything is written.
    """
    result = preflight(config, state.root, writing=writing, audio=audio)
    for warning in result.warnings:
        print(f"warning: {warning}")
        log_event(state.root, "preflight", f"warning: {warning}")
    if not result.ok:
        for error in result.errors:
            log_event(state.root, "preflight", f"error: {error}")
        raise RuntimeError(
            "the run cannot start:\n  - " + "\n  - ".join(result.errors)
        )


def _open_dashboard(url: str) -> None:
    """Open the progress dashboard in the default browser when available."""
    try:
        if not webbrowser.open(url, new=2):
            print("Could not open a browser automatically; use the URL above.")
    except webbrowser.Error as exc:
        print(f"Could not open a browser automatically: {exc}")


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="storyai", description="Two-phase book + audiobook pipeline."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"config YAML path (default: {DEFAULT_CONFIG})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("."),
        metavar="DIR",
        help="folder that holds output/ (work in progress) and final/ (finished "
        "books); default: the current folder. Use one per model for a bake-off.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run", help="run the full pipeline (writing + audio)")
    run_cmd.add_argument(
        "--export",
        choices=("m4b", "mp3"),
        default="m4b",
        help="legacy: no effect (combined file removed)",
    )
    run_cmd.add_argument(
        "--chapters", type=int, metavar="N",
        help="trial run: plan book 1, then write (and voice) only its first N "
        "chapters; overrides trial.chapters in the config",
    )
    run_cmd.add_argument(
        "--no-audio", action="store_true",
        help="trial run: stop after writing, without voicing the chapters",
    )
    run_cmd.add_argument(
        "--full", action="store_true",
        help="ignore the config's trial section and run the whole series",
    )
    write = sub.add_parser("write", help="write one chapter from a beats file")
    write.add_argument("--beats", type=Path, required=True, help="beats YAML file")
    write.add_argument("--book", type=int, default=1)
    write.add_argument("--chapter", type=int, default=1)
    sub.add_parser("status", help="show step status")
    audio = sub.add_parser(
        "audio",
        help="run only the audio phase (with a trial section: the trial chapters)",
    )
    audio.add_argument(
        "--chapters", type=int, metavar="N",
        help="voice only the first N chapters of book 1 (trial chapters)",
    )
    audio.add_argument(
        "--export",
        choices=("m4b", "mp3"),
        default="m4b",
        help="legacy: no effect (combined file removed)",
    )
    sub.add_parser("ping", help="ping the LLM")
    sub.add_parser(
        "voices",
        help="render each character's voice in every emotion to "
        "output/series/voices/preview/ (optional listening check)",
    )
    args = parser.parse_args(argv)

    try:
        config = Config.load(args.config)
        base = Path(args.output)
        state = RunState(root=base / "output", config=config)

        if args.command == "status":
            show_status(state)
            return 0

        if args.command == "ping":
            ping(config)
            return 0

        if args.command == "write":
            llm = LLMClient(
                config.llm_model_path,
                context_size=config.llm_context_size,
                gpu_layers=config.llm_gpu_layers,
            )
            try:
                write_beats(config, state, llm, args.beats, args.book, args.chapter)
            finally:
                _release_model(llm)
            return 0

        if args.command == "voices":
            preview_voices(config, state)
            return 0

        config = _apply_run_options(config, args)
        run_preflight(
            config, state,
            writing=(args.command == "run"),
            audio=(args.command == "audio" or not config.trial_active or config.trial_audio),
        )
        total_books, total_chapters, total_words = _progress_totals(config)
        engine = create_engine(config)
        if args.command == "audio":
            dashboard = ProgressDashboard()
            dashboard_url = dashboard.start()
            reporter = ProgressReporter(
                root=state.root,
                total_words=total_words,
                on_update=dashboard.update,
            )
            dashboard.set_provider(reporter.snapshot)
            dashboard.set_health_provider(lambda: run_health(state.root))
            print(f"Progress dashboard: {dashboard_url}")
            _open_dashboard(dashboard_url)
            reporter.start(total_books, total_chapters)
            _setup_progress(reporter, config, state)
            try:
                if config.trial_active:
                    _audio_phase(
                        config, state, engine, reporter=reporter,
                        export=args.export, book=1, last_chapter=config.trial_chapters,
                    )
                else:
                    _audio_phase(
                        config, state, engine, reporter=reporter, export=args.export
                    )
                reporter.finish()
            except Exception:
                reporter.close()
                raise
            finally:
                _release_model(engine)
                dashboard.stop()
            return 0

        # run
        llm, review_llm = make_models(config)
        if review_llm is not None:
            print(
                f"Writer model:   {config.llm_model_path}\n"
                f"Reviewer model: {config.review_model_path} "
                "(the two take turns on the GPU)"
            )
        dashboard = ProgressDashboard()
        dashboard_url = dashboard.start()
        reporter = ProgressReporter(
            root=state.root,
            total_words=total_words,
            on_update=dashboard.update,
        )
        dashboard.set_provider(reporter.snapshot)
        dashboard.set_health_provider(lambda: run_health(state.root))
        print(f"Progress dashboard: {dashboard_url}")
        _open_dashboard(dashboard_url)
        reporter.start(total_books, total_chapters)
        try:
            extra = {"review_llm": review_llm} if review_llm is not None else {}
            if base != Path("."):
                extra["final_root"] = base / "final"
            run_pipeline(
                config, state, llm, engine, reporter=reporter, export=args.export, **extra
            )
        except Exception:
            if reporter is not None:
                reporter.close()
            raise
        finally:
            _release_model(llm)
            _release_model(engine)
            dashboard.stop()
        return 0
    except Exception as exc:  # noqa: BLE001 — CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
