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
"""

from __future__ import annotations

import argparse
import json
import sys
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

from .assemble import assemble_chapter
from .announce import announcement_segments
from .config import Config
from .dashboard import ProgressDashboard
from .finalize import finalize_book
from .llm import LLMClient
from .planner import Planner, rebalance_targets
from .progress import ProgressReporter
from .state import RunState
from .tts import (
    TtsEngine,
    _cache_matches,
    _chapter_fingerprint,
    _write_cache_record,
)
from .voices import cast_voices, create_engine
from .writer import Writer, load_beats_yaml

DEFAULT_CONFIG = Path(__file__).parent / "config.yaml"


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
) -> None:
    """Run the full pipeline (write, audio, finalize) for the series.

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

    planner = Planner(config, state, llm)
    writer = Writer(config, state, llm)

    reporter.set_step("plan")
    reporter.set_detail("Building series bible")
    bible = planner.series_bible()
    reporter.set_detail("Planning the book arc")
    arc = planner.series_arc(bible)

    for book in range(1, config.num_books + 1):
        reporter.set_book(book, config.num_books)
        arc_entry = arc[book - 1]
        if book > 1:
            prior_summary_path = state.step_path("write", book - 1, 0, "book_summary")
            final_ledger_path = state.step_path("write", book - 1, 0, "ledger")
            prior_book_summary = _read_text_if_exists(prior_summary_path)
            if final_ledger_path.is_file():
                try:
                    final_ledger = _read_json(final_ledger_path)
                except json.JSONDecodeError as exc:
                    raise RuntimeError(
                        f"prior book ledger is corrupt: {final_ledger_path} — "
                        "inspect or delete it and re-run"
                    ) from exc
            else:
                final_ledger = None
        else:
            prior_book_summary = None
            final_ledger = None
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
        num_chapters = len(outline["chapters"])
        ledger = final_ledger
        written_words = 0  # words in this book's chapters so far
        for chapter in range(1, num_chapters + 1):
            reporter.set_chapter(chapter, num_chapters)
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
                chapter_plan = writer.plan_chapter(
                    book, chapter, outline, bible, ledger=ledger,
                    prior_summaries=prior_summaries,
                )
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
        reporter.set_step("finalize")
        finalize_book(
            state, book, book_title, final_root=Path("final"), num_chapters=num_chapters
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
) -> None:
    """Audio phase: cast voices, synthesize, encode per-chapter MP3s.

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
        return reply
    finally:
        _release_model(llm)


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
    sub = parser.add_subparsers(dest="command", required=True)
    run_cmd = sub.add_parser("run", help="run the full pipeline (writing + audio)")
    run_cmd.add_argument(
        "--export",
        choices=("m4b", "mp3"),
        default="m4b",
        help="legacy: no effect (combined file removed)",
    )
    write = sub.add_parser("write", help="write one chapter from a beats file")
    write.add_argument("--beats", type=Path, required=True, help="beats YAML file")
    write.add_argument("--book", type=int, default=1)
    write.add_argument("--chapter", type=int, default=1)
    sub.add_parser("status", help="show step status")
    audio = sub.add_parser("audio", help="run only the audio phase")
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
        state = RunState(root=Path("output"), config=config)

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

        engine = create_engine(config)
        if args.command == "audio":
            dashboard = ProgressDashboard()
            dashboard_url = dashboard.start()
            reporter = ProgressReporter(
                root=state.root,
                total_words=config.total_words,
                on_update=dashboard.update,
            )
            print(f"Progress dashboard: {dashboard_url}")
            _open_dashboard(dashboard_url)
            reporter.start(config.num_books, config.total_chapters)
            try:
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
        llm = LLMClient(
            config.llm_model_path,
            context_size=config.llm_context_size,
            gpu_layers=config.llm_gpu_layers,
        )
        dashboard = ProgressDashboard()
        dashboard_url = dashboard.start()
        reporter = ProgressReporter(
            root=state.root,
            total_words=config.total_words,
            on_update=dashboard.update,
        )
        print(f"Progress dashboard: {dashboard_url}")
        _open_dashboard(dashboard_url)
        reporter.start(config.num_books, config.total_chapters)
        try:
            run_pipeline(
                config, state, llm, engine, reporter=reporter, export=args.export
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
