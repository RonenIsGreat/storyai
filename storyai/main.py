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

The audio phase needs no LLM at all (it runs with KoboldCpp closed):
voice casting is deterministic and synthesis is pure TTS.

TTS engines are imported lazily inside ``create_engine`` — never at
module level — so this CLI works without ``kokoro``/``openai`` installed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import webbrowser
from pathlib import Path
from typing import Any, Dict, List, Optional

from .assemble import assemble_chapter
from .announce import announcement_segments
from .config import Config
from .dashboard import ProgressDashboard
from .dialogue import tag_speakers
from .finalize import finalize_book
from .llm import LLMClient
from .planner import Planner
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

    Each book is written, then voiced (per-chapter synthesis + MP3
    encode), then finalized (chapter MP3s moved to ``final/<slug>/``).
    ``export`` is a legacy argument kept for compatibility: it has no
    effect (the combined m4b/mp3 audiobook file was removed).
    """
    if engine is None:
        engine = create_engine(config)
    if reporter is None:
        reporter = ProgressReporter(
            root=state.root,
            total_words=config.total_chapters * config.words_per_chapter,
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
        bible_characters = bible.get("characters", [])
        first_person_voice = _first_person_protagonist(config, bible)

        for chapter in range(1, config.chapters_per_book + 1):
            reporter.set_chapter(chapter, config.chapters_per_book)
            prior_summaries: Dict[int, str] = {}
            for prev in range(1, chapter):
                text = _read_text_if_exists(
                    state.step_path("write", book, prev, "summary")
                )
                if text is not None:
                    prior_summaries[prev] = text

            reporter.set_step("write_scene")
            chapter_was_cached = state.is_done("write", book, chapter, "chapter")
            text = writer.write_chapter(
                book,
                chapter,
                outline["chapters"][chapter - 1],
                bible,
                prior_summaries=prior_summaries,
            )
            reporter.add_words(
                len(text.split()), count_for_rate=not chapter_was_cached
            )

            reporter.set_step("summarize")
            writer.summarize_chapter(book, chapter)

            reporter.set_step("tag_dialogue")
            tag_speakers(
                text,
                bible_characters,
                llm,
                book,
                chapter,
                state,
                first_person_protagonist=first_person_voice,
            )

        reporter.set_step("book_summary")
        writer.book_summary(book)

        # Ledger fold: one update_ledger call per chapter. Each call folds
        # the chapter into its own ledger_chNN.json sub-step (is_done
        # guarded), chaining from the previous chapter's ledger_ch; a
        # crash mid-fold resumes at the first unfolded chapter with no LLM
        # calls for the chapters already folded. The last chapter's fold
        # (final=True) writes the book-level ledger.json and marks the
        # book-level ledger step done.
        for chapter in range(1, config.chapters_per_book + 1):
            writer.update_ledger(
                book, chapter, final=(chapter == config.chapters_per_book)
            )

        _audio_phase(
            config,
            state,
            engine,
            reporter=reporter,
            run=run,
            export=export,
            book=book,
        )
        reporter.set_step("finalize")
        finalize_book(state, book, book_title, final_root=Path("final"))

    reporter.finish()


def _first_person_protagonist(config: Config, bible: Dict[str, Any]) -> Optional[str]:
    """Return the protagonist name when narration is configured in first person."""
    if not re.search(r"\bfirst[ -]person\b", config.pov, flags=re.IGNORECASE):
        return None
    for character in bible.get("characters", []):
        if not isinstance(character, dict):
            continue
        name = character.get("name")
        role = character.get("role", "")
        if (
            isinstance(name, str)
            and name.strip()
            and isinstance(role, str)
            and "protagonist" in role.casefold()
        ):
            return name
    return None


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

    Makes ZERO LLM calls — safe to run with KoboldCpp closed. With
    ``book`` given, only that book is processed; without it, every book
    is processed (legacy ``audio`` subcommand). ``export`` is a legacy
    argument kept for compatibility: it has no effect (the combined
    m4b/mp3 audiobook file was removed).
    """
    bible_path = state.step_path("plan", 0, 0, "bible")
    if not bible_path.is_file():
        raise RuntimeError("bible.json missing — run the writing phase first")
    bible = _read_json(bible_path)
    first_person_voice = _first_person_protagonist(config, bible)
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

        for chapter in range(1, config.chapters_per_book + 1):
            if reporter is not None:
                reporter.set_chapter(chapter, config.chapters_per_book)
            script_path = state.step_path("dialogue", book, chapter, "script")
            if not script_path.is_file():
                raise RuntimeError(
                    f"missing dialogue script {script_path} — "
                    "run the writing phase first"
                )
            script = _read_json(script_path)
            if first_person_voice:
                # First-person narration and internal thoughts are the
                # protagonist speaking in their own voice. Keep announcements
                # on the dedicated narrator voice by adding them afterward.
                script = dict(script)
                script["segments"] = [
                    {
                        **segment,
                        "speaker": first_person_voice,
                    }
                    if segment.get("speaker") == "narrator"
                    else segment
                    for segment in script["segments"]
                ]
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


def show_status(state: RunState) -> None:
    """Print one line per pipeline step (done/pending) plus a count line."""
    steps = state.all_steps()
    done_count = 0
    for phase, book, chapter, step in steps:
        done = state.is_done(phase, book, chapter, step)
        done_count += 1 if done else 0
        label = f"{phase}:{book}:{chapter}:{step}"
        print(f"[{'x' if done else ' '}] {label} ({'done' if done else 'pending'})")
    print(f"{done_count} of {len(steps)} done")


def ping(config: Config) -> str:
    """Send a trivial prompt to the LLM and print the reply."""
    llm = LLMClient(config.llm_url)
    reply = llm.complete("Say hello")
    print(reply)
    return reply


def _open_dashboard(url: str) -> None:
    """Open the opt-in dashboard in the default browser when available."""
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
    run_cmd.add_argument(
        "--dashboard",
        action="store_true",
        help="serve a live progress dashboard on localhost",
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
    audio.add_argument(
        "--dashboard",
        action="store_true",
        help="serve a live progress dashboard on localhost",
    )
    sub.add_parser("ping", help="ping the LLM")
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
            llm = LLMClient(config.llm_url)
            write_beats(config, state, llm, args.beats, args.book, args.chapter)
            return 0

        engine = create_engine(config)
        if args.command == "audio":
            dashboard = ProgressDashboard() if args.dashboard else None
            dashboard_url = dashboard.start() if dashboard else None
            reporter = ProgressReporter(
                root=state.root,
                total_words=config.total_chapters * config.words_per_chapter,
                on_update=dashboard.update if dashboard else None,
            )
            if dashboard_url:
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
                if dashboard:
                    dashboard.stop()
            return 0

        # run
        llm = LLMClient(config.llm_url)
        dashboard = ProgressDashboard() if args.dashboard else None
        dashboard_url = dashboard.start() if dashboard else None
        reporter = None
        if dashboard:
            reporter = ProgressReporter(
                root=state.root,
                total_words=config.total_chapters * config.words_per_chapter,
                on_update=dashboard.update,
            )
            reporter.start(config.num_books, config.total_chapters)
            print(f"Progress dashboard: {dashboard_url}")
            _open_dashboard(dashboard_url)
        try:
            run_pipeline(
                config, state, llm, engine, reporter=reporter, export=args.export
            )
        except Exception:
            if reporter is not None:
                reporter.close()
            raise
        finally:
            if dashboard:
                dashboard.stop()
        return 0
    except Exception as exc:  # noqa: BLE001 — CLI boundary
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
