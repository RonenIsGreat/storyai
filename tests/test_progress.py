"""Unit tests for storyai.progress (progress.log transitions, ETA math).

No real rich terminal is needed: the reporter accepts any duck-typed
console with ``.print`` (here a recording dummy).
"""

import re

import pytest

from storyai.progress import ProgressReporter, WORDS_PER_TOKEN


class DummyConsole:
    """Records every .print() call; mimics just enough of rich Console."""

    def __init__(self):
        self.prints = []

    def print(self, *args, **kwargs):
        self.prints.append(" ".join(str(a) for a in args))


def read_log(reporter):
    return reporter.log_path.read_text(encoding="utf-8").splitlines()


def test_step_transitions_write_one_line_each(tmp_path):
    console = DummyConsole()
    reporter = ProgressReporter(root=tmp_path, console=console, total_words=72000)
    reporter.start(total_books=3, total_chapters=24)

    reporter.set_book(2, 3)
    reporter.set_chapter(11, 24)
    reporter.set_step("write_scene")
    reporter.finish()

    lines = read_log(reporter)
    # Exactly one line per transition (start() does not log).
    assert len(lines) == 4

    book_line, chapter_line, step_line, finish_line = lines
    assert "book=2" in book_line and "chapter=--" in book_line
    assert "book=2" in chapter_line and "chapter=11" in chapter_line
    assert "step=write_scene" in step_line
    assert "step=done" in finish_line

    # Every line is timestamped and carries words/rate fields.
    stamp = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:[+-]\d{2}:\d{2})?"
    for line in lines:
        assert re.match(rf"^{stamp} ", line)
        assert "words=" in line and "rate=" in line


def test_log_is_appendable_across_reporters(tmp_path):
    first = ProgressReporter(root=tmp_path, console=DummyConsole())
    first.set_book(1, 3)
    first.set_chapter(1, 24)

    second = ProgressReporter(root=tmp_path, console=DummyConsole())
    second.set_book(1, 3)
    second.set_chapter(2, 24)

    lines = read_log(second)
    assert len(lines) == 4  # second instance continued the existing log
    assert "book=1" in lines[0] and "chapter=--" in lines[0]
    assert "chapter=2" in lines[3]


def test_add_words_accumulates_in_logged_lines(tmp_path):
    console = DummyConsole()
    reporter = ProgressReporter(root=tmp_path, console=console)
    reporter.set_book(1, 3)
    reporter.add_words(100)
    reporter.set_chapter(1, 24)
    reporter.add_words(50)
    reporter.set_step("write_scene")

    lines = read_log(reporter)
    assert "words=100" in lines[1]  # chapter line after first add_words
    assert "words=150" in lines[2]  # step line after second add_words
    assert reporter.words == 150


def test_rate_logged_and_eta_math(tmp_path):
    console = DummyConsole()
    reporter = ProgressReporter(
        root=tmp_path, console=console, total_words=1000
    )
    reporter.set_book(1, 3)
    reporter.set_rate(20.0)  # 20 tok/s -> 15 words/s at WORDS_PER_TOKEN

    # 1000 words at 15 words/s = 66.67s -> "1m 06s".
    assert reporter.eta_seconds() == 1000 / (20.0 * WORDS_PER_TOKEN)
    assert reporter.eta_text() == "1m 06s"

    # Rate appears in the log (set_rate itself logs nothing; the next
    # transition carries it).
    reporter.set_step("write_scene")
    lines = read_log(reporter)
    assert "rate=20.0tok/s" in lines[-1]

    # ETA decreases as words are written.
    eta_before = reporter.eta_seconds()
    reporter.add_words(500)
    eta_after = reporter.eta_seconds()
    assert eta_after is not None and eta_before is not None
    assert 0 < eta_after < eta_before
    assert reporter.eta_text() == "33s"

    # Unknown rate -> "--" ETA, computed without error.
    fresh = ProgressReporter(root=tmp_path, console=DummyConsole(), total_words=1000)
    assert fresh.eta_seconds() is None
    assert fresh.eta_text() == "--"
    fresh.set_rate(10.0)
    assert fresh.eta_seconds() > 0


def test_render_text_shows_all_levels(tmp_path):
    console = DummyConsole()
    reporter = ProgressReporter(root=tmp_path, console=console, total_words=72000)
    reporter.start(total_books=3, total_chapters=24)
    reporter.set_book(2, 3)
    reporter.set_chapter(11, 24)
    reporter.set_step("write_scene")
    reporter.set_detail("Designing reference voice for Mara")
    reporter.add_words(4521)
    reporter.set_rate(12.3)

    text = reporter.render_text()
    assert "Book 2 of 3" in text
    assert "Chapter 11 of 24" in text
    assert "Step: write_scene" in text
    assert "Activity: Designing reference voice for Mara" in text
    assert "Words: 4521 / 72000" in text
    assert "Rate: 12.3 tok/s" in text
    assert "ETA:" in text

    # The dummy console received plain-text prints (no rich required).
    assert any("Book 2 of 3" in p for p in console.prints)


# --- FE-T2 tests ---


def test_add_words_auto_derives_rate_from_wall_clock(tmp_path, monkeypatch):
    import storyai.progress as progress_mod

    # Monkeypatch time.monotonic so it reads 0.0 on the first add_words call
    # (which records the start) and 10.0 on the second (10 s later).
    times = iter([0.0, 10.0])
    monkeypatch.setattr(progress_mod.time, "monotonic", lambda: next(times))

    reporter = ProgressReporter(root=tmp_path, console=DummyConsole())
    reporter.add_words(100)  # records the monotonic start (0.0)
    reporter.add_words(50)   # 10 s later -> 150 words over 10 s

    # 150 words / 10 s = 15 words/s; converted to tokens/s via WORDS_PER_TOKEN
    # -> 15 / 0.75 = 20.0 tokens/s.
    expected = (150 / 10.0) / WORDS_PER_TOKEN
    assert reporter.rate == pytest.approx(expected)
    assert reporter.rate == pytest.approx(20.0)


def test_explicit_set_rate_overrides_auto_rate(tmp_path, monkeypatch):
    import storyai.progress as progress_mod

    # An explicit rate set first must permanently win: subsequent
    # add_words calls must NOT re-derive the rate from wall-clock time.
    times = iter([0.0, 100.0])
    monkeypatch.setattr(progress_mod.time, "monotonic", lambda: next(times))

    reporter = ProgressReporter(root=tmp_path, console=DummyConsole())
    reporter.set_rate(55.0)
    reporter.add_words(100)  # would auto-derive 100/100/0.75 if not suppressed
    reporter.add_words(100)

    assert reporter.rate == 55.0
    assert reporter._rate_explicit is True


def test_cached_words_do_not_inflate_generation_rate(tmp_path, monkeypatch):
    import storyai.progress as progress_mod

    times = iter([0.0, 10.0])
    monkeypatch.setattr(progress_mod.time, "monotonic", lambda: next(times))
    reporter = ProgressReporter(root=tmp_path, console=DummyConsole())

    reporter.add_words(1000, count_for_rate=False)
    reporter.add_words(200)
    reporter.add_words(100)

    assert reporter.words == 1300
    assert reporter.rate == pytest.approx((300 / 10.0) / WORDS_PER_TOKEN)


def test_auto_rate_appears_in_log_and_eta(tmp_path, monkeypatch):
    import storyai.progress as progress_mod

    times = iter([0.0, 10.0])
    monkeypatch.setattr(progress_mod.time, "monotonic", lambda: next(times))

    reporter = ProgressReporter(root=tmp_path, console=DummyConsole(), total_words=1000)
    reporter.set_book(1, 3)     # log line 1 (rate still unknown -> "--")
    reporter.add_words(100)     # records the monotonic start (0.0)
    reporter.add_words(50)      # 10 s later -> auto-derived rate
    reporter.set_step("write_scene")  # next transition carries the rate

    # The auto-derived rate shows up in the log line ...
    lines = read_log(reporter)
    expected_rate = f"{((150 / 10.0) / WORDS_PER_TOKEN):.1f}tok/s"  # 20.0tok/s
    assert expected_rate in lines[-1]

    # ... and in the ETA output (a positive, finite ETA computed from it).
    assert reporter.eta_seconds() is not None
    assert reporter.eta_seconds() > 0
    assert reporter.eta_text() != "--"


# --- T-VF-010 tests ---


def test_eta_seconds_zero_rate_returns_none(tmp_path):
    # rate=0.0 with a total word count set -> no ETA.
    reporter = ProgressReporter(
        root=tmp_path, console=DummyConsole(), total_words=100000
    )
    reporter.set_rate(0.0)
    assert reporter.eta_seconds() is None
    assert reporter.eta_text() == "--"

    # rate=None (never set) with a total word count set -> no ETA either.
    fresh = ProgressReporter(
        root=tmp_path, console=DummyConsole(), total_words=100000
    )
    assert fresh.eta_seconds() is None
    assert fresh.eta_text() == "--"


def test_eta_text_hours_format(tmp_path):
    # Choose rate/total so remaining/words_per_second >= 3600 -> hours branch.
    # total_words=100000, words=0, rate=1.0 tok/s -> 1.0*WORDS_PER_TOKEN words/s.
    reporter = ProgressReporter(
        root=tmp_path, console=DummyConsole(), total_words=100000
    )
    reporter.set_rate(1.0)

    seconds = 100000 / (1.0 * WORDS_PER_TOKEN)
    assert seconds >= 3600
    # Past 24 hours the ETA switches to days and hours.
    days, rem = divmod(int(seconds), 86400)
    hours, _rem = divmod(rem, 3600)
    expected = f"{days}d {hours:02d}h" if days else f"{hours}h {_rem // 60:02d}m"
    assert reporter.eta_text() == expected


def test_eta_is_not_zero_after_word_target_until_pipeline_finishes(tmp_path):
    reporter = ProgressReporter(root=tmp_path, console=DummyConsole(), total_words=100)
    reporter.rate = 10.0
    reporter.words = 100

    assert reporter.eta_text() == "--"

    reporter.finish()
    assert reporter.eta_text() == "0s"


def test_chapter_transitions_print_separator(tmp_path):
    console = DummyConsole()
    reporter = ProgressReporter(root=tmp_path, console=console)
    reporter.set_book(1, 2)
    reporter.set_chapter(1, 3)
    reporter.set_chapter(2, 3)

    assert any("-" * 36 in batch for batch in console.prints)


def test_fallback_progress_prints_activity_once_per_separated_batch(tmp_path):
    console = DummyConsole()
    reporter = ProgressReporter(root=tmp_path, console=console)
    reporter.set_step("synthesize")
    reporter.set_detail("Synthesizing segment 8/58 — narrator")

    activity_text = "Activity: Synthesizing segment 8/58 — narrator"
    assert sum(batch.count(activity_text) for batch in console.prints) == 1
    assert sum("-" * 36 in batch for batch in console.prints) == 2


def test_synthesis_eta_uses_chars_and_refines_after_a_segment(tmp_path, monkeypatch):
    import storyai.progress as progress_mod

    times = iter([0.0, 1.0, 3.0])
    monkeypatch.setattr(progress_mod.time, "monotonic", lambda: next(times))
    reporter = ProgressReporter(root=tmp_path, console=DummyConsole())
    reporter.set_step("synthesize")
    reporter.start_work(100, unit="chars", default_rate=5.0)

    assert reporter.eta_seconds() == pytest.approx(20.0)
    assert "Rate: 5.0 chars/s" in reporter.render_text()
    assert "TTS chars: 0 / 100 pending" in reporter.render_text()
    assert "Words:" not in reporter.render_text()

    reporter.begin_work_unit(20)
    reporter.finish_work_unit()

    assert reporter.eta_seconds() == pytest.approx(8.0)
    assert "TTS chars: 20 / 100 pending" in reporter.render_text()
