"""Whole-run progress: the ETA model, the reporter's overall view, the
dashboard's live snapshots and the pipeline's progress events."""

import json
import os
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from storyai import main
from storyai.dashboard import ProgressDashboard
from storyai.eta import DEFAULT_RATES, ProgressModel
from storyai.progress import ProgressReporter, format_duration
from storyai.writer import Writer
from tests.test_adaptive_pipeline import BIBLE, SCENE_PROSE, ScriptedLLM, make, scene_entry
from tests.test_trial import Engine, scripted_llm


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def model(tmp_path, clock, **flags):
    m = ProgressModel(tmp_path / "progress_stats.json", clock=clock)
    m.setup({1: [1000, 1000], 2: [1000]}, **flags)
    return m


class Quiet:
    def print(self, *args, **kwargs):
        pass


def test_series_plan_is_timed_and_learned(tmp_path):
    clock = Clock()
    m = model(tmp_path, clock)
    assert m.summary()["series"]["percent"] == 0.0
    m.begin("series_plan")
    clock.now += 300
    assert m.summary()["item"]["percent"] == 50.0  # 300 of the default 600 s
    m.end("series_plan")
    assert m.rates["series_plan_s"] == 300  # the first sample replaces the default
    saved = json.loads((tmp_path / "progress_stats.json").read_text())
    assert saved["rates"]["series_plan_s"] == 300 and saved["samples"]["series_plan_s"] == 1


def test_chapter_speed_is_learned_per_target_word_with_a_moving_average(tmp_path):
    clock = Clock()
    m = model(tmp_path, clock)
    m.begin("write", 1, 1)
    clock.now += 500
    m.end("write", 1, 1, words=900)
    assert m.rates["write_s_per_word"] == 0.5 and m.rates["words_ratio"] == 0.9
    m.begin("write", 1, 2)
    clock.now += 1000
    m.end("write", 1, 2, words=1000)
    assert abs(m.rates["write_s_per_word"] - (0.6 * 0.5 + 0.4 * 1.0)) < 1e-9
    # The next run starts from what this one learned.
    again = ProgressModel(tmp_path / "progress_stats.json")
    assert abs(again.rates["write_s_per_word"] - 0.7) < 1e-9 and again.samples["write_s_per_word"] == 2


def test_book_and_series_percentages_and_etas(tmp_path):
    clock = Clock()
    m = model(tmp_path, clock, audio=True, review=True)
    m.mark_done("series_plan")
    m.mark_done("book_plan", 1)
    m.mark_done("write", 1, 1, words=1000)
    rates = DEFAULT_RATES
    write = 1000 * rates["write_s_per_word"]
    audio = 1000 * rates["audio_s_per_word"]
    book1 = rates["book_plan_s"] + 2 * write + rates["book_review_s"] + 2 * audio
    done1 = rates["book_plan_s"] + write
    summary = m.summary()
    assert summary["book"]["label"] == "Book 1"
    assert summary["book"]["percent"] == round(100 * done1 / book1, 1)
    assert summary["book"]["eta_seconds"] == round(book1 - done1)
    book2 = rates["book_plan_s"] + write + rates["book_review_s"] + audio
    series = rates["series_plan_s"] + book1 + book2
    assert summary["series"]["eta_seconds"] == round(series - rates["series_plan_s"] - done1)
    assert [(p["name"], p["state"], p["detail"]) for p in summary["phases"]] == [
        ("Plan", "done", ""), ("Write", "todo", "1/2 chapters"),
        ("Book review", "todo", ""), ("Audio", "todo", "0/2 chapters"),
    ]


def test_current_item_counts_partly_and_never_shows_finished(tmp_path):
    clock = Clock()
    m = model(tmp_path, clock)
    m.begin("write", 1, 1)
    expected = 1000 * DEFAULT_RATES["write_s_per_word"]
    clock.now += expected * 10  # far over its expected time
    item = m.summary()["item"]
    assert item["label"] == "Writing chapter 1" and item["percent"] == 95.0
    assert item["eta_seconds"] == round(expected * 0.05)
    assert m.summary()["phases"][1]["state"] == "active"


def test_audio_progress_uses_the_work_fraction(tmp_path):
    clock = Clock()
    m = model(tmp_path, clock)
    m.mark_done("write", 1, 1, words=800)
    m.begin("audio", 1, 1)
    item = m.summary(work_fraction=0.25)["item"]
    expected = 800 * DEFAULT_RATES["audio_s_per_word"]
    assert item["percent"] == 25.0 and item["eta_seconds"] == round(expected * 0.75)


def test_resumed_work_is_done_but_not_timed(tmp_path):
    clock = Clock()
    m = model(tmp_path, clock)
    m.begin("write", 1, 1)
    clock.now += 50
    m.end("write", 1, 1, words=1000, measured=False)
    m.mark_done("write", 1, 2)
    assert m.samples["write_s_per_word"] == 0
    assert m.summary()["phases"][1]["detail"] == "2/2 chapters"


def test_planned_targets_replace_the_estimate_and_keep_progress(tmp_path):
    clock = Clock()
    m = model(tmp_path, clock)
    m.mark_done("write", 1, 1, words=1000)
    assert m.summary()["book"]["estimated"] is True
    m.plan_book(1, [2000, 3000, 1500])
    summary = m.summary()
    assert summary["book"]["estimated"] is False
    assert summary["phases"][1]["detail"] == "1/3 chapters"


def test_trial_scope_has_no_book_review_and_says_trial(tmp_path):
    clock = Clock()
    m = ProgressModel(clock=clock)
    m.setup({1: [1000, 1000]}, audio=False, review=True, trial=True)
    summary = m.summary()
    assert summary["series"]["label"] == "Trial" and summary["book"]["label"] == "Book 1 (trial)"
    assert [p["name"] for p in summary["phases"]] == ["Plan", "Write"]
    assert summary["speeds"]["audio_minutes_per_chapter"] is None


def test_finished_scope_keeps_showing_the_last_book(tmp_path):
    clock = Clock()
    m = ProgressModel(clock=clock)
    m.setup({1: [1000]}, audio=False, review=False)
    for kind, chapter in (("series_plan", None), ("book_plan", None), ("write", 1)):
        m.mark_done(kind, 1 if kind != "series_plan" else None, chapter)
    summary = m.summary()
    assert summary["book"]["percent"] == 100.0 and summary["series"]["percent"] == 100.0


# ---------------------------------------------------------------------------
# Reporter and dashboard
# ---------------------------------------------------------------------------


def test_format_duration_switches_to_days():
    assert format_duration(12) == "12s"
    assert format_duration(125) == "2m 05s"
    assert format_duration(3 * 3600 + 7 * 60) == "3h 07m"
    assert format_duration(2 * 86400 + 5 * 3600) == "2d 05h"


def test_reporter_overall_has_etas_finish_times_and_console_lines(tmp_path):
    reporter = ProgressReporter(root=tmp_path, console=Quiet())
    reporter.progress_setup({1: [1000]}, audio=False, review=False)
    reporter.progress_begin("write", 1, 1)
    overall = reporter.snapshot()["overall"]
    assert overall["series"]["eta"] and "finish_at" in overall["series"]
    assert overall["item"]["label"] == "Writing chapter 1"
    text = reporter.render_text()
    assert "Book 1:" in text and "Series:" in text
    reporter.finish()
    done = reporter.snapshot()["overall"]
    assert done["series"]["percent"] == 100.0 and done["series"]["eta"] == "done"


def test_dashboard_serves_fresh_snapshots_from_the_provider():
    dashboard = ProgressDashboard(port=0)
    calls = []

    def provider():
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("read during an update")
        return {"step_label": f"call {len(calls)}"}

    dashboard.update({"step_label": "pushed"})
    dashboard.set_provider(provider)
    url = dashboard.start()
    try:
        def fetch(path):
            with urllib.request.urlopen(url + path, timeout=5) as response:
                return response.read().decode("utf-8")

        assert json.loads(fetch("api/progress"))["step_label"] == "call 1"
        assert json.loads(fetch("api/progress"))["step_label"] == "pushed"  # provider failed
        assert json.loads(fetch("api/progress"))["step_label"] == "call 3"
        page = fetch("")
        assert 'id="overallCard"' in page and 'id="phases"' in page
    finally:
        dashboard.stop()


def test_writer_reports_what_it_is_doing(tmp_path):
    llm = ScriptedLLM(complete=[("Write this scene:", SCENE_PROSE)])
    config, state = make(tmp_path, llm)
    writer = Writer(config, state, llm)
    said = []
    writer.report = said.append
    writer.write_chapter(1, 1, scene_entry(), BIBLE)
    assert "Drafting scene 1 of 2" in said and "Drafting scene 2 of 2" in said


# ---------------------------------------------------------------------------
# Pipeline wiring
# ---------------------------------------------------------------------------


def test_pipeline_drives_the_progress_model_and_resume_counts_finished_work(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "assemble_chapter", lambda raw, mp3, run=None: Path(mp3).write_bytes(b"MP3"))
    old = os.getcwd()
    os.chdir(tmp_path)
    try:
        llm = scripted_llm()
        config, state = make(tmp_path, llm, trial={"chapters": 2})
        reporter = ProgressReporter(root=state.root, console=Quiet())
        main.run_pipeline(config, state, llm, engine=Engine(), reporter=reporter)
    finally:
        os.chdir(old)
    overall = reporter.snapshot()["overall"]
    assert overall["series"]["label"] == "Trial" and overall["series"]["percent"] == 100.0
    assert [(p["name"], p["state"], p["detail"]) for p in overall["phases"]] == [
        ("Plan", "done", ""), ("Write", "done", "2/2 chapters"), ("Audio", "done", "2/2 chapters"),
    ]
    # A new run sees everything on disk as done before doing anything.
    fresh = ProgressReporter(root=state.root, console=Quiet())
    main._setup_progress(fresh, config, state)
    assert fresh.snapshot()["overall"]["series"]["percent"] == 100.0
    # A full run counts the trial's chapters as done and the rest as to do.
    full, _ = make(tmp_path, llm)
    whole = ProgressReporter(root=state.root, console=Quiet())
    main._setup_progress(whole, full, state)
    book = whole.snapshot()["overall"]["book"]
    assert book["label"] == "Book 1" and 0 < book["percent"] < 100
    assert whole.snapshot()["overall"]["phases"][1]["detail"] == "2/3 chapters"



def test_dashboard_unknown_path_is_404_and_busy_port_is_avoided():
    first = ProgressDashboard(port=0)
    url = first.start()
    second = ProgressDashboard(port=first.port)  # already taken
    try:
        other = second.start()
        assert other != url and second.port != first.port
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(url + "secret.txt", timeout=5)
        assert error.value.code == 404
    finally:
        second.stop()
        first.stop()


def test_dashboard_stop_is_safe_twice_and_before_start():
    dashboard = ProgressDashboard(port=0)
    dashboard.stop()  # never started
    dashboard.start()
    dashboard.stop()
    dashboard.stop()
