"""Unattended-run safeguards: context budget, JSON grammar, fallbacks,
start-of-run checks, manuscript export, work-tree archive and run report."""

from __future__ import annotations

import json
import urllib.request
import zipfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from storyai import budget
from storyai.dashboard import ProgressDashboard
from storyai.finalize import BookMeta, archive_path, archive_work_tree
from storyai.llm import LLMClient, LLMError, _cut_to_last_sentence
from storyai.manuscript import book_scenes, markdown_document, write_epub
from storyai.preflight import preflight
from storyai.progress import log_event
from storyai.report import book_report, parse_log, report_markdown, run_health
from storyai.state import RunState, write_json
from storyai.ledger import _apply_ledger_delta

from tests.test_writer import make_config, make_writer


# ---------------------------------------------------------------- budget


def _big_ledger(n: int = 400) -> dict:
    return {
        "locations": [f"place {i} with a fairly long description of where it is" for i in range(n)],
        "knowledge": [f"fact number {i} that somebody learned" for i in range(n)],
        "injuries": [], "items": [f"item {i}" for i in range(n)], "relationships": [],
        "open_threads": [f"thread {i}" for i in range(30)],
        "used_bits": [f"joke {i}" for i in range(40)],
        "characters": [{"name": "Daniel", "where": f"room {i}", "knows": [str(k) for k in range(20)]}
                       for i in range(10)],
    }


def test_ledger_view_fits_budget_and_keeps_newest_entries():
    ledger = _big_ledger()
    text = budget.ledger_text(ledger, 6000)
    assert len(text) <= 6000
    view = json.loads(text)
    assert view["locations"][-1] == ledger["locations"][-1]  # newest kept
    assert "_not_shown" in view
    # Threads are trimmed last: all 30 survive a budget that cut the facts.
    assert len(view["open_threads"]) == 30
    # One state per character, newest wins, knows shortened.
    assert view["characters"] == [{"name": "Daniel", "where": "room 9", "knows": [str(k) for k in range(12, 20)]}]
    # The stored ledger is untouched.
    assert len(ledger["locations"]) == 400


def test_ledger_view_small_ledger_is_unchanged():
    ledger = {"locations": ["a"], "items": [], "open_threads": ["t"]}
    assert budget.ledger_view(ledger, 5000) == {"locations": ["a"], "open_threads": ["t"]}


def test_apply_ledger_delta_keeps_one_state_per_character():
    previous = {"locations": [], "knowledge": [], "injuries": [], "items": [],
                "relationships": [], "open_threads": [], "used_bits": [],
                "characters": [{"name": "Rex", "where": "arena"}]}
    delta = {"add": {"characters": [{"name": "rex", "where": "hub"}]}, "remove": {}}
    ledger = _apply_ledger_delta(previous, delta)
    assert ledger["characters"] == [{"name": "rex", "where": "hub"}]


def test_fit_prompt_picks_the_largest_budget_that_fits():
    class Fake:
        def available_output_tokens(self, prompt, system=None):
            return 10000 - len(prompt)

    prompt = budget.fit_prompt(Fake(), lambda b: "x" * b, 4000, budgets=(9000, 7000, 5000, 3000))
    assert len(prompt) == 5000
    # A client that cannot measure is assumed to fit.
    assert budget.fit_prompt(Mock(), lambda b: str(b), 1, budgets=(10, 5)) == "10"


def test_scene_prompt_is_trimmed_when_it_would_not_fit(tmp_path):
    writer, state = make_writer(tmp_path, Mock())
    summaries = {n: f"summary of chapter {n} " + "word " * 120 for n in range(1, 20)}

    def build(llm_room):
        writer.llm = SimpleNamespace(available_output_tokens=lambda p, s=None: llm_room - len(p) // 3)
        return writer._scene_prompt(
            "Daniel fights the rat king", None, summaries, 20, "", 600,
        )

    full = build(10 ** 6)
    trimmed = build(4500)
    assert "Chapter 1: summary of chapter 1" in full  # older ones shortened...
    assert "Chapter 19: " + summaries[19] in full     # ...newest in full
    assert len(trimmed) < len(full)
    assert "earlier chapters not shown" in trimmed
    assert "event=context" in (state.root / "progress.log").read_text(encoding="utf-8")


# ---------------------------------------------------------------- llm


def _native(*responses):
    model = Mock()
    model.create_chat_completion.side_effect = list(responses)
    model.tokenize.side_effect = lambda data, add_bos=False, special=True: list(range(len(data) // 4))
    client = LLMClient("model.gguf", context_size=4096)
    client._model = model
    return client, model


def _reply(text, finish="stop"):
    return {"choices": [{"message": {"content": text}, "finish_reason": finish}]}


def test_complete_json_uses_json_grammar_and_warms_up_retries():
    client, model = _native(_reply("not json"), _reply('{"a": 1}'))
    assert client.complete_json("give me json", temperature=0.2) == {"a": 1}
    first, second = model.create_chat_completion.call_args_list
    assert first.kwargs["response_format"] == {"type": "json_object"}
    assert first.kwargs["temperature"] == 0.2
    assert second.kwargs["temperature"] > 0.2


def test_json_grammar_is_dropped_when_unsupported():
    model = Mock()
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        if "response_format" in kwargs:
            raise TypeError("unexpected keyword argument 'response_format'")
        return _reply('{"ok": true}')

    model.create_chat_completion.side_effect = create
    model.tokenize.side_effect = lambda data, **_: list(range(len(data) // 4))
    client = LLMClient("model.gguf", context_size=4096)
    client._model = model
    try:
        assert client.complete_json("json please") == {"ok": True}
        assert "response_format" not in calls[-1]
    finally:
        LLMClient._json_grammar_ok = True


def test_exact_token_count_is_used_for_the_budget():
    client, model = _native()
    available = client.available_output_tokens("x" * 4000)
    # 1000 tokens counted by the tokenizer, not the 1333 the estimate would give.
    assert available == 4096 - 1000 - 16 - client._EXACT_SAFETY_TOKENS


def test_truncated_prose_is_kept_when_allowed():
    text = "He ran. She shouted at him. Then the door"
    client, _ = _native(*[_reply(text, "length")] * 3)
    client.context_size = 1024
    result = client.complete("write", max_tokens=10_000, allow_truncated=True)
    assert result == "He ran. She shouted at him."
    assert client.truncations == 1
    client2, _ = _native(*[_reply(text, "length")] * 3)
    client2.context_size = 1024
    with pytest.raises(LLMError):
        client2.complete("write", max_tokens=10_000)


def test_cut_to_last_sentence():
    assert _cut_to_last_sentence('"Run!" he said. And then') == '"Run!" he said.'
    assert _cut_to_last_sentence("no end at all") == ""


# ---------------------------------------------------------------- fallbacks


def test_summary_falls_back_to_the_scene_plan(tmp_path):
    class FailingLLM:
        def complete(self, *args, **kwargs):
            raise LLMError("prompt too long")

    writer, state = make_writer(tmp_path, FailingLLM())
    chapter = state.step_path("write", 1, 1, "chapter")
    chapter.parent.mkdir(parents=True, exist_ok=True)
    chapter.write_text("Text.", encoding="utf-8")
    state.mark_done("write", 1, 1, "chapter")
    write_json(state.step_path("write", 1, 1, "plan"),
               {"scenes": [{"summary": "Daniel wakes."}, {"summary": "He meets Rex."}]})
    assert writer.summarize_chapter(1, 1) == "Daniel wakes. He meets Rex."
    assert "event=fallback" in (state.root / "progress.log").read_text(encoding="utf-8")


# ---------------------------------------------------------------- preflight


def _cfg(tmp_path, **extra):
    model = tmp_path / "m.gguf"
    model.write_bytes(b"x")
    base = dict(llm_model_path=str(model), llm_gpu_layers=-1, cover_enabled=True,
                cover_style="text", trial_active=False, trial_chapters=0)
    base.update(extra)
    return SimpleNamespace(**base)


def _machine(**over):
    machine = dict(which=lambda n: "/usr/bin/" + n, has_module=lambda n: True,
                   cuda_available=lambda: True, free_bytes=lambda p: 100 * 1024 ** 3)
    machine.update(over)
    return machine


def test_preflight_passes_on_a_ready_machine(tmp_path):
    result = preflight(_cfg(tmp_path), tmp_path / "output", **_machine())
    assert result.ok and not result.warnings


def test_preflight_reports_everything_missing_at_once(tmp_path):
    cfg = _cfg(tmp_path, llm_model_path=str(tmp_path / "missing.gguf"), trial_active=True, trial_chapters=3)
    result = preflight(cfg, tmp_path, **_machine(
        which=lambda n: None, has_module=lambda n: n != "qwen_tts", free_bytes=lambda p: 2 * 1024 ** 3,
    ))
    text = "\n".join(result.errors)
    assert "missing.gguf" in text and "ffmpeg" in text and "qwen-tts" in text and "GB free" in text
    assert any("trial is on" in w for w in result.warnings)


def test_preflight_skips_audio_checks_for_writing_only(tmp_path):
    result = preflight(_cfg(tmp_path), tmp_path, audio=False, **_machine(which=lambda n: None))
    assert result.ok


# ---------------------------------------------------------------- manuscript + archive


def _written_book(tmp_path):
    config = make_config(tmp_path)
    state = RunState(root=tmp_path / "output", config=config)
    for number, scenes in ((1, ["First scene.", "Second scene."]), (2, ["Only scene."])):
        md = state.step_path("write", 1, number, "chapter")
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text("\n\n".join(scenes), encoding="utf-8")
        store = {str(i): {"blocks": [{"kind": "narration", "speaker": "narrator", "text": s,
                                      "break_before": True}]} for i, s in enumerate(scenes)}
        write_json(md.with_name(f"chapter_{number:02d}.blocks.json"), store)
    audio = state.root / "book_01" / "audio"
    audio.mkdir(parents=True)
    (audio / "chapter_01.wav").write_bytes(b"RIFF")
    return config, state


def _meta(**over):
    data = dict(title="The Worst Class", author="Ronen Rossin", series="Glitch", sequence=1,
                chapter_titles=["Cold Stone", "Status Window"], description="A blurb & more.")
    data.update(over)
    return BookMeta(**data)


def test_manuscript_markdown_and_epub(tmp_path):
    _config, state = _written_book(tmp_path)
    chapters = book_scenes(state, 1, 2)
    assert chapters == [["First scene.", "Second scene."], ["Only scene."]]
    md = markdown_document(_meta(), chapters)
    assert "## Chapter 1: Cold Stone" in md and "* * *" in md
    epub = write_epub(tmp_path / "book.epub", _meta(), chapters)
    with zipfile.ZipFile(epub) as z:
        assert z.namelist()[0] == "mimetype"
        assert z.getinfo("mimetype").compress_type == zipfile.ZIP_STORED
        assert z.read("mimetype") == b"application/epub+zip"
        assert "OEBPS/chapter_02.xhtml" in z.namelist()
        assert "A blurb &amp; more." in z.read("OEBPS/content.opf").decode()


def test_archive_keeps_text_and_skips_audio(tmp_path):
    _config, state = _written_book(tmp_path)
    assert archive_work_tree(state, 1)
    with zipfile.ZipFile(archive_path(state, 1)) as z:
        names = z.namelist()
    assert any(n.endswith("chapter_01.md") for n in names)
    assert not any("audio" in n or n.endswith(".wav") for n in names)
    # An existing archive is never replaced (it is always complete).
    before = archive_path(state, 1).read_bytes()
    (state.root / "book_01" / "chapters" / "chapter_01.md").unlink()
    assert archive_work_tree(state, 1)
    assert archive_path(state, 1).read_bytes() == before


# ---------------------------------------------------------------- report + dashboard


def test_run_report_and_health(tmp_path):
    config, state = _written_book(tmp_path)
    log_event(state.root, "fallback", "ledger not updated for this chapter: boom", 1, 2)
    log_event(state.root, "speaker", "guessed Rex", 1, 1, 3)
    log_event(state.root, "context", "scene prompt trimmed", 2, 4)
    events = parse_log(state.root)
    assert events[0]["event"] == "fallback" and events[0]["chapter"] == 2

    health = run_health(state.root)
    assert health["issues"] == 1 and health["books"] == [1, 2]
    assert health["rows"][0]["event"] == "fallback"
    assert "ch 2" in health["recent"][0]["text"]

    report = book_report(state, config, 1, 2, "The Worst Class")
    text = report_markdown(report)
    assert "1 step(s) were skipped or worked around" in text
    assert "ledger not updated" in text
    assert "| 1 |" in text  # chapter table
    assert "trimmed" not in text  # book 2's event is not in book 1's report


def test_health_shows_only_the_latest_starts_warnings(tmp_path):
    root = tmp_path / "output"
    log_event(root, "run_start", "trial")
    log_event(root, "preflight", "warning: trial is on")
    log_event(root, "fallback", "ledger not updated", 1, 1)
    log_event(root, "run_start", "full run")
    log_event(root, "preflight", "warning: low disk space")

    health = run_health(root)

    texts = [item["text"] for item in health["recent"]]
    assert "warning: low disk space" in texts
    assert "warning: trial is on" not in texts
    assert any("ledger not updated" in t for t in texts)
    assert {row["event"] for row in health["rows"]} == {"preflight", "fallback"}
    assert health["issues"] == 2


# The real function: conftest replaces main.run_preflight with a no-op.
from storyai.main import run_preflight as _real_run_preflight  # noqa: E402


def test_run_preflight_logs_a_start_marker(tmp_path, monkeypatch):
    import storyai.main as main
    from storyai.preflight import PreflightResult

    monkeypatch.setattr(main, "preflight", lambda *a, **k: PreflightResult([], []))
    config, state = _written_book(tmp_path)
    _real_run_preflight(config, state, writing=True, audio=False)
    assert [e["event"] for e in parse_log(state.root)] == ["run_start"]


def test_dashboard_serves_health(tmp_path):
    dashboard = ProgressDashboard(port=0)
    dashboard.set_health_provider(lambda: {"rows": [{"event": "fallback"}], "issues": 1})
    url = dashboard.start()
    try:
        with urllib.request.urlopen(url + "api/health", timeout=5) as response:
            assert json.loads(response.read())["issues"] == 1
        with urllib.request.urlopen(url, timeout=5) as response:
            assert "Run health" in response.read().decode()
    finally:
        dashboard.stop()
