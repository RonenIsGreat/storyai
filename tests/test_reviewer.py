"""Second reviewer model (batched per chapter), refusal check and --output."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from storyai import main
from storyai.config import Config, ConfigError
from storyai.llm import ModelPool, RoleLLM
from storyai.refusal import refusal_reason
from storyai.state import RunState
from storyai.writer import Writer
from tests.test_adaptive_pipeline import BIBLE, SCENE_PROSE, ScriptedLLM, make, scene_entry, write_config
from tests.test_review_cycles import REWRITE, review, store_of


class Client(ScriptedLLM):
    """A scripted model that counts how often it is unloaded."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.closes = 0
        self.truncations = 0

    def close(self):
        self.closes += 1


# ---------------------------------------------------------------- refusal


@pytest.mark.parametrize("text", [
    "I'm sorry, but I can't write that scene.",
    "I can't help with this request because it is sexual content.",
    "As an AI language model, I must decline.",
    "Here is the revised scene:\n\nI ran.",
    "Sure! Here's the rewritten draft with tighter pacing.\n\nI ran.",
    "I ran.\n\nLet me know if you'd like any changes.",
    "I ran.\n\nWord count: 812",
    "I ran.\n\nI've tightened the scene and cut the repeated thoughts.",
])
def test_refusals_and_notes_to_the_reader_are_caught(text):
    assert refusal_reason(text)


@pytest.mark.parametrize("text", [
    "I can't do this. I won't go back.",
    "Okay, so here's the thing about dying on live TV.",
    "Here's the story of how I lost my dignity.",
    '[Rex] "As an AI language model, I find you pathetic," Rex said.',
    "I can't write my own name anymore without shaking.",
    "I hope you're happy, admins.",
    "Sure enough, the ring started glowing.",
    '[Host] "Note: refunds are not available," the host said.',
])
def test_first_person_narration_is_not_a_refusal(text):
    assert refusal_reason(text) is None


def test_a_refused_draft_is_redrafted_and_logged(tmp_path):
    llm = ScriptedLLM(complete=[(
        "Write this scene:", ["I'm sorry, but I can't write that scene.", SCENE_PROSE],
    )])
    config, state = make(tmp_path, llm)
    Writer(config, state, llm).write_chapter(1, 1, scene_entry(), BIBLE)
    drafts = llm.prompts("complete", "Write this scene:")
    assert "Write only the scene itself" in drafts[1]
    assert "sorry" not in state.step_path("write", 1, 1, "chapter").read_text(encoding="utf-8")
    assert "event=refusal" in (state.root / "progress.log").read_text(encoding="utf-8")


# ---------------------------------------------------------------- config


def test_review_model_settings(tmp_path):
    config = Config.load(write_config(tmp_path, review_model_path="C:/models/editor.gguf",
                                      review_gpu_layers=20))
    assert config.has_reviewer
    assert config.reviewer_context_size == config.llm_context_size
    assert config.reviewer_gpu_layers == 20
    out = tmp_path / "round.yaml"
    config.dump(out)
    assert Config.load(out) == config
    plain = Config.load(write_config(tmp_path))
    assert not plain.has_reviewer and "review_model_path" not in plain.to_dict()
    same = Config.load(write_config(tmp_path, review_model_path="C:\\models\\model.gguf"))
    assert not same.has_reviewer  # the writer's own file: one model


def test_review_model_must_be_a_gguf(tmp_path):
    with pytest.raises(ConfigError, match="review_model_path"):
        Config.load(write_config(tmp_path, review_model_path="C:/models/editor.bin"))


# ---------------------------------------------------------------- model pool


def test_model_pool_keeps_one_model_loaded():
    writer, reviewer = Client(complete=[("w", "W")]), Client(complete=[("r", "R")])
    pool = ModelPool({"writer": writer, "reviewer": reviewer})
    w, r = RoleLLM(pool, "writer"), RoleLLM(pool, "reviewer")
    assert w.complete("w") == "W" and w.complete("w") == "W"
    assert pool.switches == 0 and reviewer.closes == 1  # unloaded before the first use
    assert r.complete("r") == "R"
    assert pool.switches == 1 and writer.closes == 1
    w.close()
    assert writer.closes == 2 and reviewer.closes == 2 and pool.active is None


def test_make_models(monkeypatch, tmp_path):
    made = []
    monkeypatch.setattr(main, "LLMClient", lambda path, **kw: made.append((path, kw)) or MagicMock())
    config = Config.load(write_config(tmp_path))
    llm, reviewer = main.make_models(config)
    assert reviewer is None and len(made) == 1
    config = Config.load(write_config(tmp_path, review_model_path="C:/models/editor.gguf",
                                      review_context_size=8192))
    llm, reviewer = main.make_models(config)
    assert isinstance(llm, RoleLLM) and isinstance(reviewer, RoleLLM)
    assert llm.pool is reviewer.pool
    assert made[-1] == ("C:/models/editor.gguf", {"context_size": 8192, "gpu_layers": -1,
                                                "flash_attn": False})


# ---------------------------------------------------------------- batched review


def _split_writer(tmp_path, **review_overrides):
    critique = {"issues": [{"quote": "I stepped into the warehouse.", "problem": "Flat opening."}]}
    writer = Client(complete=[("CURRENT VERSION OF THIS SCENE", REWRITE), ("Write this scene:", SCENE_PROSE)])
    reviewer = Client(complete_json=[
        ("demanding fiction editor", critique),
        ("Score this chapter", {"score": 8, "weakest_scene": 1, "problem": "Fine."}),
    ])
    pool = ModelPool({"writer": writer, "reviewer": reviewer})
    config, state = make(tmp_path, writer, review=review(
        llm_critique=True, max_revisions=1, chapter_min_score=6, **review_overrides))
    return Writer(config, state, RoleLLM(pool, "writer"), RoleLLM(pool, "reviewer")), state, writer, reviewer, pool


def test_reviewer_model_reviews_and_writer_revises_in_batches(tmp_path):
    w, state, writer, reviewer, pool = _split_writer(tmp_path)
    w.write_chapter(1, 1, scene_entry(), BIBLE)

    # The reviewer only reviewed; the writer only wrote.
    assert reviewer.prompts("complete") == []
    assert len(reviewer.prompts("json", "demanding fiction editor")) == 2
    assert len(reviewer.prompts("json", "Score this chapter")) == 1
    assert writer.prompts("json", "demanding fiction editor") == []
    assert writer.prompts("json", "Score this chapter") == []
    # Drafts, then reviews, then revisions, then the score: three switches.
    assert pool.switches == 3
    store = store_of(w)
    assert all(store[k]["review"]["stage"] == "done" for k in store)
    assert store["0"]["prose"] == REWRITE
    assert '"I stepped into the warehouse.": Flat opening.' in writer.prompts(
        "complete", "CURRENT VERSION OF THIS SCENE")[0]
    assert state.is_done("write", 1, 1, "chapter")

    # A finished chapter is not reviewed again.
    calls = len(writer.calls) + len(reviewer.calls)
    w.write_chapter(1, 1, scene_entry(), BIBLE)
    assert len(writer.calls) + len(reviewer.calls) == calls


def test_batched_review_resumes_after_the_reviewer_batch(tmp_path):
    w, state, writer, reviewer, pool = _split_writer(tmp_path)
    original = w._rewrite_scene

    def stop(*args, **kwargs):
        raise KeyboardInterrupt

    w._rewrite_scene = stop
    with pytest.raises(KeyboardInterrupt):
        w.write_chapter(1, 1, scene_entry(), BIBLE)
    assert {r["review"]["stage"] for r in store_of(w).values()} == {"reviewed"}
    critiques = len(reviewer.prompts("json", "demanding fiction editor"))

    w._rewrite_scene = original
    w.write_chapter(1, 1, scene_entry(), BIBLE)
    assert len(reviewer.prompts("json", "demanding fiction editor")) == critiques  # not re-reviewed
    assert {r["review"]["stage"] for r in store_of(w).values()} == {"done"}
    assert state.is_done("write", 1, 1, "chapter")


# ---------------------------------------------------------------- --output


def test_output_option_puts_work_and_library_in_one_folder(tmp_path, monkeypatch):
    cfg = write_config(tmp_path)
    monkeypatch.setattr(main, "LLMClient", MagicMock())
    monkeypatch.setattr(main, "create_engine", MagicMock())
    monkeypatch.setattr(main, "_open_dashboard", lambda _url: None)
    run = MagicMock()
    monkeypatch.setattr(main, "run_pipeline", run)
    bake = tmp_path / "bake" / "gemma"
    assert main.main(["--config", str(cfg), "--output", str(bake), "run"]) == 0
    args, kwargs = run.call_args
    assert isinstance(args[1], RunState) and Path(args[1].root) == bake / "output"
    assert kwargs["final_root"] == bake / "final"
