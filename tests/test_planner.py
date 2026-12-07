"""Unit tests for storyai.planner (bible, arc, outlines with mocked LLM).

Most tests mock the LLM at the ``complete_json`` level (a ``Mock`` with the
payload pre-configured) to check artifact persistence, resume and prompt
content. The retry tests use a REAL ``LLMClient`` around a mocked OpenAI
client (the ``test_llm.py`` pattern) so the planner's REAL validators run
against bad-then-good payloads and the real retry loop is exercised.
"""

import json
from unittest.mock import Mock

import pytest
import yaml

from storyai.config import Config
from storyai.llm import LLMClient, LLMError
from storyai.planner import Planner, validate_bible, validate_outline, validate_title
from storyai.state import RunState, write_json


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def make_config(tmp_path) -> Config:
    """Small test config (2 books, 2 chapters each) written as YAML."""
    data = {
        "premise": "A lighthouse keeper discovers the light holds back something old.",
        "genre": "literary fantasy",
        "tone": "atmospheric",
        "audience": "adult readers",
        "num_books": 2,
        "chapters_per_book": 2,
        "words_per_chapter": 3000,
        "pov": "third person limited",
        "llm_url": "http://localhost:5001/v1",
        "tts_engine": "kokoro",
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return Config.load(path)


def make_planner(tmp_path, llm=None):
    """Planner over a tmp output tree with an injectable (mocked) LLM."""
    config = make_config(tmp_path)
    state = RunState(root=tmp_path / "output", config=config)
    if llm is None:
        llm = Mock()
    return Planner(config, state, llm), state


def make_real_llm(sleeps=None):
    """Real LLMClient around a fresh mock OpenAI client.

    Returns ``(llm, mock_client, sleeps)``; the validator and retry loop
    inside ``complete_json`` are the real ones.
    """
    if sleeps is None:
        sleeps = []
    mock_client = Mock()
    llm = LLMClient(
        "http://localhost:5001/v1",
        client=mock_client,
        sleep=sleeps.append,
    )
    return llm, mock_client, sleeps


def response_with(content):
    """Mock a chat completion response with the given message content."""
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = content
    return response


def user_prompts(mock_client):
    """User-role prompt of each mocked chat completion call, in order."""
    return [
        call.kwargs["messages"][-1]["content"]
        for call in mock_client.chat.completions.create.call_args_list
    ]


def valid_bible():
    return {
        "world": "The island of Veth, where the lighthouse beam holds back the Drowned.",
        "rules": ["The light must never go out", "The Drowned cannot cross dry land"],
        "themes": ["duty", "grief"],
        "characters": [
            {
                "name": "Mara",
                "role": "protagonist",
                "voice_description": "Short clipped sentences, soft voice, swallows words when nervous.",
            },
            {
                "name": "Old Fen",
                "role": "mentor",
                "voice_description": "Gravelly drawl, long pauses, quotes old sea sayings.",
            },
        ],
    }


def valid_arc(num_books=2):
    return [
        {
            "book": "1",
            "goal": "Mara keeps the light burning through the Long Dark.",
            "climax": "The Drowned breach the lamp room and Mara relights the beacon.",
            "change": "Mara accepts the keeper's curse binds her to the island.",
        },
        {
            "book": "2",
            "goal": "Mara finds a way to break the curse without darkening the island.",
            "climax": "Mara drowns herself in the beam to seal the Drowned away.",
            "change": "The light becomes self-sustaining; the island is free but Mara is gone.",
        },
    ][:num_books]


def valid_outline(chapters_per_book=2):
    chapters = []
    for number in range(1, chapters_per_book + 1):
        chapters.append(
            {
                "number": number,
                "title": f"Chapter {number}",
                "summary": f"Things happen in chapter {number}.",
                "beats": [
                    f"Mara climbs the lamp tower in chapter {number}.",
                    f"The wick drowns and the light gutters (chapter {number}).",
                    f"Old Fen arrives with oil and a warning (chapter {number}).",
                    f"The Drowned scratch at the door; Mara relights the wick (chapter {number}).",
                ],
            }
        )
    return {"chapters": chapters}


# ---------------------------------------------------------------------------
# series_bible
# ---------------------------------------------------------------------------


def test_series_bible_saves_artifact_and_marks_done(tmp_path):
    bible = valid_bible()
    llm = Mock()
    llm.complete_json.return_value = bible
    planner, state = make_planner(tmp_path, llm)

    result = planner.series_bible()

    assert result == bible
    path = tmp_path / "output" / "series" / "bible.json"
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8")) == bible
    assert state.is_done("plan", 0, 0, "bible")
    llm.complete_json.assert_called_once()
    # The prompt embeds the configured context.
    prompt = llm.complete_json.call_args.args[0]
    assert "lighthouse keeper" in prompt
    assert "literary fantasy" in prompt
    assert "atmospheric" in prompt
    assert "adult readers" in prompt
    assert "third person limited" in prompt
    assert "how their voice changes with emotion" in prompt
    assert "pitch, pace, volume, and vocal texture" in prompt


def test_series_bible_retries_when_voice_description_missing(tmp_path):
    bad_bible = valid_bible()
    bad_bible["characters"][0]["voice_description"] = ""
    good_bible = valid_bible()
    llm, mock_client, _ = make_real_llm()
    mock_client.chat.completions.create.side_effect = [
        response_with(json.dumps(bad_bible)),
        response_with(json.dumps(good_bible)),
    ]
    planner, state = make_planner(tmp_path, llm)

    result = planner.series_bible()

    # The real validator rejected the first payload (empty voice_description),
    # so the second attempt's (valid) payload is what got saved.
    assert mock_client.chat.completions.create.call_count == 2
    assert result == good_bible
    assert state.is_done("plan", 0, 0, "bible")
    saved = json.loads(
        (tmp_path / "output" / "series" / "bible.json").read_text(encoding="utf-8")
    )
    assert saved == good_bible
    # The retry prompt feeds the validator error back to the model.
    prompts = user_prompts(mock_client)
    assert "voice_description" in prompts[1]


def test_series_bible_raises_after_retries_exhausted(tmp_path):
    bad_bible = valid_bible()
    bad_bible["characters"][1].pop("voice_description")
    llm, mock_client, _ = make_real_llm()
    mock_client.chat.completions.create.return_value = response_with(
        json.dumps(bad_bible)
    )
    planner, state = make_planner(tmp_path, llm)

    with pytest.raises(LLMError, match="voice_description"):
        planner.series_bible()

    # All retries consumed; no artifact written, step not marked done.
    assert mock_client.chat.completions.create.call_count == 3
    assert not (tmp_path / "output" / "series" / "bible.json").exists()
    assert not state.is_done("plan", 0, 0, "bible")


def test_validate_bible_unit_cases():
    # Valid bible passes.
    assert validate_bible(valid_bible()) is None
    # Missing voice_description raises with the specific message.
    bad = valid_bible()
    bad["characters"][1].pop("voice_description")
    with pytest.raises(ValueError, match="characters\\[1\\] missing non-empty voice_description"):
        validate_bible(bad)
    # Empty name is rejected too.
    bad = valid_bible()
    bad["characters"][0]["name"] = "   "
    with pytest.raises(ValueError, match="characters\\[0\\] missing non-empty name"):
        validate_bible(bad)
    # Zero characters is rejected.
    bad = valid_bible()
    bad["characters"] = []
    with pytest.raises(ValueError, match="at least 1"):
        validate_bible(bad)
    # Missing top-level key is rejected.
    bad = valid_bible()
    del bad["world"]
    with pytest.raises(ValueError, match="missing required key"):
        validate_bible(bad)


# ---------------------------------------------------------------------------
# series_arc
# ---------------------------------------------------------------------------


def test_series_arc_saves_list_and_marks_done(tmp_path):
    llm = Mock()
    llm.complete_json.return_value = {"books": valid_arc()}
    planner, state = make_planner(tmp_path, llm)

    result = planner.series_arc(valid_bible())

    assert result == valid_arc()
    assert isinstance(result, list)
    assert len(result) == 2
    path = tmp_path / "output" / "series" / "arc.json"
    assert path.is_file()
    # The saved artifact is the inner list (complete_json returns objects,
    # so the prompt asks for {"books": [...]} and the list is unwrapped).
    assert json.loads(path.read_text(encoding="utf-8")) == valid_arc()
    assert state.is_done("plan", 0, 0, "arc")
    # Prompt carries the num_books count and the bible.
    prompt = llm.complete_json.call_args.args[0]
    assert "2 books" in prompt
    assert "Mara" in prompt


def test_series_arc_rejects_wrong_book_count(tmp_path):
    # 3 entries, but the config wants exactly 2.
    extra = {
        "book": "3",
        "goal": "A third book nobody asked for.",
        "climax": "It ends abruptly.",
        "change": "Nothing changes.",
    }
    bad_arc = {"books": valid_arc() + [extra]}
    llm, mock_client, _ = make_real_llm()
    mock_client.chat.completions.create.return_value = response_with(
        json.dumps(bad_arc)
    )
    planner, state = make_planner(tmp_path, llm)

    with pytest.raises(LLMError, match="at most 2"):
        planner.series_arc(valid_bible())

    assert mock_client.chat.completions.create.call_count == 3
    assert not (tmp_path / "output" / "series" / "arc.json").exists()
    assert not state.is_done("plan", 0, 0, "arc")


# ---------------------------------------------------------------------------
# book_outline
# ---------------------------------------------------------------------------


def test_book_outline_saves_artifact_and_marks_done(tmp_path):
    outline = valid_outline()
    llm = Mock()
    llm.complete_json.return_value = outline
    planner, state = make_planner(tmp_path, llm)

    arc_entry = valid_arc()[0]
    result = planner.book_outline(1, arc_entry)

    assert result == outline
    path = tmp_path / "output" / "book_01" / "outline.json"
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8")) == outline
    assert state.is_done("plan", 1, 0, "outline")
    # Prompt embeds the arc entry's goal and the book position.
    prompt = llm.complete_json.call_args.args[0]
    assert "keeps the light burning" in prompt
    assert "book 1 of 2" in prompt


def test_book_outline_rejects_two_beats_then_succeeds(tmp_path):
    bad_outline = valid_outline()
    bad_outline["chapters"][0]["beats"] = ["only one beat", "and a second"]
    good_outline = valid_outline()
    llm, mock_client, _ = make_real_llm()
    mock_client.chat.completions.create.side_effect = [
        response_with(json.dumps(bad_outline)),
        response_with(json.dumps(good_outline)),
    ]
    planner, state = make_planner(tmp_path, llm)

    result = planner.book_outline(1, valid_arc()[0])

    # Real validator rejected the 2-beat chapter; the valid payload was saved.
    assert mock_client.chat.completions.create.call_count == 2
    assert result == good_outline
    assert state.is_done("plan", 1, 0, "outline")
    saved = json.loads(
        (tmp_path / "output" / "book_01" / "outline.json").read_text(encoding="utf-8")
    )
    assert saved == good_outline
    # The retry prompt carries the beats error.
    prompts = user_prompts(mock_client)
    assert "3 to 5 beats" in prompts[1]


def test_validate_outline_unit_cases():
    assert validate_outline(valid_outline(), 2) is None
    # 2 beats -> rejected.
    bad = valid_outline()
    bad["chapters"][0]["beats"] = ["a", "b"]
    with pytest.raises(ValueError, match="3 to 5 beats"):
        validate_outline(bad, 2)
    # 6 beats -> rejected.
    bad = valid_outline()
    bad["chapters"][1]["beats"] = [f"beat {i}" for i in range(6)]
    with pytest.raises(ValueError, match="3 to 5 beats"):
        validate_outline(bad, 2)
    # Empty beat string -> rejected.
    bad = valid_outline()
    bad["chapters"][0]["beats"][0] = "   "
    with pytest.raises(ValueError, match="non-empty string"):
        validate_outline(bad, 2)
    # Wrong chapter count -> rejected.
    bad = valid_outline(chapters_per_book=3)
    with pytest.raises(ValueError, match="at most 2"):
        validate_outline(bad, 2)


def test_book_outline_prompt_includes_prior_summary_and_ledger(tmp_path):
    llm = Mock()
    llm.complete_json.return_value = valid_outline()
    planner, _ = make_planner(tmp_path, llm)

    ledger = {
        "locations": ["The Lamp Room", "Veth Harbor"],
        "facts": ["Mara is bound to the island"],
    }
    planner.book_outline(
        2,
        valid_arc()[1],
        prior_book_summary="Book 1 ended with Mara accepting the keeper's curse.",
        final_ledger=ledger,
    )

    prompt = llm.complete_json.call_args.args[0]
    assert "Book 1 ended with Mara accepting the keeper's curse." in prompt
    # A marker of the ledger content (location names) is embedded.
    assert "Veth Harbor" in prompt
    assert "The Lamp Room" in prompt


def test_book_outline_prompt_omits_continuity_for_first_book(tmp_path):
    llm = Mock()
    llm.complete_json.return_value = valid_outline()
    planner, _ = make_planner(tmp_path, llm)

    planner.book_outline(1, valid_arc()[0])

    prompt = llm.complete_json.call_args.args[0]
    assert "Previous book summary" not in prompt
    assert "Final ledger" not in prompt


def test_book_outline_prompt_demands_concrete_beats(tmp_path):
    llm = Mock()
    llm.complete_json.return_value = valid_outline()
    planner, _ = make_planner(tmp_path, llm)

    planner.book_outline(1, valid_arc()[0])

    prompt = llm.complete_json.call_args.args[0]
    assert "3 to 5 concrete, specific beats" in prompt
    assert "who does what" in prompt


# ---------------------------------------------------------------------------
# book_title
# ---------------------------------------------------------------------------


def test_book_title_saves_artifact_and_marks_done(tmp_path):
    llm = Mock()
    llm.complete_json.return_value = {"title": "The Ember Gate"}
    planner, state = make_planner(tmp_path, llm)

    result = planner.book_title(1, valid_arc()[0])

    assert result == "The Ember Gate"
    path = tmp_path / "output" / "book_01" / "title.json"
    assert path.is_file()
    assert json.loads(path.read_text(encoding="utf-8")) == {"title": "The Ember Gate"}
    assert state.is_done("plan", 1, 0, "title")
    # Prompt embeds the arc entry's goal and the book position.
    prompt = llm.complete_json.call_args.args[0]
    assert "keeps the light burning" in prompt
    assert "book 1 of 2" in prompt


def test_book_title_resume_makes_no_llm_call(tmp_path):
    llm = Mock()
    planner, state = make_planner(tmp_path, llm)

    # Simulate an earlier completed run.
    write_json(state.step_path("plan", 1, 0, "title"), {"title": "The Ember Gate"})
    state.mark_done("plan", 1, 0, "title")

    result = planner.book_title(1, valid_arc()[0])

    assert result == "The Ember Gate"
    llm.complete_json.assert_not_called()


def test_book_title_prompt_includes_prior_summary(tmp_path):
    llm = Mock()
    llm.complete_json.return_value = {"title": "The Drowned Light"}
    planner, _ = make_planner(tmp_path, llm)

    planner.book_title(
        2,
        valid_arc()[1],
        prior_book_summary="Book 1 ended with Mara accepting the keeper's curse.",
    )

    prompt = llm.complete_json.call_args.args[0]
    assert "Book 1 ended with Mara accepting the keeper's curse." in prompt


def test_book_title_prompt_omits_continuity_for_first_book(tmp_path):
    llm = Mock()
    llm.complete_json.return_value = {"title": "The Ember Gate"}
    planner, _ = make_planner(tmp_path, llm)

    planner.book_title(1, valid_arc()[0])

    prompt = llm.complete_json.call_args.args[0]
    assert "Previous book summary" not in prompt


def test_validate_title_unit_cases():
    assert validate_title({"title": "The Ember Gate"}) is None
    # Missing key -> rejected.
    with pytest.raises(ValueError, match="missing required key"):
        validate_title({})
    # Empty title -> rejected by the min_length bound; whitespace-only by
    # the non-empty check.
    with pytest.raises(ValueError, match="at least 1"):
        validate_title({"title": ""})
    with pytest.raises(ValueError, match="non-empty string"):
        validate_title({"title": "   "})
    # Over 80 characters -> rejected.
    with pytest.raises(ValueError, match="at most 80"):
        validate_title({"title": "x" * 81})
    # Wrong type -> rejected.
    with pytest.raises(ValueError, match="must be of type str"):
        validate_title({"title": 42})


# ---------------------------------------------------------------------------
# Resume
# ---------------------------------------------------------------------------


def test_series_bible_resume_makes_no_llm_call(tmp_path):
    bible = valid_bible()
    llm = Mock()
    planner, state = make_planner(tmp_path, llm)

    # Simulate an earlier completed run.
    write_json(state.step_path("plan", 0, 0, "bible"), bible)
    state.mark_done("plan", 0, 0, "bible")

    result = planner.series_bible()

    assert result == bible
    llm.complete_json.assert_not_called()


def test_book_outline_resume_makes_no_llm_call(tmp_path):
    outline = valid_outline()
    llm = Mock()
    planner, state = make_planner(tmp_path, llm)

    write_json(state.step_path("plan", 1, 0, "outline"), outline)
    state.mark_done("plan", 1, 0, "outline")

    result = planner.book_outline(1, valid_arc()[0])

    assert result == outline
    llm.complete_json.assert_not_called()


# ---------------------------------------------------------------------------
# Full planning chain (Done-When)
# ---------------------------------------------------------------------------


def test_full_planning_chain_produces_all_artifacts(tmp_path):
    llm = Mock()
    llm.complete_json.side_effect = [
        valid_bible(),
        {"books": valid_arc()},
        valid_outline(),
    ]
    planner, state = make_planner(tmp_path, llm)

    bible = planner.series_bible()
    arc = planner.series_arc(bible)
    outline = planner.book_outline(1, arc[0])

    assert llm.complete_json.call_count == 3
    output = tmp_path / "output"
    assert (output / "series" / "bible.json").is_file()
    assert (output / "series" / "arc.json").is_file()
    assert (output / "book_01" / "outline.json").is_file()
    assert state.is_done("plan", 0, 0, "bible")
    assert state.is_done("plan", 0, 0, "arc")
    assert state.is_done("plan", 1, 0, "outline")
    # Artifacts on disk match the returned values.
    assert json.loads((output / "series" / "bible.json").read_text(encoding="utf-8")) == bible
    assert json.loads((output / "series" / "arc.json").read_text(encoding="utf-8")) == arc
    assert json.loads(
        (output / "book_01" / "outline.json").read_text(encoding="utf-8")
    ) == outline
