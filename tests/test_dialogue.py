"""Unit tests for storyai.dialogue (quote splitting + speaker tagging).

``split_quotes`` is pure and tested directly on fixture chapters.
``tag_speakers`` is tested with a mocked LLM (plain ``Mock`` for the happy
path) and with a real :class:`LLMClient` over a mocked OpenAI client for the
retry path, mirroring the test_planner / test_writer patterns.
"""

import json
from unittest.mock import Mock

import pytest
import yaml

from storyai.config import Config
from storyai.dialogue import split_quotes, tag_speakers, validate_speaker_map
from storyai.llm import LLMClient
from storyai.state import RunState, write_json


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def make_config(tmp_path) -> Config:
    data = {
        "premise": "A lighthouse keeper discovers the light holds back something old.",
        "genre": "literary fantasy",
        "tone": "atmospheric",
        "audience": "adult readers",
        "num_books": 1,
        "chapters_per_book": 3,
        "words_per_chapter": 900,
        "pov": "third person limited",
        "llm_url": "http://localhost:5001/v1",
        "tts_engine": "kokoro",
        "avoid_phrases": ["suddenly"],
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return Config.load(path)


def make_state(tmp_path) -> RunState:
    return RunState(root=tmp_path / "output", config=make_config(tmp_path))


def bible_characters():
    return [
        {
            "name": "Mara",
            "role": "protagonist",
            "voice_description": "Short clipped sentences, soft voice.",
        },
        {
            "name": "Old Fen",
            "role": "mentor",
            "voice_description": "Gravelly drawl, long pauses.",
        },
    ]


CHAPTER_TEXT = (
    "Mara climbed the tower stairs until her lungs burned.\n\n"
    '"The light is dying," she whispered to the dark.\n\n'
    "Old Fen appeared at the door with a lantern.\n\n"
    '"We relight it together," he said, and held out the oil.\n\n'
    "She took the jar. The beam steadied, and the knocking below stopped."
)

END_TO_END_TEXT = (
    "The harbor was quiet except for the gulls.\n\n"
    '"Mara, the Drowned are back," Old Fen called from the jetty.\n\n'
    "She turned and saw the grey shapes under the waterline.\n\n"
    '"Then we light the beacon," she said, and took the oil from his hands.\n\n'
    '"Quick," he urged, "before the tide turns."\n\n'
    "He nodded and struck the match."
)

SCENE_BREAK_TEXT = (
    "Short opening beat.\n\n"
    '"Line one," Mara said.\n\n'
    "A long narration beat that runs well past the twenty-five word "
    "threshold and keeps on going so that the word counter is completely "
    "unambiguous about it.\n\n"
    '"Line two," Old Fen answered.\n\n'
    "Short closing beat here now."
)


def _real_llm(contents):
    """Real LLMClient around a mock OpenAI client returning *contents* in order."""
    mock_client = Mock()
    responses = []
    for content in contents:
        response = Mock()
        response.choices = [Mock()]
        response.choices[0].message.content = content
        responses.append(response)
    mock_client.chat.completions.create.side_effect = responses
    llm = LLMClient("http://localhost:5001/v1", client=mock_client, sleep=lambda _s: None)
    return llm, mock_client


# ---------------------------------------------------------------------------
# split_quotes (pure)
# ---------------------------------------------------------------------------


def test_split_quotes_plain_narration_only():
    text = "The wind moved through the rigging all night long."
    segments = split_quotes(text)
    assert segments == [{"kind": "narration", "text": text, "index": 0}]


def test_split_quotes_quoted_dialogue():
    segments = split_quotes('He said, "Hello there." She replied.')
    assert [s["kind"] for s in segments] == ["narration", "dialogue", "narration"]
    assert [s["index"] for s in segments] == [0, 1, 2]
    assert segments[0]["text"] == "He said, "
    assert segments[1]["text"] == "Hello there."
    assert segments[2]["text"] == " She replied."


def test_split_quotes_apostrophes_in_contractions_not_quotes():
    text = "It's a fine day, don't you think?"
    segments = split_quotes(text)
    assert segments == [{"kind": "narration", "text": text, "index": 0}]


def test_split_quotes_single_quote_dialogue():
    segments = split_quotes("'Hello,' she said.")
    assert [s["kind"] for s in segments] == ["dialogue", "narration"]
    assert segments[0]["text"] == "Hello,"
    assert segments[1]["text"] == " she said."


def test_split_quotes_curly_quotes():
    segments = split_quotes("\u201cGood morning,\u201d she said.")
    assert [s["kind"] for s in segments] == ["dialogue", "narration"]
    assert segments[0]["text"] == "Good morning,"
    assert segments[1]["text"] == " she said."


def test_split_quotes_nested_quotes_conservatively():
    segments = split_quotes('"I said \'stop now,\' he cried."')
    # The outer double-quoted span is ONE dialogue segment; the inner single
    # quotes stay verbatim inside the dialogue text (not split).
    assert [s["kind"] for s in segments] == ["dialogue"]
    assert segments[0]["text"] == "I said 'stop now,' he cried."


def test_split_quotes_empty_and_whitespace_segments_not_emitted():
    # Empty dialogue span between two narration spans: no empty segment is
    # emitted and the adjacent narration spans merge into one.
    segments = split_quotes('He said, "" and left.')
    assert [s["kind"] for s in segments] == ["narration"]
    assert segments[0]["text"] == "He said,  and left."

    assert split_quotes("   \n  ") == []
    assert split_quotes("") == []


# ---------------------------------------------------------------------------
# validate_speaker_map
# ---------------------------------------------------------------------------


def test_validate_speaker_map_rejects_bad_shapes():
    with pytest.raises(ValueError, match="JSON object"):
        validate_speaker_map(["Mara"], 1, ["Mara"])
    with pytest.raises(ValueError, match="exactly the keys"):
        validate_speaker_map({"1": "Mara"}, 2, ["Mara"])
    with pytest.raises(ValueError, match="not a known character"):
        validate_speaker_map({"1": "Mara", "2": "Stranger"}, 2, ["Mara"])
    # Valid: exact key set, values from the bible or "narrator".
    assert validate_speaker_map({"1": "narrator", "2": "Mara"}, 2, ["Mara"]) is None


# ---------------------------------------------------------------------------
# tag_speakers (mocked LLM)
# ---------------------------------------------------------------------------


def test_tag_speakers_preserves_line_count_and_tags_dialogue(tmp_path):
    state = make_state(tmp_path)
    llm = Mock()
    llm.complete_json.return_value = {"1": "Mara", "2": "Old Fen"}

    script = tag_speakers(CHAPTER_TEXT, bible_characters(), llm, 1, 1, state)

    # ONE batched call, asking about exactly the 2 numbered dialogue lines.
    assert llm.complete_json.call_count == 1
    prompt = llm.complete_json.call_args.args[0]
    assert "1: The light is dying," in prompt
    assert "2: We relight it together," in prompt
    assert "Mara" in prompt and "Old Fen" in prompt

    segments = script["segments"]
    assert [s["kind"] for s in segments] == [
        "narration", "dialogue", "narration", "dialogue", "narration",
    ]
    assert [s["speaker"] for s in segments] == [
        "narrator", "Mara", "narrator", "Old Fen", "narrator",
    ]
    assert segments[1]["text"] == "The light is dying,"
    assert segments[3]["text"] == "We relight it together,"
    assert state.is_done("dialogue", 1, 1, "script")


def test_tag_speakers_narrator_assigned_to_non_quoted_text(tmp_path):
    state = make_state(tmp_path)
    llm = Mock()
    llm.complete_json.return_value = {"1": "Mara", "2": "Old Fen"}

    script = tag_speakers(CHAPTER_TEXT, bible_characters(), llm, 1, 1, state)

    for segment in script["segments"]:
        if segment["kind"] == "narration":
            assert segment["speaker"] == "narrator"


def test_tag_speakers_no_dialogue_makes_no_llm_call(tmp_path):
    state = make_state(tmp_path)
    llm = Mock()
    text = "No one spoke. The wind moved through the rigging all night long."

    script = tag_speakers(text, bible_characters(), llm, 1, 1, state)

    llm.complete_json.assert_not_called()
    assert script["segments"] == [
        {"speaker": "narrator", "text": text, "kind": "narration", "scene_break": True}
    ]
    assert state.is_done("dialogue", 1, 1, "script")


def test_tag_speakers_unknown_speaker_rejected_with_retry(tmp_path):
    state = make_state(tmp_path)
    bad = json.dumps({"1": "Mara", "2": "Stranger"})
    good = json.dumps({"1": "Mara", "2": "Old Fen"})
    llm, mock_client = _real_llm([bad, good])

    script = tag_speakers(CHAPTER_TEXT, bible_characters(), llm, 1, 1, state)

    # The real validator rejected "Stranger" and the retry succeeded.
    assert mock_client.chat.completions.create.call_count == 2
    assert [s["speaker"] for s in script["segments"]] == [
        "narrator", "Mara", "narrator", "Old Fen", "narrator",
    ]
    # The validation error was fed back into the second prompt.
    second_prompt = mock_client.chat.completions.create.call_args_list[1].kwargs[
        "messages"
    ][-1]["content"]
    assert "Stranger" in second_prompt
    assert state.is_done("dialogue", 1, 1, "script")


def test_tag_speakers_end_to_end_fixture_writes_script_json(tmp_path):
    # Done-When: a realistic chapter round-trips to a complete script.json.
    state = make_state(tmp_path)
    llm = Mock()
    llm.complete_json.return_value = {
        "1": "Old Fen", "2": "Mara", "3": "Mara", "4": "Old Fen",
    }

    script = tag_speakers(END_TO_END_TEXT, bible_characters(), llm, 1, 1, state)

    path = state.step_path("dialogue", 1, 1, "script")
    assert path == tmp_path / "output" / "book_01" / "scripts" / "chapter_01.script.json"
    assert path.is_file()
    assert state.is_done("dialogue", 1, 1, "script")

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved == script
    segments = saved["segments"]
    assert [s["kind"] for s in segments] == [
        "narration", "dialogue", "narration", "dialogue",
        "narration", "dialogue", "narration", "dialogue", "narration",
    ]
    assert [s["speaker"] for s in segments] == [
        "narrator", "Old Fen", "narrator", "Mara",
        "narrator", "Mara", "narrator", "Old Fen", "narrator",
    ]
    assert segments[5]["text"] == "Quick,"
    assert segments[7]["text"] == "before the tide turns."


def test_tag_speakers_resume_guard_makes_zero_llm_calls(tmp_path):
    state = make_state(tmp_path)
    saved = {
        "segments": [
            {"speaker": "Mara", "text": "Saved line.", "kind": "dialogue", "scene_break": False}
        ]
    }
    write_json(state.step_path("dialogue", 1, 1, "script"), saved)
    state.mark_done("dialogue", 1, 1, "script")
    llm = Mock()

    result = tag_speakers(CHAPTER_TEXT, bible_characters(), llm, 1, 1, state)

    assert result == saved
    llm.complete_json.assert_not_called()
    llm.complete.assert_not_called()


def test_tag_speakers_scene_break_heuristic(tmp_path):
    state = make_state(tmp_path)
    llm = Mock()
    llm.complete_json.return_value = {"1": "Mara", "2": "Old Fen"}

    script = tag_speakers(SCENE_BREAK_TEXT, bible_characters(), llm, 1, 1, state)
    flags = [s["scene_break"] for s in script["segments"]]

    # First segment always True; the long narration beat (>= 25 words) after
    # dialogue is True; the short narration beats and dialogue lines are not.
    assert flags == [True, False, True, False, False]

    # The threshold is a parameter: with scene_break_words=5 the short
    # closing narration (6 words) is also flagged.
    llm2 = Mock()
    llm2.complete_json.return_value = {"1": "Mara", "2": "Old Fen"}
    script2 = tag_speakers(
        SCENE_BREAK_TEXT, bible_characters(), llm2, 1, 2, state, scene_break_words=5
    )
    assert [s["scene_break"] for s in script2["segments"]] == [
        True, False, True, False, True,
    ]


# --- T-VF-008 tests ---


def test_split_quotes_unterminated_quote_falls_back_to_narration():
    """An opening double quote with no closer: the remainder stays narration."""
    text = 'Mara opened the door. "She stepped into the dark and never came back.'
    segments = split_quotes(text)

    # No dialogue segment is produced for the unclosed quote; the whole
    # remainder (quote character included) is a single narration segment.
    assert [s["kind"] for s in segments] == ["narration"]
    assert len(segments) == 1
    assert segments[0]["text"] == text
    assert '"' in segments[0]["text"]


# --- T-VF-009 tests ---


def test_tag_speakers_no_named_characters_raises(tmp_path):
    """Empty/unnamed bible_characters raises before any LLM call."""
    state = make_state(tmp_path)
    llm = Mock()

    with pytest.raises(
        ValueError, match="bible_characters must contain at least one named character"
    ):
        tag_speakers(CHAPTER_TEXT, [], llm, 1, 1, state)

    # The raise happens before split_quotes/complete_json: no LLM traffic.
    llm.complete_json.assert_not_called()
    llm.complete.assert_not_called()
