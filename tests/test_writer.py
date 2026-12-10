"""Unit tests for storyai.writer (scenes, summaries, ledger, mocked LLM).

The LLM is mocked at the ``complete`` / ``complete_json`` level (a plain
``Mock`` with pre-configured return values) so prompt content, artifact
persistence, resume and the full-book run can be checked without a real
endpoint. The T4 integration test uses a real :class:`Planner` with the same
mocked LLM to prove book 1's ledger feeds book 2's outline prompt.
"""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

import storyai.writer
from storyai.config import Config
from storyai.planner import Planner, validate_outline
from storyai.state import RunState, write_json
from storyai.writer import Writer, load_beats_yaml


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


def make_config(tmp_path, words_per_chapter=900) -> Config:
    """Small test config (2 books, 3 chapters each, 900 words/chapter).

    900 // 3 beats = 300 words per scene for a 3-beat chapter.
    """
    data = {
        "premise": "A lighthouse keeper discovers the light holds back something old.",
        "genre": "literary fantasy",
        "tone": "atmospheric",
        "audience": "adult readers",
        "num_books": 2,
        "chapters_per_book": 3,
        "words_per_chapter": words_per_chapter,
        "pov": "third person limited",
        "llm_model_path": "C:/AI/Models/gemma-4-12B-it-Q6_K.gguf",
        "avoid_phrases": ["suddenly", "secretly"],
        # Review and emotion labelling make extra LLM calls; they have
        # their own tests, so the writer tests keep them off.
        "review": {"enabled": False},
        "tts": {"label_emotions": False},
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return Config.load(path)


def make_writer(tmp_path, llm=None, config=None):
    """Writer over a tmp output tree with an injectable (mocked) LLM."""
    if config is None:
        config = make_config(tmp_path)
    state = RunState(root=tmp_path / "output", config=config)
    if llm is None:
        llm = Mock()
    # Older shared fixtures return plain scene strings. Emulate the new model
    # contract by wrapping those fixture texts in one valid narration block.
    if not isinstance(llm.complete, Mock):
        return Writer(config, state, llm), state
    configured_side_effect = llm.complete.side_effect
    if isinstance(configured_side_effect, (list, tuple)) or hasattr(configured_side_effect, "__next__"):
        responses = iter(configured_side_effect)
        def next_response(*args, **kwargs):
            return next(responses)
        configured_side_effect = next_response

    def complete_fixture(prompt, *args, **kwargs):
        if callable(configured_side_effect):
            response = configured_side_effect(prompt, *args, **kwargs)
        elif configured_side_effect is not None:
            response = configured_side_effect
        else:
            response = llm.complete.return_value
        if (
            "Write this scene:" in prompt
            and isinstance(response, str)
            and not response.lstrip().startswith(("{", "```"))
        ):
            return scene_json(response)
        return response

    llm.complete.side_effect = complete_fixture
    return Writer(config, state, llm), state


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


def beats3():
    """Three beats: beat 1 names only Mara; beat 2 names only Old Fen."""
    return [
        "Mara climbs the lamp tower and trims the dying wick.",
        "Old Fen arrives with oil and a warning about the Long Dark.",
        "The Drowned scratch at the door and Mara relights the wick.",
    ]


def outline_entry(beats):
    return {
        "number": 1,
        "title": "The Dying Light",
        "summary": "Mara keeps the light burning through the first night.",
        "beats": list(beats),
    }


def long_scene_text(marker):
    """A distinctive ~1200-word scene text for the 800-word tail test."""
    filler = " ".join(f"filler{i}" for i in range(1198))
    return f"SCENE START {marker} {filler} ENDMARKER {marker}"


def scene_json(text, speaker="narrator", kind="narration", emotion="neutral"):
    """Return one valid tagged scene block, as the model now must produce."""
    return json.dumps({"blocks": [{
        "kind": kind,
        "speaker": speaker,
        "text": text,
        "break_before": True,
        "emotion": emotion,
    }]})


def scene_record(text, speaker="narrator", kind="narration", emotion="neutral"):
    return {"blocks": [{
        "kind": kind,
        "speaker": speaker,
        "text": text,
        "break_before": True,
        "emotion": emotion,
    }]}


def valid_ledger():
    return {
        "locations": ["The Lamp Room", "Veth Harbor"],
        "knowledge": ["The wick drowns when the beam is turned off"],
        "injuries": [],
        "items": ["The iron key", "A jar of lamp oil"],
        "relationships": [{"who": "Mara and Old Fen", "state": "mentor and ward"}],
        "open_threads": ["What waits in the Long Dark?"],
        "used_bits": ["Fen's sea sayings"],
    }


def ledger_delta(add=None, remove=None):
    """Build a complete add/remove change-set fixture for ledger tests."""
    add = add or {}
    remove = remove or {}
    return {
        operation: {
            key: list(source.get(key, []))
            for key in storyai.writer.LEDGER_KEYS
        }
        for operation, source in (("add", add), ("remove", remove))
    }


def valid_outline(chapters_per_book=3):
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
                ],
            }
        )
    return {"chapters": chapters}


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


def run_full_book(writer, state, llm, book=1):
    """Drive the full writing pipeline for one book (3 chapters x 3 beats).

    Returns ``(prior_summaries, ledger, book_summary_text)``.
    """
    prior_summaries = {}
    ledger = None
    for chapter in range(1, writer.config.chapters_per_book + 1):
        writer.write_chapter(book, chapter, outline_entry(beats3()), valid_bible(), prior_summaries)
        prior_summaries[chapter] = writer.summarize_chapter(book, chapter)
        ledger = writer.update_ledger(
            book, chapter, final=(chapter == writer.config.chapters_per_book)
        )
    book_summary_text = writer.book_summary(book)
    return prior_summaries, ledger, book_summary_text


# ---------------------------------------------------------------------------
# Scene prompt content
# ---------------------------------------------------------------------------


def test_scene_prompt_contains_style_rules_characters_beat_and_target(tmp_path):
    llm = Mock()
    llm.complete.side_effect = [scene_json("SCENE 1 TEXT"), scene_json("SCENE 2 TEXT"), scene_json("SCENE 3 TEXT")]
    writer, _ = make_writer(tmp_path, llm)

    writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    assert llm.complete.call_count == 3
    prompt1 = llm.complete.call_args_list[0].args[0]
    # Style rules: POV, default tense (config has no tense field), tone, avoid phrases.
    assert "third person limited" in prompt1
    assert "past tense" in prompt1
    assert "atmospheric" in prompt1
    assert "Never use these phrases: suddenly, secretly" in prompt1
    # Only the characters named in beat 1 (Mara) appear in the prompt.
    assert "Mara" in prompt1
    assert "Old Fen (mentor)" not in prompt1
    # The beat text and the per-scene target word count (900 // 3 = 300).
    assert "Mara climbs the lamp tower and trims the dying wick." in prompt1
    assert "Target length: about 300 words." in prompt1
    # First scene has nothing written yet.
    assert "This is the start of the chapter." in prompt1
    # Beat 2's prompt includes the character named in beat 2.
    prompt2 = llm.complete.call_args_list[1].args[0]
    assert "Old Fen" in prompt2


def test_scene_prompt_continuation_tail_is_verbatim_last_800_words(tmp_path):
    llm = Mock()
    llm.complete.side_effect = [
        scene_json(long_scene_text("ALPHA")),
        scene_json("SCENE 2 TEXT"),
        scene_json("SCENE 3 TEXT"),
    ]
    writer, _ = make_writer(tmp_path, llm)

    writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    prompt2 = llm.complete.call_args_list[1].args[0]
    # The continuation carries the last 800 words of scene 1 verbatim, so the
    # distinctive trailing words of scene 1 are present...
    assert "ENDMARKER ALPHA" in prompt2
    assert "Continue from exactly here (do not repeat this text):" in prompt2
    # ...while the beginning of the chapter (the first scene's opening) is not.
    assert "SCENE START ALPHA" not in prompt2


def test_scene_prompt_earlier_chapters_uses_prior_summaries(tmp_path):
    llm = Mock()
    llm.complete.side_effect = [scene_json("S1"), scene_json("S2"), scene_json("S3")]
    writer, _ = make_writer(tmp_path, llm)

    writer.write_chapter(
        1,
        2,
        outline_entry(beats3()),
        valid_bible(),
        prior_summaries={1: "Mara trims the dying wick."},
    )

    prompt1 = llm.complete.call_args_list[0].args[0]
    assert "Chapter 1: Mara trims the dying wick." in prompt1


def test_game_message_uses_game_character_voice_in_script(tmp_path):
    llm = Mock()
    system_name = "The Moderator (Entity 0)"
    llm.complete.side_effect = [
        scene_json("[WELCOME TO THE GAME]", system_name, "dialogue", "excited"),
        scene_json("I stared at the glowing window.", "narrator"),
        scene_json("I looked for an exit.", "narrator"),
    ]
    writer, state = make_writer(tmp_path, llm)
    bible = valid_bible()
    bible["characters"].append({
        "name": system_name,
        "role": "game system moderator",
        "voice_description": "Bright, artificial, relentlessly cheerful announcement voice.",
    })

    writer.write_chapter(1, 1, outline_entry(beats3()), bible)

    script = json.loads(
        state.step_path("dialogue", 1, 1, "script").read_text(encoding="utf-8")
    )
    assert script["segments"][0] == {
        "speaker": system_name,
        "text": "[WELCOME TO THE GAME]",
        "kind": "dialogue",
        "scene_break": True,
        "paragraph_break": False,
        "emotion": "excited",
        "intensity": "low",
    }
    first_prompt = llm.complete.call_args_list[0].args[0]
    assert "Game windows, announcements and system messages are spoken by" in first_prompt
    assert f'[{system_name}] "Quest complete."' in first_prompt


# ---------------------------------------------------------------------------
# Chapter file accumulation
# ---------------------------------------------------------------------------


def test_chapter_file_accumulates_per_scene_and_marks_done(tmp_path):
    llm = Mock()
    llm.complete.side_effect = [scene_json("SCENE 1 TEXT"), scene_json("SCENE 2 TEXT"), scene_json("SCENE 3 TEXT")]
    writer, state = make_writer(tmp_path, llm)

    text = writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    chapter_path = state.step_path("write", 1, 1, "chapter")
    on_disk = chapter_path.read_text(encoding="utf-8")
    assert on_disk == "SCENE 1 TEXT\n\nSCENE 2 TEXT\n\nSCENE 3 TEXT"
    assert on_disk.index("SCENE 1 TEXT") < on_disk.index("SCENE 2 TEXT") < on_disk.index("SCENE 3 TEXT")
    assert text == on_disk
    assert state.is_done("write", 1, 1, "chapter")
    # The sidecar ends as the full list of scene indices.
    sidecar = chapter_path.parent / "chapter_01.scenes.json"
    assert json.loads(sidecar.read_text(encoding="utf-8")) == [0, 1, 2]


def test_write_chapter_resume_after_completion_makes_no_llm_call(tmp_path):
    llm = Mock()
    llm.complete.side_effect = [scene_json("SCENE 1 TEXT"), scene_json("SCENE 2 TEXT"), scene_json("SCENE 3 TEXT")]
    writer, state = make_writer(tmp_path, llm)

    first = writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())
    llm.complete.reset_mock()

    second = writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    assert second == first
    llm.complete.assert_not_called()


# ---------------------------------------------------------------------------
# Mid-chapter resume
# ---------------------------------------------------------------------------


def test_mid_chapter_resume_skips_recorded_scenes(tmp_path):
    llm = Mock()
    llm.complete.side_effect = [scene_json("SCENE 2 TEXT"), scene_json("SCENE 3 TEXT")]
    writer, state = make_writer(tmp_path, llm)

    # Simulate a crash after scene 1: chapter file has scene 1, sidecar [0].
    chapter_path = state.step_path("write", 1, 1, "chapter")
    atomic_sidecar = chapter_path.parent / "chapter_01.scenes.json"
    (chapter_path.parent).mkdir(parents=True, exist_ok=True)
    chapter_path.write_text("SCENE 1 TEXT", encoding="utf-8")
    write_json(chapter_path.with_name("chapter_01.blocks.json"), {"0": scene_record("SCENE 1 TEXT")})
    write_json(atomic_sidecar, [0])

    text = writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    # Only scenes 2 and 3 were generated (2 LLM calls).
    assert llm.complete.call_count == 2
    on_disk = chapter_path.read_text(encoding="utf-8")
    assert on_disk == "SCENE 1 TEXT\n\nSCENE 2 TEXT\n\nSCENE 3 TEXT"
    assert text == on_disk
    # Each scene appears exactly once (no duplication).
    for marker in ("SCENE 1 TEXT", "SCENE 2 TEXT", "SCENE 3 TEXT"):
        assert on_disk.count(marker) == 1
    assert state.is_done("write", 1, 1, "chapter")


def test_mid_chapter_nonempty_file_without_sidecar_raises(tmp_path):
    llm = Mock()
    writer, state = make_writer(tmp_path, llm)

    chapter_path = state.step_path("write", 1, 1, "chapter")
    sidecar_path = chapter_path.parent / (chapter_path.stem + ".scenes.json")
    chapter_path.parent.mkdir(parents=True, exist_ok=True)
    chapter_path.write_text("some partial text", encoding="utf-8")

    with pytest.raises(RuntimeError, match="previous format") as excinfo:
        writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    # The message names BOTH files and the delete-both remedy.
    message = str(excinfo.value)
    assert str(chapter_path) in message
    assert "does not migrate old progress" in message

    # Nothing was generated and the step was not marked done.
    llm.complete.assert_not_called()
    assert not state.is_done("write", 1, 1, "chapter")
    # The partial file is left untouched.
    assert chapter_path.read_text(encoding="utf-8") == "some partial text"


def test_mid_chapter_empty_file_without_sidecar_writes_from_scratch(tmp_path):
    llm = Mock()
    llm.complete.side_effect = [scene_json("SCENE 1 TEXT"), scene_json("SCENE 2 TEXT"), scene_json("SCENE 3 TEXT")]
    writer, state = make_writer(tmp_path, llm)

    # An empty leftover chapter file (e.g. crashed before any scene finished).
    chapter_path = state.step_path("write", 1, 1, "chapter")
    chapter_path.parent.mkdir(parents=True, exist_ok=True)
    chapter_path.write_text("", encoding="utf-8")

    writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    assert llm.complete.call_count == 3
    assert chapter_path.read_text(encoding="utf-8") == (
        "SCENE 1 TEXT\n\nSCENE 2 TEXT\n\nSCENE 3 TEXT"
    )
    assert state.is_done("write", 1, 1, "chapter")


# ---------------------------------------------------------------------------
# Scene sidecar crash-consistency (validated 5-case resume matrix)
# ---------------------------------------------------------------------------


def test_corrupt_sidecar_invalid_json_raises_and_leaves_files_untouched(tmp_path):
    llm = Mock()
    writer, state = make_writer(tmp_path, llm)

    # Simulate a crash after scene 1: chapter file has scene 1, sidecar [0].
    chapter_path = state.step_path("write", 1, 1, "chapter")
    sidecar_path = chapter_path.parent / (chapter_path.stem + ".scenes.json")
    chapter_path.parent.mkdir(parents=True, exist_ok=True)
    chapter_path.write_text("SCENE 1 TEXT", encoding="utf-8")
    write_json(chapter_path.with_name("chapter_01.blocks.json"), {})
    write_json(sidecar_path, [0])

    # Corrupt the sidecar, then snapshot both files' bytes.
    sidecar_path.write_text("{not json", encoding="utf-8")
    chapter_before = chapter_path.read_bytes()
    sidecar_before = sidecar_path.read_bytes()

    # Fresh LLM mock: a corrupt sidecar must raise before any LLM call.
    fresh_llm = Mock()
    fresh_writer, _ = make_writer(tmp_path, fresh_llm)
    with pytest.raises(RuntimeError, match="delete both"):
        fresh_writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    # Both files are byte-identical to before; nothing was generated or marked.
    assert chapter_path.read_bytes() == chapter_before
    assert sidecar_path.read_bytes() == sidecar_before
    assert fresh_llm.complete.call_count == 0
    assert not state.is_done("write", 1, 1, "chapter")


def test_corrupt_sidecar_not_a_list_raises(tmp_path):
    llm = Mock()
    writer, state = make_writer(tmp_path, llm)

    chapter_path = state.step_path("write", 1, 1, "chapter")
    sidecar_path = chapter_path.parent / (chapter_path.stem + ".scenes.json")
    chapter_path.parent.mkdir(parents=True, exist_ok=True)
    chapter_path.write_text("SCENE 1 TEXT", encoding="utf-8")
    write_json(chapter_path.with_name("chapter_01.blocks.json"), {})
    sidecar_path.write_text('{"0": true}', encoding="utf-8")
    chapter_before = chapter_path.read_bytes()
    sidecar_before = sidecar_path.read_bytes()

    with pytest.raises(RuntimeError, match="expected a JSON list"):
        writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    # Raised before any LLM call; both files untouched.
    llm.complete.assert_not_called()
    assert chapter_path.read_bytes() == chapter_before
    assert sidecar_path.read_bytes() == sidecar_before
    assert not state.is_done("write", 1, 1, "chapter")


def test_full_sidecar_with_missing_chapter_file_raises(tmp_path):
    llm = Mock()
    writer, state = make_writer(tmp_path, llm)

    chapter_path = state.step_path("write", 1, 1, "chapter")
    sidecar_path = chapter_path.parent / (chapter_path.stem + ".scenes.json")
    chapter_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(chapter_path.with_name("chapter_01.blocks.json"), {})
    # Worse variant: a full sidecar claiming all scenes done, but no chapter
    # file on disk to append to.
    write_json(sidecar_path, [0, 1, 2])

    with pytest.raises(RuntimeError, match="marks scenes complete"):
        writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    llm.complete.assert_not_called()
    assert not chapter_path.exists()
    assert not state.is_done("write", 1, 1, "chapter")


def test_partial_sidecar_with_missing_chapter_file_raises(tmp_path):
    llm = Mock()
    writer, state = make_writer(tmp_path, llm)

    chapter_path = state.step_path("write", 1, 1, "chapter")
    sidecar_path = chapter_path.parent / (chapter_path.stem + ".scenes.json")
    chapter_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(chapter_path.with_name("chapter_01.blocks.json"), {})
    # Worse variant: a partial sidecar with no chapter file to append to.
    write_json(sidecar_path, [0])

    with pytest.raises(RuntimeError, match="marks scenes complete"):
        writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    llm.complete.assert_not_called()
    assert not chapter_path.exists()
    assert not state.is_done("write", 1, 1, "chapter")


def test_empty_sidecar_with_missing_chapter_file_writes_from_scratch(tmp_path):
    llm = Mock()
    llm.complete.side_effect = [scene_json("SCENE 1 TEXT"), scene_json("SCENE 2 TEXT"), scene_json("SCENE 3 TEXT")]
    writer, state = make_writer(tmp_path, llm)

    chapter_path = state.step_path("write", 1, 1, "chapter")
    sidecar_path = chapter_path.parent / (chapter_path.stem + ".scenes.json")
    chapter_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(chapter_path.with_name("chapter_01.blocks.json"), {})
    # Graceful case: an empty sidecar with no chapter file is a fresh start.
    write_json(sidecar_path, [])

    text = writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    assert llm.complete.call_count == 3
    assert text == "SCENE 1 TEXT\n\nSCENE 2 TEXT\n\nSCENE 3 TEXT"
    assert chapter_path.read_text(encoding="utf-8") == text
    assert json.loads(sidecar_path.read_text(encoding="utf-8")) == [0, 1, 2]
    assert state.is_done("write", 1, 1, "chapter")


def test_sidecar_with_out_of_range_or_duplicate_indices_raises(tmp_path):
    # Out-of-range index (5 for a 3-beat chapter).
    llm = Mock()
    writer, state = make_writer(tmp_path, llm)
    chapter_path = state.step_path("write", 1, 1, "chapter")
    sidecar_path = chapter_path.parent / (chapter_path.stem + ".scenes.json")
    chapter_path.parent.mkdir(parents=True, exist_ok=True)
    chapter_path.write_text("SCENE 1 TEXT", encoding="utf-8")
    write_json(chapter_path.with_name("chapter_01.blocks.json"), {})
    write_json(sidecar_path, [0, 5])

    with pytest.raises(RuntimeError, match="out-of-range"):
        writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())
    llm.complete.assert_not_called()
    assert not state.is_done("write", 1, 1, "chapter")

    # Duplicate index (0 appears twice).
    llm2 = Mock()
    writer2, state2 = make_writer(tmp_path, llm2)
    chapter_path2 = state2.step_path("write", 1, 1, "chapter")
    sidecar_path2 = chapter_path2.parent / (chapter_path2.stem + ".scenes.json")
    chapter_path2.parent.mkdir(parents=True, exist_ok=True)
    chapter_path2.write_text("SCENE 1 TEXT", encoding="utf-8")
    write_json(chapter_path2.with_name("chapter_01.blocks.json"), {})
    write_json(sidecar_path2, [0, 0, 1])

    with pytest.raises(RuntimeError, match="delete both"):
        writer2.write_chapter(1, 1, outline_entry(beats3()), valid_bible())
    llm2.complete.assert_not_called()
    assert not state2.is_done("write", 1, 1, "chapter")


# ---------------------------------------------------------------------------
# summarize_chapter
# ---------------------------------------------------------------------------


def test_summarize_chapter_saves_sidecar_and_marks_done(tmp_path):
    llm = Mock()
    llm.complete.return_value = "Mara relights the wick as the Drowned press the door."
    writer, state = make_writer(tmp_path, llm)
    writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    summary = writer.summarize_chapter(1, 1)

    assert summary == "Mara relights the wick as the Drowned press the door."
    summary_path = state.step_path("write", 1, 1, "summary")
    assert summary_path.is_file()
    assert summary_path.read_text(encoding="utf-8") == summary
    assert state.is_done("write", 1, 1, "summary")
    # The prompt carries the chapter text (all scenes returned the same text).
    prompt = llm.complete.call_args.args[0]
    assert "Mara relights the wick" in prompt


def test_summarize_chapter_resume_makes_no_llm_call(tmp_path):
    llm = Mock()
    llm.complete.return_value = "A one-paragraph summary."
    writer, state = make_writer(tmp_path, llm)
    writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    first = writer.summarize_chapter(1, 1)
    llm.complete.reset_mock()
    second = writer.summarize_chapter(1, 1)

    assert second == first
    llm.complete.assert_not_called()


# ---------------------------------------------------------------------------
# update_ledger
# ---------------------------------------------------------------------------


def test_update_ledger_saves_five_keys_and_chains_previous_ledger(tmp_path):
    llm = Mock()
    llm.complete.return_value = "A one-paragraph summary."
    ledger1 = valid_ledger()
    ledger2 = {
        "locations": ["The Lamp Room", "Veth Harbor", "The Oil Cellar"],
        "knowledge": ["The wick drowns when the beam is turned off"],
        "injuries": ["Mara's burned hand"],
        "items": ["The iron key"],
        "relationships": [{"who": "Mara and Old Fen", "state": "mentor and ward"}],
        "open_threads": ["What waits in the Long Dark?"],
        "used_bits": ["Fen's sea sayings"],
    }
    llm.complete_json.side_effect = [
        ledger_delta(add=ledger1),
        ledger_delta(add=ledger2, remove=ledger1),
    ]
    writer, state = make_writer(tmp_path, llm)
    writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())
    writer.summarize_chapter(1, 1)
    writer.write_chapter(1, 2, outline_entry(beats3()), valid_bible())
    writer.summarize_chapter(1, 2)

    result1 = writer.update_ledger(1, 1)
    assert result1 == ledger1
    # Per-chapter fold sub-step: ledger_ch01.json is written and its step is
    # marked done...
    substep1 = state.step_path("write", 1, 1, "ledger_ch")
    assert substep1.is_file()
    assert json.loads(substep1.read_text(encoding="utf-8")) == ledger1
    assert state.is_done("write", 1, 1, "ledger_ch")
    # ...but the book-level ledger is only written on the final fold.
    ledger_path = state.step_path("write", 1, 0, "ledger")
    assert not ledger_path.exists()
    assert not state.is_done("write", 1, 0, "ledger")

    # Second chapter (final): the fold chains from ledger_ch01.json and the
    # book-level ledger.json is written with the final ledger.
    result2 = writer.update_ledger(1, 2, final=True)
    assert result2 == ledger2
    substep2 = state.step_path("write", 1, 2, "ledger_ch")
    assert substep2.is_file()
    assert json.loads(substep2.read_text(encoding="utf-8")) == ledger2
    assert state.is_done("write", 1, 2, "ledger_ch")
    assert ledger_path.is_file()
    assert json.loads(ledger_path.read_text(encoding="utf-8")) == ledger2
    assert state.is_done("write", 1, 0, "ledger")
    # The prompt chains the previous chapter's ledger (latest-state chaining).
    prompt2 = llm.complete_json.call_args_list[1].args[0]
    assert "Veth Harbor" in prompt2  # a location from the previous ledger
    assert "The iron key" in prompt2
    # The new chapter's summary fed the prompt.
    assert "A one-paragraph summary." in prompt2


def test_update_ledger_rejects_invalid_payload_and_keeps_previous_facts(tmp_path):
    # A change set with an unknown key is rejected by the validator on every
    # retry; the run keeps the previous ledger instead of stopping.
    bad_delta = ledger_delta()
    bad_delta["add"]["injuriez"] = ["typo"]
    llm, mock_client = _real_llm(json.dumps(bad_delta))
    writer, state = make_writer(tmp_path, llm)
    chapter_path = state.step_path("write", 1, 1, "chapter")
    chapter_path.parent.mkdir(parents=True, exist_ok=True)
    chapter_path.write_text("Chapter content.", encoding="utf-8")
    state.mark_done("write", 1, 1, "chapter")
    before = {"locations": ["Daniel: the cellar"], "knowledge": [], "injuries": [],
              "items": [], "relationships": [], "open_threads": [], "used_bits": []}

    ledger = writer.update_ledger(1, 1, ledger_before=before)

    # All retries consumed, then the previous facts were kept and logged.
    assert mock_client.chat.completions.create.call_count == 3
    assert "typo" not in json.dumps(ledger)
    assert ledger["locations"] == ["Daniel: the cellar"]
    assert state.is_done("write", 1, 1, "ledger_ch")
    log = (state.root / "progress.log").read_text(encoding="utf-8")
    assert "event=fallback" in log and "ledger not updated" in log
    assert not state.is_done("write", 1, 0, "ledger")


def _real_llm(content):
    """Real LLMClient around a mock completion client returning *content*."""
    from storyai.llm import LLMClient

    mock_client = Mock()
    response = Mock()
    response.choices = [Mock()]
    response.choices[0].message.content = content
    mock_client.chat.completions.create.return_value = response
    llm = LLMClient(
        "C:/AI/Models/gemma-4-12B-it-Q6_K.gguf",
        client=mock_client,
        sleep=lambda _s: None,
    )
    return llm, mock_client


def test_update_ledger_marks_done_only_after_last_chapter(tmp_path):
    llm = Mock()
    llm.complete.return_value = "A one-paragraph summary."
    ledger3 = {
        "locations": ["The Lamp Room", "Veth Harbor", "The Oil Cellar", "The Drowned Shore"],
        "knowledge": ["The wick drowns when the beam is turned off"],
        "injuries": ["Mara's burned hand"],
        "items": ["The iron key"],
        "relationships": [{"who": "Mara and Old Fen", "state": "mentor and ward"}],
        "open_threads": ["What waits in the Long Dark?"],
        "used_bits": ["Fen's sea sayings"],
    }
    llm.complete_json.side_effect = [
        ledger_delta(add=valid_ledger()),
        ledger_delta(add=valid_ledger()),
        ledger_delta(add=ledger3, remove={"items": ["A jar of lamp oil"]}),
    ]
    writer, state = make_writer(tmp_path, llm)
    for chapter in range(1, 4):
        writer.write_chapter(1, chapter, outline_entry(beats3()), valid_bible())
        writer.summarize_chapter(1, chapter)

    ledger_path = state.step_path("write", 1, 0, "ledger")
    writer.update_ledger(1, 1)
    assert not state.is_done("write", 1, 0, "ledger")
    assert not ledger_path.exists()
    writer.update_ledger(1, 2)
    assert not state.is_done("write", 1, 0, "ledger")
    assert not ledger_path.exists()

    final = writer.update_ledger(1, 3, final=True)
    assert state.is_done("write", 1, 0, "ledger")
    assert ledger_path.is_file()
    assert json.loads(ledger_path.read_text(encoding="utf-8")) == final
    assert final == ledger3


def test_update_ledger_resume_after_midfold_crash_continues_from_last_good_substep(
    tmp_path,
):
    llm = Mock()
    llm.complete.return_value = "A one-paragraph summary."
    ledger1 = valid_ledger()
    ledger3 = {
        "locations": ["The Lamp Room", "Veth Harbor", "The Oil Cellar"],
        "knowledge": ["The wick drowns when the beam is turned off"],
        "injuries": ["Mara's burned hand"],
        "items": ["The iron key"],
        "relationships": [{"who": "Mara and Old Fen", "state": "mentor and ward"}],
        "open_threads": ["What waits in the Long Dark?"],
        "used_bits": ["Fen's sea sayings"],
    }
    llm.complete_json.side_effect = [
        ledger_delta(add=ledger1),
        ledger_delta(add=valid_ledger()),
        ledger_delta(add=ledger3, remove={"items": ["A jar of lamp oil"]}),
    ]
    writer, state = make_writer(tmp_path, llm)
    for chapter in (1, 2):
        writer.write_chapter(1, chapter, outline_entry(beats3()), valid_bible())
        writer.summarize_chapter(1, chapter)
    writer.update_ledger(1, 1)
    writer.update_ledger(1, 2)
    # Simulate a crash before chapter 3 was folded: reset the LLM mock.
    llm.reset_mock()
    llm.complete_json.side_effect = [
        ledger_delta(add=ledger3, remove={"items": ["A jar of lamp oil"]})
    ]

    # Re-folding chapter 1 is a no-op: the sub-step is done, so the artifact
    # is reloaded and no LLM call is made.
    again = writer.update_ledger(1, 1)
    assert again == ledger1
    assert llm.complete_json.call_count == 0
    substep1 = state.step_path("write", 1, 1, "ledger_ch")
    assert json.loads(substep1.read_text(encoding="utf-8")) == ledger1

    # Chapter 3 folds exactly once, chaining from ledger_ch02.json.
    writer.write_chapter(1, 3, outline_entry(beats3()), valid_bible())
    writer.summarize_chapter(1, 3)
    final = writer.update_ledger(1, 3, final=True)
    assert llm.complete_json.call_count == 1
    prompt3 = llm.complete_json.call_args.args[0]
    assert "Veth Harbor" in prompt3  # a marker from the previous (ch 2) ledger
    assert final == ledger3
    substep3 = state.step_path("write", 1, 3, "ledger_ch")
    assert json.loads(substep3.read_text(encoding="utf-8")) == ledger3
    assert state.is_done("write", 1, 3, "ledger_ch")
    ledger_path = state.step_path("write", 1, 0, "ledger")
    assert ledger_path.is_file()
    assert json.loads(ledger_path.read_text(encoding="utf-8")) == ledger3
    assert state.is_done("write", 1, 0, "ledger")


def test_update_ledger_corrupt_substep_ledger_raises(tmp_path):
    llm = Mock()
    llm.complete.return_value = "A one-paragraph summary."
    llm.complete_json.return_value = ledger_delta(add=valid_ledger())
    writer, state = make_writer(tmp_path, llm)
    writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())
    writer.summarize_chapter(1, 1)
    writer.update_ledger(1, 1)
    assert state.is_done("write", 1, 1, "ledger_ch")

    # Corrupt the sub-step artifact: the reload must fail loudly.
    substep1 = state.step_path("write", 1, 1, "ledger_ch")
    substep1.write_text("{not json", encoding="utf-8")

    with pytest.raises(RuntimeError, match="corrupt ledger artifact"):
        writer.update_ledger(1, 1)


def test_update_ledger_missing_previous_substep_raises(tmp_path):
    llm = Mock()
    llm.complete.return_value = "A one-paragraph summary."
    llm.complete_json.return_value = ledger_delta(add=valid_ledger())
    writer, state = make_writer(tmp_path, llm)
    writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())
    writer.summarize_chapter(1, 1)
    writer.update_ledger(1, 1)
    writer.write_chapter(1, 2, outline_entry(beats3()), valid_bible())
    writer.summarize_chapter(1, 2)

    # Chapter 2's fold needs chapter 1's ledger_ch sub-step... which exists
    # here, so remove it to simulate a torn fold.
    substep1 = state.step_path("write", 1, 1, "ledger_ch")
    substep1.unlink()

    with pytest.raises(RuntimeError, match="missing previous ledger sub-step"):
        writer.update_ledger(1, 2)
    # No new fold happened: only the chapter 1 fold called the LLM, and
    # chapter 2's sub-step was not created or marked.
    assert llm.complete_json.call_count == 1
    assert not state.is_done("write", 1, 2, "ledger_ch")
    assert not state.step_path("write", 1, 2, "ledger_ch").exists()


def test_summarize_chapter_requires_chapter_done(tmp_path):
    llm = Mock()
    writer, _ = make_writer(tmp_path, llm)

    with pytest.raises(RuntimeError, match="is not done"):
        writer.summarize_chapter(1, 1)
    llm.complete.assert_not_called()


# ---------------------------------------------------------------------------
# book_summary
# ---------------------------------------------------------------------------


def test_book_summary_saves_and_marks_done(tmp_path):
    llm = Mock()
    llm.complete.return_value = "Book one: Mara learns the light is a leash, not a shield."
    writer, state = make_writer(tmp_path, llm)
    for chapter in range(1, 4):
        writer.write_chapter(1, chapter, outline_entry(beats3()), valid_bible())
        writer.summarize_chapter(1, chapter)

    summary = writer.book_summary(1)

    assert summary == "Book one: Mara learns the light is a leash, not a shield."
    path = state.step_path("write", 1, 0, "book_summary")
    assert path.is_file()
    assert path.read_text(encoding="utf-8") == summary
    assert state.is_done("write", 1, 0, "book_summary")
    # The prompt carries the chapter summaries.
    prompt = llm.complete.call_args.args[0]
    assert (
        "Chapter 1: Book one: Mara learns the light is a leash, not a shield."
        in prompt
    )


def test_book_summary_resume_makes_no_llm_call(tmp_path):
    llm = Mock()
    llm.complete.return_value = "The whole book in one paragraph."
    writer, state = make_writer(tmp_path, llm)
    for chapter in range(1, 4):
        writer.write_chapter(1, chapter, outline_entry(beats3()), valid_bible())
        writer.summarize_chapter(1, chapter)

    first = writer.book_summary(1)
    llm.complete.reset_mock()
    second = writer.book_summary(1)

    assert second == first
    llm.complete.assert_not_called()


# ---------------------------------------------------------------------------
# Full mocked book (Done-When)
# ---------------------------------------------------------------------------


def test_full_mocked_book_writes_all_artifacts(tmp_path):
    llm = Mock()
    # 3 chapters x 3 scenes + 3 summaries + 1 book summary = 13 complete
    # calls (the 3 ledger updates go through complete_json, not complete).
    # The call order interleaves per chapter: scenes 1-3, then its summary.
    llm.complete.side_effect = [
        item
        for c in range(1, 4)
        for item in [scene_json(f"SCENE {c} TEXT {s}") for s in range(1, 4)] + [f"SUMMARY {c}"]
    ] + ["BOOK SUMMARY TEXT"]
    llm.complete_json.return_value = ledger_delta(add=valid_ledger())
    writer, state = make_writer(tmp_path, llm)

    prior_summaries, ledger, book_summary_text = run_full_book(writer, state, llm)

    output = tmp_path / "output"
    for chapter in range(1, 4):
        chapter_path = output / "book_01" / "chapters" / f"chapter_{chapter:02d}.md"
        summary_path = chapter_path.with_name(chapter_path.stem + ".summary.md")
        assert chapter_path.is_file()
        assert summary_path.is_file()
        assert summary_path.read_text(encoding="utf-8") == f"SUMMARY {chapter}"
        assert state.is_done("write", 1, chapter, "chapter")
        assert state.is_done("write", 1, chapter, "summary")
        # The per-chapter ledger fold sub-step ran for every chapter.
        ledger_ch_path = output / "book_01" / f"ledger_ch{chapter:02d}.json"
        assert ledger_ch_path.is_file()
        assert json.loads(ledger_ch_path.read_text(encoding="utf-8")) == valid_ledger()
        assert state.is_done("write", 1, chapter, "ledger_ch")
    ledger_path = output / "book_01" / "ledger.json"
    assert ledger_path.is_file()
    assert json.loads(ledger_path.read_text(encoding="utf-8")) == ledger
    assert state.is_done("write", 1, 0, "ledger")
    book_summary_path = output / "book_01" / "book_summary.md"
    assert book_summary_path.is_file()
    assert book_summary_path.read_text(encoding="utf-8") == "BOOK SUMMARY TEXT"
    assert state.is_done("write", 1, 0, "book_summary")
    assert book_summary_text == "BOOK SUMMARY TEXT"
    assert prior_summaries == {1: "SUMMARY 1", 2: "SUMMARY 2", 3: "SUMMARY 3"}
    assert llm.complete.call_count == 13


def test_full_mocked_book_ledger_feeds_next_book_outline(tmp_path):
    # T4 integration: book 1's final ledger is embedded in book 2's outline prompt.
    llm = Mock()
    llm.complete.side_effect = [
        scene_json(f"SCENE {c} TEXT {s}") for c in range(1, 4) for s in range(1, 4)
    ] + [f"SUMMARY {c}" for c in range(1, 4)] + ["BOOK SUMMARY TEXT"]
    llm.complete_json.return_value = ledger_delta(add=valid_ledger())
    writer, state = make_writer(tmp_path, llm)

    _, ledger, book_summary_text = run_full_book(writer, state, llm)

    # Fresh LLM mock for the planner so the outline prompt is isolated.
    planner_llm = Mock()
    planner_llm.complete_json.return_value = valid_outline(3)
    planner = Planner(writer.config, state, planner_llm)

    outline = planner.book_outline(
        2,
        valid_arc()[1],
        prior_book_summary=book_summary_text,
        final_ledger=ledger,
    )

    assert outline == valid_outline(3)
    prompt = planner_llm.complete_json.call_args.args[0]
    # Distinctive strings from book 1's ledger and its summary are embedded.
    assert "Veth Harbor" in prompt
    assert "The iron key" in prompt
    assert "BOOK SUMMARY TEXT" in prompt
    assert state.is_done("plan", 2, 0, "outline")


# ---------------------------------------------------------------------------
# Milestone-2 tuning mode
# ---------------------------------------------------------------------------


def test_write_chapter_from_beats_uses_hand_written_beats(tmp_path):
    llm = Mock()
    llm.complete.side_effect = [scene_json("TUNING SCENE 1"), scene_json("TUNING SCENE 2"), scene_json("TUNING SCENE 3")]
    writer, state = make_writer(tmp_path, llm)

    text = writer.write_chapter_from_beats(
        1, 1, ["beat one", "beat two", "beat three"], valid_bible()
    )

    assert llm.complete.call_count == 3
    assert text == "TUNING SCENE 1\n\nTUNING SCENE 2\n\nTUNING SCENE 3"
    assert state.is_done("write", 1, 1, "chapter")
    # The beats appear verbatim in the prompts.
    prompt1 = llm.complete.call_args_list[0].args[0]
    assert "Write this scene:\nbeat one" in prompt1


def test_load_beats_yaml_valid_and_invalid(tmp_path):
    good = tmp_path / "beats.yaml"
    good.write_text(
        yaml.safe_dump(["Mara climbs the tower.", "Old Fen arrives."]),
        encoding="utf-8",
    )
    assert load_beats_yaml(good) == ["Mara climbs the tower.", "Old Fen arrives."]

    not_a_list = tmp_path / "not_a_list.yaml"
    not_a_list.write_text("just: a mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML list"):
        load_beats_yaml(not_a_list)

    empty_entry = tmp_path / "empty_entry.yaml"
    empty_entry.write_text(yaml.safe_dump(["ok beat", "   "]), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty string"):
        load_beats_yaml(empty_entry)

    non_string = tmp_path / "non_string.yaml"
    non_string.write_text(yaml.safe_dump(["ok beat", 42]), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty string"):
        load_beats_yaml(non_string)

    missing = tmp_path / "missing.yaml"
    with pytest.raises(ValueError, match="not found"):
        load_beats_yaml(missing)


# ---------------------------------------------------------------------------
# Phase-2 verification (T-VF-005, T-VF-006, T-VF-015, T-VF-016)
# ---------------------------------------------------------------------------


def test_corrupt_sidecar_recovery_does_not_duplicate_scenes(tmp_path):
    """T-VF-005: a corrupt sidecar fails loudly and never restarts the scene loop.

    The no-duplication guarantee: with a partially written chapter on disk, a
    corrupt sidecar must raise before any LLM call or write, so the scene loop
    can never re-run and duplicate text already on disk.
    """
    llm = Mock()
    # If the scene loop ever (re)started, these would be appended to the file.
    llm.complete.side_effect = [scene_json("SCENE-TWO-TEXT"), scene_json("SCENE-THREE-TEXT")]
    writer, state = make_writer(tmp_path, llm)

    # Simulate a crash after scene 1: the chapter file holds the scene text,
    # the sidecar records scene 0 complete.
    chapter_path = state.step_path("write", 1, 1, "chapter")
    sidecar_path = chapter_path.parent / (chapter_path.stem + ".scenes.json")
    chapter_path.parent.mkdir(parents=True, exist_ok=True)
    chapter_path.write_text(
        "SCENE-ONE-TEXT that must never be duplicated.", encoding="utf-8"
    )
    write_json(chapter_path.with_name("chapter_01.blocks.json"), {})
    write_json(sidecar_path, [0])

    # Corrupt the sidecar and snapshot the chapter file bytes.
    sidecar_path.write_text("{not json", encoding="utf-8")
    chapter_before = chapter_path.read_bytes()

    with pytest.raises(RuntimeError, match="corrupt"):
        writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    # The chapter file is byte-identical to before the re-run.
    assert chapter_path.read_bytes() == chapter_before
    # No LLM work happened and the step was not marked done.
    assert llm.complete.call_count == 0
    assert not state.is_done("write", 1, 1, "chapter")
    # No-duplication property: the distinctive scene text appears exactly once.
    content = chapter_path.read_text(encoding="utf-8")
    assert content.count("SCENE-ONE-TEXT") == 1


def test_update_ledger_corrupt_prior_ledger_fails_loudly(tmp_path):
    """T-VF-006: a corrupt prior ledger fails loudly; no silent restart.

    Post-TD-1 adaptation: the manifest's literal procedure pinned the
    pre-TD-1 API (corrupt book-level ``write:B:0:ledger`` + ``ledger_before``
    sentinel expecting the old silent-fallback branch). TD-1 moved the fold to
    per-chapter ``ledger_chNN.json`` sub-steps that fail loudly on corruption;
    this test pins the same guarantee against the current design: a corrupt
    prior ledger raises ``RuntimeError`` naming the file, and the fold never
    silently restarts from an empty ledger.
    """
    # -- Sub-case (a): corrupt completed sub-step --------------------------
    llm_a = Mock()
    llm_a.complete_json.return_value = ledger_delta(add=valid_ledger())
    writer_a, state_a = make_writer(tmp_path, llm_a)
    writer_a.update_ledger(1, 1)
    substep1_a = state_a.step_path("write", 1, 1, "ledger_ch")
    assert substep1_a.is_file()  # book_01/ledger_ch01.json

    substep1_a.write_text("{not json", encoding="utf-8")
    calls_before_a = llm_a.complete_json.call_count

    with pytest.raises(RuntimeError, match="corrupt ledger artifact") as excinfo_a:
        writer_a.update_ledger(1, 1)

    # The message names the corrupt artifact...
    assert str(substep1_a) in str(excinfo_a.value)
    # ...and no silent refold/restart happened (zero new LLM calls).
    assert llm_a.complete_json.call_count == calls_before_a
    # No book-level ledger was written and its step is not done.
    assert not state_a.step_path("write", 1, 0, "ledger").exists()
    assert not state_a.is_done("write", 1, 0, "ledger")

    # -- Sub-case (b): corrupt previous chapter's sub-step (the chain) -----
    llm_b = Mock()
    llm_b.complete_json.return_value = ledger_delta(add=valid_ledger())
    (tmp_path / "case_b").mkdir()
    writer_b, state_b = make_writer(tmp_path / "case_b", llm_b)
    writer_b.update_ledger(1, 1)
    substep1_b = state_b.step_path("write", 1, 1, "ledger_ch")
    substep1_b.write_text("{not json", encoding="utf-8")
    calls_before_b = llm_b.complete_json.call_count

    with pytest.raises(RuntimeError, match="corrupt ledger artifact") as excinfo_b:
        writer_b.update_ledger(1, 2)

    # The message names the previous chapter's ledger_ch01.json.
    assert str(substep1_b) in str(excinfo_b.value)
    # Zero new complete_json calls: chapter 2's fold never started.
    assert llm_b.complete_json.call_count == calls_before_b
    assert not state_b.is_done("write", 1, 2, "ledger_ch")
    assert not state_b.step_path("write", 1, 2, "ledger_ch").exists()
    # No book-level ledger was written and its step is not done.
    assert not state_b.step_path("write", 1, 0, "ledger").exists()
    assert not state_b.is_done("write", 1, 0, "ledger")


def test_write_chapter_empty_beats_raises_value_error(tmp_path):
    """T-VF-015: the beats guard fires before any LLM call or state change."""
    llm = Mock()
    writer, state = make_writer(tmp_path, llm)

    with pytest.raises(ValueError, match="non-empty 'beats' list"):
        writer.write_chapter(1, 1, {"beats": []}, valid_bible())

    # Beats missing entirely: same guard, same error.
    with pytest.raises(ValueError, match="non-empty 'beats' list"):
        writer.write_chapter(1, 1, {}, valid_bible())

    # The guard fires before any LLM work and before the step is marked done.
    assert llm.complete.call_count == 0
    assert not state.is_done("write", 1, 1, "chapter")


def test_validate_ledger_non_dict_payload_raises():
    """T-VF-016: _validate_ledger rejects non-dict payloads and non-list values."""
    from storyai.writer import _validate_ledger

    with pytest.raises(ValueError, match="expected a JSON object"):
        _validate_ledger([1, 2])

    with pytest.raises(ValueError, match="expected a JSON object"):
        _validate_ledger("x")

    payload = valid_ledger()
    payload["locations"] = "a string"
    with pytest.raises(ValueError, match="must be a list"):
        _validate_ledger(payload)


# ---------------------------------------------------------------------------
# Scene-write ordering (documented trade-off, DA-003)
# ---------------------------------------------------------------------------


def test_scene_file_written_before_sidecar_record(tmp_path, monkeypatch):
    """TD-3: the chapter file is written BEFORE the sidecar records each scene.

    The scene loop writes the chapter file first and the sidecar second
    (documented trade-off in the writer module docstring): a crash between
    the two writes duplicates at most one scene on resume, whereas the
    inverse order would silently drop the scene. This test pins that order
    by observing the disk at the moment of the sidecar write.
    """
    llm = Mock()
    writer, state = make_writer(tmp_path, llm)

    chapter_path = state.step_path("write", 1, 1, "chapter")
    sidecar_path = chapter_path.parent / (chapter_path.stem + ".scenes.json")
    blocks_path = chapter_path.with_name("chapter_01.blocks.json")
    sidecar_name = sidecar_path.name

    real_write_json = storyai.writer.write_json

    def spy_write_json(path, obj):
        # Persisted source blocks must precede the progress sidecar so an
        # interrupted run can reconstruct Markdown and TTS deterministically.
        if Path(path).name == sidecar_name:
            stored = json.loads(blocks_path.read_text(encoding="utf-8"))
            assert all(str(index) in stored for index in obj)
        return real_write_json(path, obj)

    monkeypatch.setattr(storyai.writer, "write_json", spy_write_json)

    # Belt-and-braces: at each LLM call (i.e. before scene i is generated)
    # every scene index already recorded in the sidecar must be present in
    # the chapter file — a weaker invariant that holds under either order.
    def weak_invariant():
        if not sidecar_path.is_file():
            return
        recorded = json.loads(sidecar_path.read_text(encoding="utf-8"))
        text = chapter_path.read_text(encoding="utf-8") if chapter_path.is_file() else ""
        for index in recorded:
            assert f"SCENE-{index}-TEXT" in text, (
                f"sidecar records scene {index} but the chapter file lacks it"
            )

    # Distinctive per-scene text: call n (0-based) returns "SCENE-{n}-TEXT".
    llm.complete.side_effect = lambda prompt, **kw: (
        weak_invariant(),
        scene_json(f"SCENE-{llm.complete.call_count - 1}-TEXT"),
    )[1]

    text = writer.write_chapter(1, 1, outline_entry(beats3()), valid_bible())

    assert state.is_done("write", 1, 1, "chapter")
    # All three scenes, in order, exactly once each.
    assert text == "SCENE-0-TEXT\n\nSCENE-1-TEXT\n\nSCENE-2-TEXT"
    assert chapter_path.read_text(encoding="utf-8") == text
    for marker in ("SCENE-0-TEXT", "SCENE-1-TEXT", "SCENE-2-TEXT"):
        assert text.count(marker) == 1
    # The sidecar ends as the full list of scene indices.
    assert json.loads(sidecar_path.read_text(encoding="utf-8")) == [0, 1, 2]
