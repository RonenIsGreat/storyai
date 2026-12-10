"""Game windows (the System's lines), speaker clarity and the System cast card."""

from types import SimpleNamespace

from storyai.dialogue_parse import CastIndex, is_window_character, parse_prose
from storyai.manuscript import _paragraphs_xhtml
from storyai.metrics import measure_blocks
from storyai.planner import SYSTEM_CHARACTER, ensure_system_character
from storyai.writer import _render_blocks, _validate_scene_blocks, untagged_lines

CAST = [
    {"name": "Daniel Hayes", "role": "protagonist"},
    {"name": "Mina Sato", "role": "reluctant ally"},
    {"name": "Jax Vane", "role": "rival"},
    {"name": "The Host", "role": "presenter"},
    {"name": "The System", "role": "game system"},
]


def cast():
    return CastIndex.from_characters(CAST, "Daniel Hayes")


def block(kind, speaker, text, break_before=True, **extra):
    return dict(kind=kind, speaker=speaker, text=text, break_before=break_before,
                emotion="neutral", **extra)


def test_window_character_is_the_system_not_the_host():
    assert is_window_character({"name": "The System", "role": "game"})
    assert is_window_character({"name": "Vox", "role": "game system voice"})
    assert not is_window_character({"name": "The Host", "role": "presenter"})
    assert not is_window_character({"name": "Systematic Sam", "role": "rival"})
    assert cast().window_speakers == {"The System"}


def test_system_lines_become_windows_in_their_own_paragraph():
    prose = (
        'I blinked. [The System] "Class assigned: Janitor. Strength 3." I stared at it. '
        '[Mina Sato] "Janitor?" Mina said.'
    )
    result = parse_prose(prose, cast())
    kinds = [(b["kind"], b["speaker"], b.get("window", False), b["break_before"])
             for b in result.blocks]
    assert kinds == [
        ("narration", "Daniel Hayes", False, True),
        ("dialogue", "The System", True, True),
        ("narration", "Daniel Hayes", False, True),
        ("dialogue", "Mina Sato", False, False),
        ("narration", "Daniel Hayes", False, False),
    ]
    blocks = _validate_scene_blocks(
        {"blocks": result.blocks}, {c["name"] for c in CAST}, "Daniel Hayes"
    )
    assert blocks[1]["window"] is True and "window" not in blocks[3]
    assert _render_blocks(blocks) == (
        "I blinked.\n\n> [Class assigned: Janitor. Strength 3.]\n\n"
        'I stared at it. "Janitor?" Mina said.'
    )


def test_windows_are_blockquotes_in_epub():
    xhtml = _paragraphs_xhtml("I looked.\n\n> [Level up! <3>]")
    assert xhtml == "<p>I looked.</p>\n<blockquote><p>[Level up! &lt;3&gt;]</p></blockquote>"


def test_windows_do_not_count_as_dialogue():
    blocks = [
        block("narration", "Daniel Hayes", "I read it."),
        block("dialogue", "The System", "Quest failed. You lose one shoe.", window=True),
        block("dialogue", "Mina Sato", "Run."),
    ]
    measured = measure_blocks("scene", {"0": {"blocks": blocks}})
    assert measured.words == 10
    assert measured.dialogue_words == 1


def test_untagged_lines_in_a_three_person_scene():
    blocks = [
        block("narration", "Daniel Hayes", "Jax drew his sword."),
        block("dialogue", "Jax Vane", "Move."),  # right after an action beat: fine
        block("dialogue", "Mina Sato", "No."),  # bare: who said it?
        block("dialogue", "Jax Vane", "Last chance."),  # bare
        block("dialogue", "Mina Sato", "Fine,"),
        block("narration", "Daniel Hayes", "she said, and stepped aside.", break_before=False),
        block("dialogue", "The System", "Duel declined.", window=True),  # windows never count
    ]
    assert untagged_lines(blocks, present_count=3) == ["No.", "Last chance."]


def test_untagged_lines_two_people_only_long_runs():
    lines = [block("dialogue", "Mina Sato" if i % 2 else "Jax Vane", f"Line {i}.")
             for i in range(5)]
    assert untagged_lines(lines[:3], present_count=2) == []
    assert untagged_lines(lines, present_count=2) == ["Line 3.", "Line 4."]


def test_scene_checks_flag_untagged_lines():
    from storyai.writer import Writer

    config = SimpleNamespace(
        avoid_phrases=(), avoid_patterns=(), filter_max_per_1k=99.0, simile_max_per_1k=99.0,
        thought_run_max=0, feeling_repeat_max=0, cross_chapter_repeats=False,
        min_scene_dialogue=0.0,
    )
    writer = SimpleNamespace(config=config)
    blocks = [block("dialogue", name, f"Line {i}.")
              for i, name in enumerate(["Jax Vane", "Mina Sato", "Jax Vane"])]
    issues = Writer._scene_checks(writer, blocks, {"kind": "scene"}, 100, 3)
    assert any("don't show who says them" in issue for issue in issues)


def test_ensure_system_character_only_for_game_stories():
    game = SimpleNamespace(premise="Earth becomes a game.", genre="LitRPG")
    other = SimpleNamespace(premise="A lighthouse keeper.", genre="gothic")
    bible = {"characters": [{"name": "Daniel", "role": "protagonist"}]}
    assert ensure_system_character(bible, game) is True
    assert bible["characters"][-1]["name"] == SYSTEM_CHARACTER["name"]
    assert bible["characters"][-1]["voice_description"]
    assert ensure_system_character(bible, game) is False  # already there
    plain = {"characters": [{"name": "Mara", "role": "protagonist"}]}
    assert ensure_system_character(plain, other) is False
    assert len(plain["characters"]) == 1


def test_saved_bible_of_a_game_story_gets_the_system_on_resume(tmp_path):
    import json

    from tests.test_planner import make_planner, valid_bible

    import dataclasses

    planner, state = make_planner(tmp_path)
    planner.config = dataclasses.replace(planner.config, genre="LitRPG")
    path = state.step_path("plan", 0, 0, "bible")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(valid_bible()), encoding="utf-8")
    state.mark_done("plan", 0, 0, "bible")

    bible = planner.series_bible()

    names = [c["name"] for c in bible["characters"]]
    assert names[-1] == "The System"
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert [c["name"] for c in saved["characters"]] == names
    planner.llm.complete_json.assert_not_called()
