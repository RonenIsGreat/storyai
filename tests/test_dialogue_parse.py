"""Tests for storyai.dialogue_parse: marked-up prose -> speaker-tagged blocks."""

from storyai.dialogue_parse import (
    CastIndex,
    clean_draft,
    parse_prose,
    resolve_unresolved,
    text_preserved,
)

CAST = [
    {"name": "Daniel Hayes", "role": "protagonist"},
    {"name": "Sarah 'Slayer' Vance", "aliases": ["Sarah"]},
    {"name": "The System", "role": "game system"},
    {"name": "Old Fen", "role": "mentor"},
]


def cast(first_person=True):
    return CastIndex.from_characters(CAST, "Daniel Hayes" if first_person else "narrator")


def speakers(result):
    return [(b["kind"], b["speaker"], b["text"]) for b in result.blocks]


def test_resolve_marker_names():
    index = cast()
    assert index.resolve("Sarah") == "Sarah 'Slayer' Vance"
    assert index.resolve("Slayer") == "Sarah 'Slayer' Vance"
    assert index.resolve("sarah 'slayer' vance") == "Sarah 'Slayer' Vance"
    assert index.resolve("System") == "The System"
    assert index.resolve("the system") == "The System"
    assert index.resolve("Daniel") == "Daniel Hayes"
    assert index.resolve("I") == "Daniel Hayes"
    assert index.resolve("Fen") == "Old Fen"
    assert index.resolve("Bob") is None
    # Third person: "I" is nobody.
    assert cast(first_person=False).resolve("I") is None


def test_markers_become_dialogue_blocks_and_are_stripped():
    prose = (
        '[Sarah] "Shut up," she said. "Move."\n\n'
        'I rolled my eyes. [Daniel] "Make me."\n'
        '[The System] "Warning. Mana critical."'
    )
    result = parse_prose(prose, cast())
    assert speakers(result) == [
        ("dialogue", "Sarah 'Slayer' Vance", "Shut up,"),
        ("narration", "Daniel Hayes", "she said."),
        ("dialogue", "Sarah 'Slayer' Vance", "Move."),
        ("narration", "Daniel Hayes", "I rolled my eyes."),
        ("dialogue", "Daniel Hayes", "Make me."),
        ("dialogue", "The System", "Warning. Mana critical."),
    ]
    assert [b["break_before"] for b in result.blocks] == [True, False, False, True, False, True]
    assert result.unresolved == []
    assert text_preserved(prose, result.blocks, cast())
    assert all("[" not in b["text"] for b in result.blocks)


def test_non_marker_brackets_stay_in_narration():
    prose = "A window popped up. [Quest Complete] It glowed."
    result = parse_prose(prose, cast())
    assert speakers(result) == [
        ("narration", "Daniel Hayes", "A window popped up. [Quest Complete] It glowed.")
    ]
    assert text_preserved(prose, result.blocks, cast())


def test_dialogue_tags_fill_missing_markers():
    prose = (
        '"Who\'s there?" Fen asked.\n'
        'Sarah grabbed my arm. "Now!"\n'
        '"Fine," I said.\n'
        'Fen said, "Go."'
    )
    result = parse_prose(prose, cast())
    dialogue = [(s, t) for k, s, t in speakers(result) if k == "dialogue"]
    assert dialogue == [
        ("Old Fen", "Who's there?"),
        ("Sarah 'Slayer' Vance", "Now!"),
        ("Daniel Hayes", "Fine,"),
        ("Old Fen", "Go."),
    ]
    assert result.unresolved == []


def test_prose_tag_overrides_contradicting_marker():
    result = parse_prose('[Sarah] "Run," I said.', cast())
    assert result.blocks[0]["speaker"] == "Daniel Hayes"
    assert any("marker said" in note for note in result.notes)


def test_unattributable_quote_is_unresolved_then_falls_back_to_narrator():
    prose = '"Unknown voice," came from the dark.'
    index = cast()
    result = parse_prose(prose, index)
    assert result.unresolved == [0]
    resolve_unresolved(result, {}, index)
    assert result.blocks[0]["kind"] == "narration"
    assert result.blocks[0]["speaker"] == "Daniel Hayes"
    assert result.blocks[0]["text"] == '"Unknown voice,"'
    assert text_preserved(prose, result.blocks, index)


def test_labeller_answers_are_applied():
    prose = '"Unknown voice," came from the dark.'
    index = cast()
    result = parse_prose(prose, index)
    resolve_unresolved(result, {0: "Fen"}, index)
    assert result.blocks[0]["kind"] == "dialogue"
    assert result.blocks[0]["speaker"] == "Old Fen"


def test_unknown_marker_is_noted_and_unresolved():
    result = parse_prose('[Bob] "Hello there," someone muttered.', cast())
    assert result.unresolved == [0]
    assert any("unknown speaker marker [Bob]" in note for note in result.notes)
    # The marker itself is still removed from the text.
    assert "Bob" not in " ".join(b["text"] for b in result.blocks)


def test_unclosed_quote_runs_to_end_of_paragraph():
    result = parse_prose('[Sarah] "Wait for me\nI ran.', cast())
    assert speakers(result) == [
        ("dialogue", "Sarah 'Slayer' Vance", "Wait for me"),
        ("narration", "Daniel Hayes", "I ran."),
    ]


def test_clean_draft_strips_wrappers_and_curly_quotes():
    raw = (
        "```\nHere is the scene:\n\n## Scene 1\n"
        "“Hi,” I said.\n\n***\n\nWe left.\n```"
    )
    assert clean_draft(raw) == '"Hi," I said.\n\nWe left.'
