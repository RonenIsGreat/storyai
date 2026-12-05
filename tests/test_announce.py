"""Unit tests for storyai.announce (numbers_to_words, announcement_segments).

Pure helpers: no LLM, no state — table-driven checks of the exact segment
texts and shapes the narrator speaks at the start of a chapter.
"""

from storyai.announce import announcement_segments, numbers_to_words


# ---------------------------------------------------------------------------
# numbers_to_words
# ---------------------------------------------------------------------------


def test_numbers_to_words_spells_out_1_to_99():
    cases = {
        1: "one",
        5: "five",
        10: "ten",
        13: "thirteen",
        19: "nineteen",
        20: "twenty",
        24: "twenty-four",
        40: "forty",
        55: "fifty-five",
        99: "ninety-nine",
    }
    for number, words in cases.items():
        assert numbers_to_words(number) == words


def test_numbers_to_words_falls_back_to_str_outside_range():
    # Beyond 99 and at/below 0 the raw digits are returned.
    assert numbers_to_words(100) == "100"
    assert numbers_to_words(1234) == "1234"
    assert numbers_to_words(0) == "0"
    assert numbers_to_words(-3) == "-3"


# ---------------------------------------------------------------------------
# announcement_segments
# ---------------------------------------------------------------------------

SEGMENT_KEYS = {"speaker", "text", "kind", "scene_break"}


def _texts(segments):
    return [segment["text"] for segment in segments]


def _assert_narrator_segments(segments):
    assert segments, "expected at least one segment"
    for segment in segments:
        assert set(segment) == SEGMENT_KEYS
        assert segment["speaker"] == "narrator"
        assert segment["kind"] == "announcement"
        assert segment["scene_break"] is False


def test_announcement_first_book_first_chapter():
    segments = announcement_segments("The Ember Gate", 1, 1)

    _assert_narrator_segments(segments)
    assert _texts(segments) == ["The Ember Gate.", "Chapter one."]


def test_announcement_first_book_later_chapter():
    segments = announcement_segments("The Ember Gate", 1, 2)

    _assert_narrator_segments(segments)
    assert _texts(segments) == ["Chapter two."]


def test_announcement_second_book_first_chapter():
    segments = announcement_segments("The Drowned Light", 2, 1)

    _assert_narrator_segments(segments)
    assert _texts(segments) == ["Book two.", "The Drowned Light.", "Chapter one."]


def test_announcement_second_book_later_chapter():
    segments = announcement_segments("The Drowned Light", 2, 24)

    _assert_narrator_segments(segments)
    assert _texts(segments) == ["Chapter twenty-four."]


def test_announcement_third_book_first_chapter():
    segments = announcement_segments("Ashes of Veth", 3, 1)

    _assert_narrator_segments(segments)
    assert _texts(segments) == ["Book three.", "Ashes of Veth.", "Chapter one."]


def test_announcement_returns_a_new_list_each_call():
    first = announcement_segments("The Ember Gate", 1, 1)
    second = announcement_segments("The Ember Gate", 1, 1)

    assert first is not second
    first[0]["text"] = "tampered"
    assert second[0]["text"] == "The Ember Gate."
