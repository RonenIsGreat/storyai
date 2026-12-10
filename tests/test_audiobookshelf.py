"""Tests for the finished-audiobook step: cover, MP3 tags and the
Audiobookshelf library layout (``final/<Author>/<Series>/Book N - <Title>/``).
"""

import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from storyai.assemble import tag_mp3
from storyai.config import Config, ConfigError
from storyai.cover import COVER_SIZE, make_cover
from storyai.finalize import (
    BookMeta,
    chapter_file_name,
    chapter_tags,
    finalize_book,
    library_dir,
    opf_document,
    safe_name,
)
from storyai.planner import Planner
from storyai.state import RunState, write_json

PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


BASE = {
    "premise": "A clerk wakes inside a game.",
    "genre": "LitRPG, fantasy",
    "tone": "irreverent",
    "audience": "adults",
    "num_books": 3,
    "book_length": {
        "target_words": 6000,
        "chapters": {"min": 2, "max": 2},
        "chapter_words": {"min": 1500, "typical": 3000, "max": 6000},
    },
    "pov": "first person",
    "llm_model_path": "C:/AI/Models/model.gguf",
}


def load_config(tmp_path, **extra):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({**BASE, **extra}), encoding="utf-8")
    return Config.load(path)


def meta(**overrides):
    values = dict(
        title="The Worst Class",
        author="Ronen Rossin",
        series="Glitch World",
        sequence=1,
        narrator="StoryAI",
        chapter_titles=["Cold Stone", "Status: Useless"],
        description="Daniel gets the worst class in the game.",
        genre="LitRPG, fantasy",
        year=2026,
    )
    values.update(overrides)
    return BookMeta(**values)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------


def test_config_author_narrator_and_cover(tmp_path):
    config = load_config(
        tmp_path,
        author="  Ronen   Rossin ",
        narrator="Ava",
        series_title="Glitch World",
        cover={"style": "text", "steps": 20},
    )
    assert config.author == "Ronen Rossin"
    assert config.narrator == "Ava"
    assert config.series_title == "Glitch World"
    assert config.cover_enabled is True
    assert config.cover_style == "text"
    assert config.cover_steps == 20
    assert config.to_dict()["cover"]["style"] == "text"


def test_config_defaults_without_author(tmp_path):
    config = load_config(tmp_path)
    assert config.author == "StoryAI"
    assert config.series_title == ""
    assert config.cover_style == "ai"
    assert "series_title" not in config.to_dict()


@pytest.mark.parametrize("extra, message", [
    ({"cover": {"style": "oil-paint"}}, "cover.style"),
    ({"cover": {"steps": 0}}, "cover.steps"),
    ({"cover": {"steps": "many"}}, "cover.steps"),
    ({"cover": {"enabled": "yes"}}, "cover.enabled"),
    ({"cover": {"model": " "}}, "cover.model"),
    ({"cover": {"size": 2000}}, "cover"),
    ({"author": 42}, "author"),
])
def test_config_rejects_bad_cover_and_names(tmp_path, extra, message):
    with pytest.raises(ConfigError, match=message):
        load_config(tmp_path, **extra)


def test_config_blank_author_falls_back(tmp_path):
    assert load_config(tmp_path, author="   ").author == "StoryAI"


# ---------------------------------------------------------------------------
# Planner: cover art, blurb and series name
# ---------------------------------------------------------------------------


def make_planner(tmp_path, **extra):
    config = load_config(tmp_path, **extra)
    state = RunState(root=tmp_path / "output", config=config)
    llm = Mock()
    return Planner(config, state, llm), state, llm


def test_book_title_keeps_cover_art_and_blurb(tmp_path):
    planner, state, llm = make_planner(tmp_path)
    llm.complete_json.return_value = {
        "title": "The Worst Class",
        "cover_art": "A man   in a suit\nfacing a glowing status window.",
        "blurb": "Earth is a game now.  Daniel drew the worst class.",
    }
    assert planner.book_title(1, {"goal": "g", "climax": "c", "change": "x"}) == "The Worst Class"
    record = json.loads(state.step_path("plan", 1, 0, "title").read_text(encoding="utf-8"))
    assert record["cover_art"] == "A man in a suit facing a glowing status window."
    assert record["blurb"] == "Earth is a game now. Daniel drew the worst class."
    prompt = llm.complete_json.call_args.args[0]
    assert '"cover_art"' in prompt and '"blurb"' in prompt


ARC_ENTRY = {"goal": "g", "climax": "c", "change": "x"}


def test_arc_names_the_series(tmp_path):
    planner, state, llm = make_planner(tmp_path)
    llm.complete_json.return_value = {
        "series_title": '  "Glitch   World" ',
        "books": [dict(ARC_ENTRY, book=str(n)) for n in (1, 2, 3)],
    }
    planner.series_arc({"characters": [], "world": "w", "rules": [], "themes": []})
    assert '"series_title"' in llm.complete_json.call_args.args[0]
    saved = json.loads(state.step_path("plan", 0, 0, "series").read_text(encoding="utf-8"))
    assert saved == {"title": "Glitch World"}
    assert planner.series_name("Book One") == "Glitch World"


def test_arc_without_series_title_writes_nothing(tmp_path):
    planner, state, llm = make_planner(tmp_path)
    llm.complete_json.return_value = {"books": [dict(ARC_ENTRY, book=str(n)) for n in (1, 2, 3)]}
    planner.series_arc({"characters": [], "world": "w", "rules": [], "themes": []})
    assert not state.step_path("plan", 0, 0, "series").exists()


def test_series_name_order(tmp_path):
    planner, state, _ = make_planner(tmp_path)
    assert planner.series_name() == "Series"
    assert planner.series_name("The Worst Class") == "The Worst Class"
    write_json(state.step_path("plan", 0, 0, "series"), {"title": "Glitch World"})
    assert planner.series_name("The Worst Class") == "Glitch World"
    (tmp_path / "b").mkdir()
    configured, _, _ = make_planner(tmp_path / "b", series_title="Chosen Name")
    assert configured.series_name("x") == "Chosen Name"


# ---------------------------------------------------------------------------
# Cover
# ---------------------------------------------------------------------------


def cover_args(**overrides):
    values = dict(
        title="The Worst Class In The Game",
        author="Ronen Rossin",
        series="Glitch World",
        book_number=1,
        cover_art="A man facing a glowing status window.",
        genre="LitRPG",
    )
    values.update(overrides)
    return values


def test_designed_cover_is_square_jpeg(tmp_path):
    out = tmp_path / "book_01" / "cover.jpg"
    result = make_cover(out, style="text", **cover_args())
    assert result == {"path": str(out), "art": "designed"}
    with Image.open(out) as image:
        assert image.format == "JPEG"
        assert image.size == (COVER_SIZE, COVER_SIZE)


def test_ai_cover_uses_the_pipeline(tmp_path):
    calls = []

    def factory(model_id):
        def pipe(**kwargs):
            calls.append((model_id, kwargs["prompt"], kwargs["num_inference_steps"]))
            return SimpleNamespace(images=[Image.new("RGB", (1024, 1024), (20, 40, 90))])
        return pipe

    out = tmp_path / "cover.jpg"
    result = make_cover(out, style="ai", model="some/model", steps=7, factory=factory, **cover_args())
    assert result["art"] == "ai"
    assert calls and calls[0][0] == "some/model" and calls[0][2] == 7
    assert "glowing status window" in calls[0][1]
    with Image.open(out) as image:
        assert image.size == (COVER_SIZE, COVER_SIZE)


def test_ai_cover_falls_back_to_designed(tmp_path):
    def factory(model_id):
        raise OSError("no GPU")

    messages = []
    result = make_cover(tmp_path / "cover.jpg", style="ai", factory=factory,
                        log=messages.append, **cover_args())
    assert result["art"] == "designed"
    assert (tmp_path / "cover.jpg").is_file()
    assert messages


def test_cover_is_not_redone(tmp_path):
    out = tmp_path / "cover.jpg"
    make_cover(out, style="text", **cover_args())
    before = out.read_bytes()
    result = make_cover(out, style="text", **cover_args(title="Another Title"))
    assert result["art"] == "existing"
    assert out.read_bytes() == before


# ---------------------------------------------------------------------------
# Names, tags and OPF
# ---------------------------------------------------------------------------


def test_safe_name_removes_windows_characters():
    assert safe_name('What: "Now"? <Yes>/No|') == "What Now Yes No"
    assert safe_name("Trailing dots...") == "Trailing dots"
    assert safe_name("   ") == "Untitled"


def test_library_dir_and_chapter_names(tmp_path):
    assert library_dir(tmp_path, meta()) == (
        tmp_path / "Ronen Rossin" / "Glitch World" / "Book 1 - The Worst Class"
    )
    assert library_dir(tmp_path, meta(series="", sequence=None)) == (
        tmp_path / "Ronen Rossin" / "The Worst Class"
    )
    assert chapter_file_name(3, 24, "Status: Useless") == "03 - Status Useless.mp3"
    assert chapter_file_name(7, 120, "") == "007 - Chapter 7.mp3"


def test_chapter_tags():
    tags = chapter_tags(meta(), 2, 2)
    assert tags["title"] == "Chapter 2: Status: Useless"
    assert tags["album"] == "The Worst Class"
    assert tags["artist"] == tags["album_artist"] == "Ronen Rossin"
    assert tags["composer"] == "StoryAI"
    assert tags["track"] == "2/2"
    assert tags["series"] == "Glitch World" and tags["series-part"] == "1"
    assert "series" not in chapter_tags(meta(series="", sequence=None), 1, 2)


def test_opf_document_has_series_and_escapes():
    opf = opf_document(meta(title="Fire & Ice"))
    assert "<dc:title>Fire &amp; Ice</dc:title>" in opf
    assert 'opf:role="aut">Ronen Rossin<' in opf
    assert 'opf:role="nrt">StoryAI<' in opf
    assert 'name="calibre:series" content="Glitch World"' in opf
    assert 'name="calibre:series_index" content="1"' in opf
    assert opf.count("<dc:subject>") == 2


# ---------------------------------------------------------------------------
# finalize_book with BookMeta
# ---------------------------------------------------------------------------


def book_state(tmp_path, chapters=2):
    state = RunState(root=tmp_path / "output", num_books=3, chapters_per_book=chapters)
    audio = state.step_path("audio", 1, 1, "mp3").parent
    audio.mkdir(parents=True)
    for number in range(1, chapters + 1):
        (audio / f"chapter_{number:02d}.mp3").write_bytes(f"audio {number}".encode())
    return state


def test_finalize_writes_library_layout(tmp_path):
    state = book_state(tmp_path)
    cover = tmp_path / "cover.jpg"
    Image.new("RGB", (16, 16)).save(cover, "JPEG")
    tagged = []

    def tagger(src, dst, tags, art):
        tagged.append((src.name, dst.name, tags["title"], art))
        shutil.copyfile(src, dst)
        return dst

    final = finalize_book(state, 1, "The Worst Class", final_root=tmp_path / "final",
                          num_chapters=2, meta=meta(cover=cover), tagger=tagger)
    assert final == tmp_path / "final" / "Ronen Rossin" / "Glitch World" / "Book 1 - The Worst Class"
    assert sorted(p.name for p in final.iterdir()) == [
        "01 - Cold Stone.mp3", "02 - Status Useless.mp3", "cover.jpg",
        "desc.txt", "metadata.opf", "reader.txt",
    ]
    assert tagged[0] == ("chapter_01.mp3", "01 - Cold Stone.mp3", "Chapter 1: Cold Stone", cover)
    assert (final / "desc.txt").read_text(encoding="utf-8").strip() == meta().description
    assert (final / "reader.txt").read_text(encoding="utf-8").strip() == "StoryAI"
    assert not (state.root / "book_01").exists()
    assert state.is_done("audio", 1, 0, "finalized")
    # Resume returns the same folder.
    assert finalize_book(state, 1, "The Worst Class", final_root=tmp_path / "final",
                         num_chapters=2, meta=meta()) == final


def test_finalize_library_name_collision(tmp_path):
    taken = library_dir(tmp_path / "final", meta())
    taken.mkdir(parents=True)
    state = book_state(tmp_path)
    final = finalize_book(state, 1, "The Worst Class", final_root=tmp_path / "final",
                          num_chapters=2, meta=meta(),
                          tagger=lambda s, d, t, a: shutil.copyfile(s, d))
    assert final.name == "Book 1 - The Worst Class (2)"


def test_finalize_copies_untagged_when_tagging_fails(tmp_path):
    state = book_state(tmp_path)

    def tagger(src, dst, tags, art):
        raise OSError("ffmpeg missing")

    final = finalize_book(state, 1, "The Worst Class", final_root=tmp_path / "final",
                          num_chapters=2, meta=meta(), tagger=tagger)
    assert (final / "01 - Cold Stone.mp3").read_bytes() == b"audio 1"
    assert "could not tag chapter_01.mp3" in (state.root / "progress.log").read_text(encoding="utf-8")


def test_finalize_interrupted_mid_book_leaves_one_folder(tmp_path):
    state = book_state(tmp_path)
    calls = []

    def crashing(src, dst, tags, art):
        calls.append(src.name)
        if len(calls) == 2:
            raise KeyboardInterrupt  # power cut while tagging chapter 2
        shutil.copyfile(src, dst)

    with pytest.raises(KeyboardInterrupt):
        finalize_book(state, 1, "The Worst Class", final_root=tmp_path / "final",
                      num_chapters=2, meta=meta(), tagger=crashing)
    # Nothing half-written reached the library.
    assert not (tmp_path / "final").exists()
    final = finalize_book(state, 1, "The Worst Class", final_root=tmp_path / "final",
                          num_chapters=2, meta=meta(),
                          tagger=lambda s, d, t, a: shutil.copyfile(s, d))
    assert [p.name for p in final.parent.iterdir()] == ["Book 1 - The Worst Class"]
    assert not (state.root / "series" / "finalizing_book_01.json").exists()


def test_finalize_rerun_replaces_its_own_moved_folder(tmp_path):
    # The run stopped after moving the book into the library but before the
    # receipt: the rerun reuses that folder instead of adding "(2)".
    state = book_state(tmp_path)
    earlier = library_dir(tmp_path / "final", meta())
    earlier.mkdir(parents=True)
    (earlier / "stale.mp3").write_bytes(b"old")
    write_json(state.root / "series" / "finalizing_book_01.json", {"final": str(earlier)})
    final = finalize_book(state, 1, "The Worst Class", final_root=tmp_path / "final",
                          num_chapters=2, meta=meta(),
                          tagger=lambda s, d, t, a: shutil.copyfile(s, d))
    assert final == earlier
    assert not (final / "stale.mp3").exists() and (final / "01 - Cold Stone.mp3").is_file()
    assert [p.name for p in final.parent.iterdir()] == ["Book 1 - The Worst Class"]


# ---------------------------------------------------------------------------
# tag_mp3 with the real ffmpeg
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_tag_mp3_writes_id3_tags_and_cover(tmp_path):
    src = tmp_path / "in.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
         "-c:a", "libmp3lame", "-b:a", "64k", str(src)],
        check=True,
    )
    cover = tmp_path / "cover.jpg"
    Image.new("RGB", (64, 64), (200, 30, 30)).save(cover, "JPEG")
    dst = tmp_path / "out" / "01 - Cold Stone.mp3"
    tag_mp3(src, dst, chapter_tags(meta(), 1, 2), cover)

    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(dst)],
        check=True, capture_output=True, text=True,
    ).stdout)
    tags = {k.lower(): v for k, v in probe["format"]["tags"].items()}
    assert tags["title"] == "Chapter 1: Cold Stone"
    assert tags["album"] == "The Worst Class"
    assert tags["artist"] == "Ronen Rossin"
    assert tags["album_artist"] == "Ronen Rossin"
    assert tags["composer"] == "StoryAI"
    assert tags["track"] == "1/2"
    assert tags["series"] == "Glitch World"
    assert tags["series-part"] == "1"
    kinds = [s["codec_type"] for s in probe["streams"]]
    assert kinds.count("audio") == 1 and kinds.count("video") == 1
    pic = next(s for s in probe["streams"] if s["codec_type"] == "video")
    assert pic.get("disposition", {}).get("attached_pic") == 1


@pytest.mark.skipif(not HAS_FFMPEG, reason="ffmpeg not installed")
def test_tag_mp3_without_cover_keeps_unusual_text(tmp_path):
    src = tmp_path / "in.mp3"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
         "-c:a", "libmp3lame", "-b:a", "64k", "-metadata", "title=old title", str(src)],
        check=True,
    )
    dst = tmp_path / "out.mp3"
    odd = meta(title='Level = "Zero" · אבג', chapter_titles=["A; B & C"], description="")
    tag_mp3(src, dst, chapter_tags(odd, 1, 1))
    probe = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(dst)],
        check=True, capture_output=True, text=True, encoding="utf-8",
    ).stdout)
    tags = {k.lower(): v for k, v in probe["format"]["tags"].items()}
    assert tags["album"] == 'Level = "Zero" · אבג'
    assert tags["title"] == "Chapter 1: A; B & C"  # the source's old title is not kept
    assert "description" not in tags  # empty values are left out
    assert [s["codec_type"] for s in probe["streams"]] == ["audio"]


@pytest.mark.parametrize("stop_at", ["clear_book", "deleting_work_tree"])
def test_finalize_rerun_after_the_book_reached_the_library(tmp_path, monkeypatch, stop_at):
    """The run stopped after the book was moved into the library, while the
    work tree was being deleted or the state reset: the rerun only finishes
    the bookkeeping (no error about missing MP3s, no second folder)."""
    from storyai import finalize as finalize_module

    state = book_state(tmp_path)
    copy = lambda s, d, t, a: shutil.copyfile(s, d)  # noqa: E731
    with monkeypatch.context() as patch:
        if stop_at == "clear_book":
            def stop(self, book):
                raise KeyboardInterrupt
            patch.setattr(RunState, "clear_book", stop)
        else:
            real_rmtree = shutil.rmtree

            def partial_rmtree(path, *args, **kwargs):
                if Path(path).name == "book_01":
                    real_rmtree(Path(path) / "audio")  # deleted the MP3s, then stopped
                    raise KeyboardInterrupt
                return real_rmtree(path, *args, **kwargs)
            patch.setattr(finalize_module.shutil, "rmtree", partial_rmtree)
        with pytest.raises(KeyboardInterrupt):
            finalize_book(state, 1, "The Worst Class", final_root=tmp_path / "final",
                          num_chapters=2, meta=meta(), tagger=copy)
    assert not state.is_done("audio", 1, 0, "finalized")

    final = finalize_book(state, 1, "The Worst Class", final_root=tmp_path / "final",
                          num_chapters=2, meta=meta(), tagger=copy)
    assert final == library_dir(tmp_path / "final", meta())
    assert [p.name for p in final.parent.iterdir()] == [final.name]
    assert (final / "02 - Status Useless.mp3").is_file()
    assert state.is_done("audio", 1, 0, "finalized")
    assert not (state.root / "book_01").exists()
    assert not (state.root / "series" / "finalizing_book_01.json").exists()
