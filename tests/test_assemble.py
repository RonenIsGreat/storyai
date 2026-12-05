"""Unit tests for storyai.assemble (ffmpeg orchestration).

ffmpeg is NOT installed on this machine: every test patches
``storyai.assemble.run_cmd`` (the module-level subprocess wrapper) and
asserts on the exact argument lists it receives.
"""

import subprocess
from unittest.mock import Mock, patch

import pytest

from storyai.assemble import (
    LOUDNORM_FILTER,
    AssemblyError,
    assemble_chapter,
    run_cmd,
)


def ok_process(stdout=""):
    return subprocess.CompletedProcess(args=[], returncode=0, stdout=stdout, stderr="")


# ---------------------------------------------------------------------------
# assemble_chapter
# ---------------------------------------------------------------------------


def test_assemble_chapter_args_and_return(tmp_path):
    audio = tmp_path / "output" / "book_01" / "audio"
    audio.mkdir(parents=True)
    raw = audio / "chapter_01_raw.wav"
    raw.write_bytes(b"RIFF")
    out = tmp_path / "output" / "book_01" / "audio" / "chapter_01.mp3"
    run = Mock(return_value=ok_process())
    assert assemble_chapter(raw, out, run=run) == out
    assert run.call_args.args[0] == [
        "ffmpeg", "-y", "-i", str(raw),
        "-af", LOUDNORM_FILTER, "-b:a", "192k", str(out),
    ]
    # EBU R128 spoken-audio target: -16 LUFS integrated, -1.5 dBTP, LRA 11.
    assert LOUDNORM_FILTER == "loudnorm=I=-16:TP=-1.5:LRA=11"


def test_assemble_chapter_creates_parent_dirs(tmp_path):
    raw = tmp_path / "raw.wav"
    raw.write_bytes(b"RIFF")
    out = tmp_path / "deep" / "audio" / "chapter_01.mp3"
    run = Mock(return_value=ok_process())
    assert assemble_chapter(raw, out, run=run) == out
    assert out.parent.is_dir()


# ---------------------------------------------------------------------------
# Failure propagation
# ---------------------------------------------------------------------------


def test_failure_propagates_with_stderr(tmp_path):
    raw = tmp_path / "chapter_01_raw.wav"
    raw.write_bytes(b"RIFF")
    out = tmp_path / "out" / "chapter_01.mp3"
    boom = subprocess.CalledProcessError(1, "ffmpeg", stderr="boom: invalid input")
    run = Mock(side_effect=boom)
    with pytest.raises(AssemblyError) as excinfo:
        assemble_chapter(raw, out, run=run)
    msg = str(excinfo.value)
    assert "boom: invalid input" in msg
    assert "ffmpeg" in msg and str(raw) in msg


def test_run_cmd_wraps_called_process_error():
    boom = subprocess.CalledProcessError(1, ["ffmpeg"], stderr="bad input")
    with patch("subprocess.run", side_effect=boom):
        with pytest.raises(AssemblyError) as excinfo:
            run_cmd(["ffmpeg", "-i", "x.wav"])
    assert "bad input" in str(excinfo.value)
    assert "ffmpeg -i x.wav" in str(excinfo.value)
