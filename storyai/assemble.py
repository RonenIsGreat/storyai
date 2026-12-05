"""Assembly: loudness-normalized per-chapter MP3s.

Pure ffmpeg orchestration over paths — this module does NOT take a
``RunState``; the pipeline caller records completion via
``state.mark_done`` for the ``("audio", book, chapter, "mp3")`` step.

* :func:`assemble_chapter` — encode one canonical raw WAV
  (``book_XX/audio/chapter_NN_raw.wav`` from TTS) to a loudness-normalized
  MP3 (``book_XX/audio/chapter_NN.mp3``) using ffmpeg's ``loudnorm``
  filter.

Loudness target: ``loudnorm=I=-16:TP=-1.5:LRA=11`` — EBU R128 with
-16 LUFS integrated loudness, the standard target for spoken audio
(audiobooks/podcasts), -1.5 dBTP true peak and 11 dB loudness range.

Requirements: ``ffmpeg`` must be on ``PATH``. Commands are run via
:func:`subprocess.run` (no ffmpeg-python); a non-zero exit raises
:class:`AssemblyError` carrying the full command and ffmpeg's stderr.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, List, Optional

__all__ = [
    "AssemblyError",
    "LOUDNORM_FILTER",
    "run_cmd",
    "assemble_chapter",
]

#: EBU R128 loudness normalization for spoken audio: -16 LUFS integrated
#: (standard audiobook target), -1.5 dBTP true peak, 11 dB range.
LOUDNORM_FILTER = "loudnorm=I=-16:TP=-1.5:LRA=11"

Cmd = Callable[[List[str]], subprocess.CompletedProcess]


class AssemblyError(Exception):
    """An ffmpeg/ffprobe step failed, or the inputs are missing."""


def _fail(args: List[str], exc: subprocess.CalledProcessError) -> "AssemblyError":
    """Build the :class:`AssemblyError` carrying the command and stderr."""
    return AssemblyError(
        f"command failed: {' '.join(args)}\nstderr: {exc.stderr}"
    )


def run_cmd(args: List[str], check: bool = True) -> subprocess.CompletedProcess:
    """Run *args* via subprocess, capturing output.

    On a non-zero exit (``check=True``) re-raises as
    :class:`AssemblyError` with the full command and the stderr output so
    callers get ffmpeg's diagnostic message.
    """
    try:
        return subprocess.run(args, capture_output=True, text=True, check=check)
    except subprocess.CalledProcessError as exc:
        raise _fail(args, exc) from exc


def _run(run: Cmd, args: List[str]) -> subprocess.CompletedProcess:
    """Call an injected *run*, converting CalledProcessError to AssemblyError."""
    try:
        return run(args)
    except subprocess.CalledProcessError as exc:
        raise _fail(args, exc) from exc


def assemble_chapter(
    raw_wav: Path, out_mp3: Path, run: Optional[Cmd] = None
) -> Path:
    """Loudness-normalize *raw_wav* (EBU R128) to *out_mp3* via ffmpeg.

    Creates parent directories, runs the loudnorm encode, and returns
    *out_mp3*. ``run`` is injectable for tests; it defaults to
    :func:`run_cmd`.
    """
    raw_wav = Path(raw_wav)
    out_mp3 = Path(out_mp3)
    if run is None:
        run = run_cmd
    out_mp3.parent.mkdir(parents=True, exist_ok=True)
    _run(
        run,
        [
            "ffmpeg", "-y",
            "-i", str(raw_wav),
            "-af", LOUDNORM_FILTER,
            "-b:a", "192k",
            str(out_mp3),
        ]
    )
    return out_mp3
