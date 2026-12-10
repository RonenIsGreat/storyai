"""Checks run before a long run starts.

A run writes a whole book before its audio phase begins, so a missing
ffmpeg, TTS package or full disk would otherwise stop it many hours in.
:func:`preflight` looks for those problems up front: hard problems stop the
run before anything is written, softer ones are printed as warnings.
"""

from __future__ import annotations

import importlib.util
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional

__all__ = ["PreflightResult", "preflight", "MIN_FREE_GB", "LOW_FREE_GB"]

#: Free disk space below which the run does not start (GB).
MIN_FREE_GB = 10.0
#: Free disk space below which a warning is printed (GB).
LOW_FREE_GB = 25.0


@dataclass
class PreflightResult:
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _has_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _cuda_available() -> Optional[bool]:
    """``torch.cuda.is_available()``, or ``None`` when torch is missing."""
    if not _has_module("torch"):
        return None
    try:
        import torch
    except Exception:  # noqa: BLE001 - a broken torch install counts as missing
        return None
    try:
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


def preflight(
    config: Any,
    root: Path,
    *,
    writing: bool = True,
    audio: bool = True,
    which: Callable[[str], Optional[str]] = shutil.which,
    has_module: Callable[[str], bool] = _has_module,
    cuda_available: Callable[[], Optional[bool]] = _cuda_available,
    free_bytes: Optional[Callable[[Path], int]] = None,
) -> PreflightResult:
    """Check what the run will need: *writing* (the GGUF) and/or *audio*.

    The keyword hooks exist so tests can describe a machine.
    """
    result = PreflightResult()
    errors, warnings = result.errors, result.warnings

    if writing:
        model = Path(str(config.llm_model_path))
        if not model.is_file():
            errors.append(f"the GGUF model file was not found: {model} (llm_model_path)")
        review = str(getattr(config, "review_model_path", "") or "")
        if review and not Path(review).is_file():
            errors.append(f"the reviewer GGUF was not found: {review} (review_model_path)")
        if not has_module("llama_cpp"):
            errors.append("llama-cpp-python is not installed (see README.md, Setup)")

    needs_gpu = (writing and config.llm_gpu_layers != 0) or audio
    if needs_gpu:
        cuda = cuda_available()
        if cuda is None:
            if audio:
                errors.append("PyTorch is not installed; Qwen3-TTS needs it (see README.md, Setup)")
        elif not cuda:
            message = (
                "PyTorch cannot see a CUDA GPU; install the CUDA build: python -m pip "
                "install --force-reinstall torch --index-url "
                "https://download.pytorch.org/whl/cu128"
            )
            (errors if writing and config.llm_gpu_layers != 0 else warnings).append(message)

    if audio:
        if not has_module("qwen_tts"):
            errors.append("qwen-tts is not installed: pip install qwen-tts")
        if which("ffmpeg") is None:
            errors.append("ffmpeg is not on PATH; the audio phase needs it to make the MP3s")

    if getattr(config, "cover_enabled", False) and getattr(config, "cover_style", "") == "ai":
        if not (has_module("diffusers") and has_module("accelerate")):
            warnings.append(
                "cover.style is ai but diffusers/accelerate are not installed: "
                "books get the designed text cover (pip install 'diffusers<0.40' accelerate)"
            )

    if getattr(config, "trial_active", False):
        warnings.append(
            f"trial is on: the run stops after book 1 chapter {config.trial_chapters}. "
            "Remove the trial section (or use run --full) for the whole series."
        )

    probe = Path(root).resolve()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        free = (free_bytes or (lambda p: shutil.disk_usage(p).free))(probe)
    except OSError:
        free = None
    if free is not None:
        free_gb = free / 1024 ** 3
        if free_gb < MIN_FREE_GB:
            errors.append(
                f"only {free_gb:.1f} GB free on the drive with {probe}; "
                f"a book needs several GB (at least {MIN_FREE_GB:.0f} GB free)"
            )
        elif free_gb < LOW_FREE_GB:
            warnings.append(f"only {free_gb:.1f} GB free on the drive with {probe}")
    return result
