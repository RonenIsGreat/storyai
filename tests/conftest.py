"""Shared test setup.

Tests never load the real cover-art model: with ``diffusers`` installed, a
pipeline test would otherwise put Stable Diffusion XL (~7 GB) on the GPU,
or download it, for every book it finalizes. Tests that exercise the art
path pass their own ``factory`` to :func:`storyai.cover.generate_art`.
"""

import pytest

from storyai import cover


@pytest.fixture(autouse=True)
def no_real_cover_model(monkeypatch):
    real = cover.generate_art

    def guarded(prompt, model, steps, seed, factory=None):
        if factory is None:
            return None  # as if diffusers were not installed
        return real(prompt, model, steps, seed, factory)

    monkeypatch.setattr(cover, "generate_art", guarded)


@pytest.fixture(autouse=True)
def no_machine_preflight(monkeypatch):
    """CLI tests run without a GPU, model file or ffmpeg: skip the start-of-run
    check (tests/test_preflight.py covers it)."""
    from storyai import main

    monkeypatch.setattr(main, "run_preflight", lambda *args, **kwargs: None)


@pytest.fixture(autouse=True)
def no_real_browser(monkeypatch):
    """Tests never open the progress dashboard in the user's browser (the
    test's dashboard server is gone by the time the page loads)."""
    import webbrowser

    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: opened.append(url) or True)
    return opened
