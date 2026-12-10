"""Book covers: an illustration (or a designed background) with the title,
series and author set on top.

:func:`make_cover` writes a square 1600x1600 JPEG, the shape audiobook
players and Audiobookshelf expect:

1. **Art.** With ``cover.style: ai`` and the optional ``diffusers`` package
   installed, a text-to-image model (``cover.model``, Stable Diffusion XL
   by default) paints the scene the planner described for this book
   (``cover_art`` in ``title.json``), with no text in it. It runs after the
   audio phase, when the writing and TTS models have released the GPU, and
   releases it again afterwards. Without ``diffusers``, with
   ``cover.style: text``, or if generation fails, a designed background (a
   gradient with light streaks, colours picked from the title) is used.
2. **Lettering.** Pillow sets the series and book number, the title (wrapped
   and sized to fit) and the author over darkened bands, so the text stays
   readable on any art. Fonts: a bold system font when one is found, else
   Pillow's built-in scalable font.

Covers are made once per book (``book_XX/cover.jpg``) and reused.
"""

from __future__ import annotations

import gc
import hashlib
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

__all__ = ["make_cover", "art_prompt", "NEGATIVE_PROMPT", "COVER_SIZE"]

#: Cover edge in pixels (square).
COVER_SIZE = 1600
#: What the illustration must not contain.
NEGATIVE_PROMPT = (
    "text, letters, words, title, typography, caption, watermark, signature, logo, "
    "frame, border, blurry, low quality, jpeg artifacts, deformed, extra fingers, "
    "bad anatomy, cropped head"
)
#: Bold fonts tried in order (Windows, macOS, Linux).
FONT_CANDIDATES = (
    "C:/Windows/Fonts/impact.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/segoeuib.ttf",
    "/System/Library/Fonts/Supplemental/Impact.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/lato/Lato-Black.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)
#: Background palettes for the designed cover: (top, bottom, accent).
_PALETTES = (
    ((18, 24, 48), (92, 22, 64), (255, 170, 60)),
    ((8, 32, 40), (20, 90, 90), (120, 255, 210)),
    ((30, 14, 40), (150, 40, 40), (255, 210, 90)),
    ((12, 18, 30), (40, 70, 140), (140, 200, 255)),
    ((24, 24, 24), (90, 60, 20), (255, 140, 40)),
)


def art_prompt(cover_art: str, genre: str) -> str:
    """The text-to-image prompt for a book's scene description."""
    scene = " ".join(str(cover_art or "").split()) or f"A dramatic, mysterious scene from a {genre} novel."
    return (
        f"{scene} Book cover illustration, digital painting, cinematic lighting, "
        f"highly detailed, strong central composition, {genre}."
    )


def _font(size: int, fonts: Sequence[str] = FONT_CANDIDATES):
    from PIL import ImageFont

    for path in fonts:
        if Path(path).is_file():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow < 10.1 has no scalable default font
        return ImageFont.load_default()


def _seed(text: str) -> int:
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def designed_background(title: str, size: int = COVER_SIZE):
    """A designed background: gradient, light streaks, a faint grid, glowing
    squares and a vignette; colours and layout chosen from the title."""
    from PIL import Image, ImageDraw, ImageFilter

    rng = random.Random(_seed(title))
    top, bottom, accent = _PALETTES[rng.randrange(len(_PALETTES))]
    image = Image.new("RGB", (size, size))
    draw = ImageDraw.Draw(image)
    for y in range(size):
        t = y / (size - 1)
        draw.line([(0, y), (size, y)], fill=tuple(int(a + (b - a) * t) for a, b in zip(top, bottom)))

    glow = Image.new("L", (size, size), 0)
    glow_draw = ImageDraw.Draw(glow)
    for _ in range(9):
        x = rng.randrange(-size // 2, size)
        width = rng.randrange(size // 60, size // 14)
        glow_draw.polygon(
            [(x, size), (x + width, size), (x + width + size // 2, 0), (x + size // 2, 0)],
            fill=rng.randrange(35, 95),
        )
    cx, cy, radius = size // 2, int(size * 0.6), int(size * 0.22)
    glow_draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=150)
    glow = glow.filter(ImageFilter.GaussianBlur(size // 70))
    image = Image.composite(Image.new("RGB", (size, size), accent), image, glow)

    detail = Image.new("L", (size, size), 0)
    detail_draw = ImageDraw.Draw(detail)
    step = size // 16
    for offset in range(0, size + 1, step):
        detail_draw.line([(offset, 0), (offset, size)], fill=22)
        detail_draw.line([(0, offset), (size, offset)], fill=22)
    for _ in range(46):
        x = rng.randrange(size // step) * step
        y = rng.randrange(size // 4, size) // step * step
        detail_draw.rectangle([x + 3, y + 3, x + step - 3, y + step - 3], fill=rng.randrange(40, 160))
    image = Image.composite(Image.new("RGB", (size, size), accent), image, detail)

    vignette = Image.new("L", (size, size), 0)
    ImageDraw.Draw(vignette).ellipse(
        [-size // 4, -size // 4, size + size // 4, size + size // 4], fill=255
    )
    vignette = vignette.filter(ImageFilter.GaussianBlur(size // 8))
    return Image.composite(image, Image.new("RGB", (size, size), (0, 0, 0)), vignette)


def _wrap(draw, text: str, font, width: int) -> List[str]:
    words, lines, line = text.split(), [], ""
    for word in words:
        trial = f"{line} {word}".strip()
        if draw.textlength(trial, font=font) <= width or not line:
            line = trial
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return lines


def _fit_title(draw, title: str, width: int, fonts: Sequence[str]):
    for size in range(170, 54, -8):
        font = _font(size, fonts)
        lines = _wrap(draw, title, font, width)
        if len(lines) <= 3 and all(draw.textlength(l, font=font) <= width for l in lines):
            return font, lines, size
    font = _font(56, fonts)
    return font, _wrap(draw, title, font, width), 56


def _shade(image, top_share: float, bottom_share: float):
    """Darken the top and bottom bands so lettering stays readable."""
    from PIL import Image, ImageDraw

    size = image.size[0]
    mask = Image.new("L", image.size, 0)
    draw = ImageDraw.Draw(mask)
    top_end, bottom_start = int(size * top_share), int(size * (1 - bottom_share))
    for y in range(size):
        if y < top_end:
            alpha = int(200 * (1 - y / top_end) ** 0.8)
        elif y > bottom_start:
            alpha = int(200 * ((y - bottom_start) / (size - bottom_start)) ** 0.8)
        else:
            continue
        draw.line([(0, y), (size, y)], fill=alpha)
    return Image.composite(Image.new("RGB", image.size, (0, 0, 0)), image, mask)


def letter_cover(art, title: str, author: str, series_line: str, fonts: Sequence[str] = FONT_CANDIDATES):
    """Set series line, title and author on *art* (square, any size)."""
    from PIL import Image, ImageDraw

    image = art.convert("RGB").resize((COVER_SIZE, COVER_SIZE), Image.LANCZOS)
    image = _shade(image, 0.42, 0.22)
    draw = ImageDraw.Draw(image)
    width = int(COVER_SIZE * 0.86)
    white, black = (250, 248, 240), (0, 0, 0)

    y = int(COVER_SIZE * 0.06)
    if series_line:
        small = _font(46, fonts)
        line = series_line.upper()
        draw.text(((COVER_SIZE - draw.textlength(line, font=small)) / 2, y), line, font=small,
                  fill=(255, 214, 140), stroke_width=2, stroke_fill=black)
        y += 80
    font, lines, size = _fit_title(draw, title.upper(), width, fonts)
    for line in lines:
        draw.text(((COVER_SIZE - draw.textlength(line, font=font)) / 2, y), line, font=font,
                  fill=white, stroke_width=max(3, size // 28), stroke_fill=black)
        y += int(size * 1.08)

    by = _font(64, fonts)
    name = author.upper()
    draw.text(((COVER_SIZE - draw.textlength(name, font=by)) / 2, int(COVER_SIZE * 0.88)), name,
              font=by, fill=white, stroke_width=3, stroke_fill=black)
    return image


def generate_art(prompt: str, model: str, steps: int, seed: int,
                 factory: Optional[Callable[..., Any]] = None):
    """Paint the scene with a diffusers text-to-image model, or ``None``.

    *factory* (for tests) builds the pipeline from a model id; by default
    ``diffusers.AutoPipelineForText2Image`` on the GPU when there is one.
    The pipeline is released before returning.
    """
    torch = None
    try:
        import torch  # noqa: F811
    except ImportError:
        torch = None
    if factory is None:
        try:
            from diffusers import AutoPipelineForText2Image
        except ImportError:
            return None
        cuda = bool(torch is not None and torch.cuda.is_available())
        dtype = torch.float16 if cuda else (torch.float32 if torch is not None else None)

        def factory(model_id: str):
            try:
                pipe = AutoPipelineForText2Image.from_pretrained(
                    model_id, torch_dtype=dtype, use_safetensors=True,
                    variant="fp16" if cuda else None,
                )
            except (OSError, ValueError):
                pipe = AutoPipelineForText2Image.from_pretrained(model_id, torch_dtype=dtype)
            return pipe.to("cuda" if cuda else "cpu")

    pipe = None
    try:
        pipe = factory(model)
        kwargs: Dict[str, Any] = {
            "prompt": prompt, "negative_prompt": NEGATIVE_PROMPT,
            "num_inference_steps": steps, "guidance_scale": 6.0,
            "width": 1024, "height": 1024,
        }
        if torch is not None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            kwargs["generator"] = torch.Generator(device).manual_seed(seed)
        return pipe(**kwargs).images[0]
    finally:
        del pipe
        gc.collect()
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()


def make_cover(
    out_path: Path | str,
    *,
    title: str,
    author: str,
    series: str = "",
    book_number: Optional[int] = None,
    cover_art: str = "",
    genre: str = "",
    style: str = "ai",
    model: str = "stabilityai/stable-diffusion-xl-base-1.0",
    steps: int = 30,
    factory: Optional[Callable[..., Any]] = None,
    log: Optional[Callable[[str], None]] = None,
) -> Optional[Dict[str, str]]:
    """Write the cover JPEG to *out_path* (kept if it already exists).

    Returns ``{"path", "art"}`` where ``art`` is ``ai`` or ``designed``, or
    ``None`` when Pillow is not installed.
    """
    out_path = Path(out_path)
    if out_path.is_file():
        return {"path": str(out_path), "art": "existing"}
    try:
        import PIL  # noqa: F401
    except ImportError:
        if log:
            log("Pillow is not installed: no cover (pip install Pillow)")
        return None
    art, kind = None, "designed"
    if style == "ai":
        try:
            art = generate_art(art_prompt(cover_art, genre), model, steps, _seed(title), factory)
        except Exception as exc:  # any model or GPU failure: fall back to the design
            if log:
                log(f"cover art failed, using a designed cover: {exc}"[:300])
            art = None
        if art is not None:
            kind = "ai"
        elif log and factory is None:
            log("no cover art model (pip install 'diffusers<0.40' accelerate): using a designed cover")
    if art is None:
        art = designed_background(title)
    series_line = series if series else ""
    if series and book_number:
        series_line = f"{series} \u00b7 Book {book_number}"
    image = letter_cover(art, title, author, series_line)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path, "JPEG", quality=92)
    return {"path": str(out_path), "art": kind}
