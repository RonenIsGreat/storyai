"""The finished book as text: Markdown and EPUB.

Finalization deletes a book's work tree once its audio is in the library, so
the text would otherwise be lost. :func:`export_manuscript` writes it next to
the MP3s first:

- ``<Title>.md``: the whole book in one Markdown file;
- ``<Title>.epub``: an EPUB 3 e-book (with the cover when there is one).
  Audiobookshelf shows an EPUB in an audiobook's folder as that book's
  e-book.

Scenes are read from ``chapters/chapter_NN.blocks.json`` so scene breaks are
kept; a chapter without one falls back to its ``chapter_NN.md``. Exporting
never stops finalization: a failure is logged and the audiobook is still
finished.
"""

from __future__ import annotations

import json
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional
from xml.sax.saxutils import escape

from .progress import log_event
from .state import RunState

__all__ = ["book_scenes", "markdown_document", "write_epub", "export_manuscript"]

_SCENE_BREAK = "* * *"
_LANGUAGES = {"english": "en", "spanish": "es", "french": "fr", "german": "de", "hebrew": "he"}


def book_scenes(state: RunState, book: int, num_chapters: int) -> List[List[str]]:
    """Each chapter's scenes as prose (paragraphs separated by blank lines)."""
    from .writer import _render_blocks  # late import: writer is heavy

    chapters: List[List[str]] = []
    for number in range(1, num_chapters + 1):
        md_path = state.step_path("write", book, number, "chapter")
        blocks_path = md_path.with_name(f"chapter_{number:02d}.blocks.json")
        scenes: List[str] = []
        try:
            store = json.loads(blocks_path.read_text(encoding="utf-8"))
            keys = sorted((k for k in store if str(k).isdigit()), key=int)
            for key in keys:
                record = store[key]
                if isinstance(record, dict) and isinstance(record.get("blocks"), list):
                    text = _render_blocks(record["blocks"])
                    if text:
                        scenes.append(text)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            scenes = []
        if not scenes and md_path.is_file():
            text = md_path.read_text(encoding="utf-8").strip()
            if text:
                scenes = [text]
        chapters.append(scenes)
    return chapters


def _chapter_heading(number: int, titles: List[str]) -> str:
    title = titles[number - 1].strip() if number <= len(titles) else ""
    return f"Chapter {number}: {title}" if title else f"Chapter {number}"


def markdown_document(meta: Any, chapters: List[List[str]]) -> str:
    """The whole book as one Markdown document."""
    parts = [f"# {meta.title}", ""]
    byline = f"by {meta.author}" if meta.author else ""
    if meta.series and meta.sequence is not None:
        byline += f" · {meta.series}, book {meta.sequence}"
    if byline:
        parts += [f"*{byline.strip(' ·')}*", ""]
    if meta.description:
        parts += [meta.description, ""]
    for number, scenes in enumerate(chapters, start=1):
        parts += [f"## {_chapter_heading(number, meta.chapter_titles)}", ""]
        parts.append(f"\n\n{_SCENE_BREAK}\n\n".join(scenes))
        parts.append("")
    return "\n".join(parts).rstrip() + "\n"


def _paragraphs_xhtml(text: str) -> str:
    """Paragraphs as XHTML; a ``> `` paragraph (a game window) is a blockquote."""
    parts = []
    for paragraph in text.split("\n\n"):
        words = " ".join(paragraph.split())
        if not words:
            continue
        if words.startswith("> "):
            parts.append(f"<blockquote><p>{escape(words[2:])}</p></blockquote>")
        else:
            parts.append(f"<p>{escape(words)}</p>")
    return "\n".join(parts)


def _xhtml(title: str, body: str, lang: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>\n<!DOCTYPE html>\n'
        f'<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="http://www.idpf.org/2007/ops" '
        f'xml:lang="{lang}" lang="{lang}">\n<head><meta charset="utf-8"/>'
        f"<title>{escape(title)}</title>"
        '<link rel="stylesheet" type="text/css" href="style.css"/></head>\n'
        f"<body>\n{body}\n</body>\n</html>\n"
    )


_CSS = """body { font-family: serif; line-height: 1.5; margin: 0 5%; }
h1 { text-align: center; margin: 2em 0 1.5em; font-size: 1.4em; }
p { margin: 0; text-indent: 1.3em; }
h1 + p, hr + p { text-indent: 0; }
hr.scene { border: none; text-align: center; margin: 1.2em 0; }
hr.scene::after { content: "* * *"; }
.title { text-align: center; margin-top: 30%; }
.title p { text-indent: 0; text-align: center; margin: 0.6em 0; }
.cover { text-align: center; margin: 0; padding: 0; }
.cover img { max-width: 100%; max-height: 100%; }
"""


def write_epub(path: Path, meta: Any, chapters: List[List[str]], cover: Optional[Path] = None) -> Path:
    """Write an EPUB 3 file of the book to *path*."""
    lang = _LANGUAGES.get(str(meta.language or "").strip().lower(), "en")
    ident = uuid.uuid5(uuid.NAMESPACE_URL, f"storyai:{meta.author}:{meta.series}:{meta.title}")
    modified = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cover = Path(cover) if cover and Path(cover).is_file() else None

    files: List[tuple] = []  # (name, content, manifest id, media type, properties)
    spine: List[str] = []
    if cover is not None:
        body = '<div class="cover"><img src="cover.jpg" alt="Cover"/></div>'
        files.append(("cover.xhtml", _xhtml(meta.title, body, lang), "cover", "application/xhtml+xml", ""))
        spine.append("cover")
    title_lines = [f"<h1>{escape(meta.title)}</h1>"]
    if meta.series and meta.sequence is not None:
        title_lines.append(f"<p>{escape(meta.series)}, book {meta.sequence}</p>")
    if meta.author:
        title_lines.append(f"<p>{escape(meta.author)}</p>")
    files.append((
        "title.xhtml",
        _xhtml(meta.title, '<div class="title">' + "\n".join(title_lines) + "</div>", lang),
        "titlepage", "application/xhtml+xml", "",
    ))
    spine.append("titlepage")
    nav_items = []
    for number, scenes in enumerate(chapters, start=1):
        heading = _chapter_heading(number, meta.chapter_titles)
        body = f"<h1>{escape(heading)}</h1>\n" + '\n<hr class="scene"/>\n'.join(
            _paragraphs_xhtml(scene) for scene in scenes
        )
        name = f"chapter_{number:02d}.xhtml"
        files.append((name, _xhtml(heading, body, lang), f"ch{number}", "application/xhtml+xml", ""))
        spine.append(f"ch{number}")
        nav_items.append(f'<li><a href="{name}">{escape(heading)}</a></li>')
    nav = _xhtml(
        "Contents",
        '<nav epub:type="toc" id="toc"><h1>Contents</h1><ol>\n'
        + "\n".join(nav_items) + "\n</ol></nav>",
        lang,
    )
    files.append(("nav.xhtml", nav, "nav", "application/xhtml+xml", "nav"))
    files.append(("style.css", _CSS, "css", "text/css", ""))

    manifest = [
        f'<item id="{item_id}" href="{name}" media-type="{media}"'
        + (f' properties="{props}"' if props else "") + "/>"
        for name, _content, item_id, media, props in files
    ]
    if cover is not None:
        manifest.append('<item id="cover-image" href="cover.jpg" media-type="image/jpeg" properties="cover-image"/>')
    metadata = [
        f'<dc:identifier id="bookid">urn:uuid:{ident}</dc:identifier>',
        f"<dc:title>{escape(meta.title)}</dc:title>",
        f"<dc:language>{lang}</dc:language>",
        f'<meta property="dcterms:modified">{modified}</meta>',
    ]
    if meta.author:
        metadata.append(f"<dc:creator>{escape(meta.author)}</dc:creator>")
    if meta.description:
        metadata.append(f"<dc:description>{escape(meta.description)}</dc:description>")
    if meta.series:
        metadata.append(f'<meta property="belongs-to-collection" id="series">{escape(meta.series)}</meta>')
        metadata.append('<meta refines="#series" property="collection-type">series</meta>')
        if meta.sequence is not None:
            metadata.append(f'<meta refines="#series" property="group-position">{meta.sequence}</meta>')
    if cover is not None:
        metadata.append('<meta name="cover" content="cover-image"/>')
    opf = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="bookid">\n'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">\n' + "\n".join(metadata)
        + "\n</metadata>\n<manifest>\n" + "\n".join(manifest)
        + "\n</manifest>\n<spine>\n"
        + "\n".join(f'<itemref idref="{i}"/>' for i in spine)
        + "\n</spine>\n</package>\n"
    )
    container = (
        '<?xml version="1.0" encoding="utf-8"?>\n'
        '<container version="1.0" xmlns="urn:oasis:names:tc:opendocument:xmlns:container">\n'
        '<rootfiles><rootfile full-path="OEBPS/content.opf" '
        'media-type="application/oebps-package+xml"/></rootfiles>\n</container>\n'
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with zipfile.ZipFile(tmp, "w") as epub:
        epub.writestr(zipfile.ZipInfo("mimetype"), "application/epub+zip", compress_type=zipfile.ZIP_STORED)
        epub.writestr("META-INF/container.xml", container, compress_type=zipfile.ZIP_DEFLATED)
        epub.writestr("OEBPS/content.opf", opf, compress_type=zipfile.ZIP_DEFLATED)
        for name, content, *_rest in files:
            epub.writestr(f"OEBPS/{name}", content, compress_type=zipfile.ZIP_DEFLATED)
        if cover is not None:
            epub.write(cover, "OEBPS/cover.jpg", compress_type=zipfile.ZIP_STORED)
    tmp.replace(path)
    return path


def export_manuscript(
    state: RunState, book: int, num_chapters: int, meta: Any, out_dir: Path, base_name: str
) -> List[Path]:
    """Write ``<base_name>.md`` and ``<base_name>.epub`` into *out_dir*.

    Returns the files written; logs and returns what it managed on failure.
    """
    written: List[Path] = []
    try:
        chapters = book_scenes(state, book, num_chapters)
        if not any(chapters):
            log_event(state.root, "manuscript", "no chapter text found; nothing exported", book)
            return written
        md = Path(out_dir) / f"{base_name}.md"
        md.write_text(markdown_document(meta, chapters), encoding="utf-8")
        written.append(md)
        written.append(write_epub(Path(out_dir) / f"{base_name}.epub", meta, chapters, meta.cover))
    except Exception as exc:  # noqa: BLE001 - the audiobook must still be finished
        log_event(state.root, "manuscript", f"export failed: {exc}"[:300], book)
    return written
