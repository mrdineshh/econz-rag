"""
src/ingestion/docx_to_markdown.py

Turns a Word (.docx), PowerPoint (.pptx) or plain text (.txt) file into a Markdown source, in the same shape pdf_to_markdown returns,
so it goes through the same upload. No model is used: the text is read from the file itself.

Copied: headings, paragraphs, bulleted and numbered lists, tables. NOT copied: pictures, text boxes, headers, footers, footnotes and
comments. The old binary .doc format is not supported (save it as .docx).
"""
from __future__ import annotations

import io
import re
import zipfile
from typing import Any, Dict, List, Optional, Tuple

from src.ingestion.pdf_to_markdown import PdfError, suggest_header, tidy_empty_sections

MAX_DOCX_BYTES = 10_000_000
MAX_UNPACKED_BYTES = 80_000_000          # a .docx is a zip: refuse one that would unpack into something enormous

_NOT_COPIED = "Pictures, text boxes, headers, footers and footnotes are not copied from Word files. Compare with the original."
_HEADING_RE = re.compile(r"^heading (\d)", re.I)


class DocError(PdfError):
    """The Word file cannot be converted. The message is safe to show to the administrator."""


def _open(data: bytes) -> Any:
    if data[:4] == b"\xd0\xcf\x11\xe0":
        raise DocError("This is an old-format .doc file (or a password protected one). Open it in Word, use Save As, choose .docx, "
                       "and attach that.")
    if len(data) > MAX_DOCX_BYTES:
        raise DocError(f"The Word file is {len(data) / 1e6:.1f} MB; the limit is {MAX_DOCX_BYTES / 1e6:.0f} MB.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(info.file_size for info in archive.infolist()) > MAX_UNPACKED_BYTES:
                raise DocError("The Word file is too large once unpacked.")
        from docx import Document
        return Document(io.BytesIO(data))
    except DocError:
        raise
    except Exception as exc:
        raise DocError(f"This is not a readable Word (.docx) file ({type(exc).__name__}).") from exc


def _blocks(document: Any) -> List[Tuple[str, int, str]]:
    """The body in reading order as (kind, level, text); kind is 'title', 'heading', 'item', 'text' or 'table'."""
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    out: List[Tuple[str, int, str]] = []
    for child in document.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            paragraph = Paragraph(child, document)
            text = " ".join(paragraph.text.split())
            if not text:
                continue
            style = (paragraph.style.name or "") if paragraph.style is not None else ""
            heading = _HEADING_RE.match(style)
            numbered = child.pPr is not None and child.pPr.numPr is not None
            if style.lower() == "title":
                out.append(("title", 0, text))
            elif heading:
                out.append(("heading", int(heading.group(1)), text))
            elif numbered or style.lower().startswith("list"):
                out.append(("item", 0, text))
            else:
                out.append(("text", 0, text))
        elif tag == "tbl":
            rows = [[" ".join(cell.text.split()).replace("|", "/") for cell in row.cells] for row in Table(child, document).rows]
            if rows:
                width = max(len(r) for r in rows)
                rows = [r + [""] * (width - len(r)) for r in rows]
                lines = ["| " + " | ".join(r) + " |" for r in rows]
                lines.insert(1, "| " + " | ".join(["---"] * width) + " |")
                out.append(("table", 0, "\n".join(lines)))
    return out


def to_markdown(blocks: List[Tuple[str, int, str]], fallback_title: str) -> str:
    """One '# ' title, then '## ' sections: the document's highest heading level becomes '## '. Text before it goes in 'Introduction'."""
    title = next((text for kind, _level, text in blocks if kind == "title"), "") or fallback_title
    levels = [level for kind, level, _text in blocks if kind == "heading"]
    top = min(levels) if levels else 1
    lines: List[str] = [f"# {title}"]
    in_section, previous = False, ""
    for kind, level, text in blocks:
        if kind == "title":
            continue
        if kind == "heading":
            lines += ["", "#" * min(6, 2 + level - top) + f" {text}"]
            in_section = in_section or level == top
        else:
            if not in_section:                                   # text with no section above it would not be searchable
                lines += ["", "## Introduction" if levels else f"## {title}"]
                in_section = True
                previous = ""
            if not (kind == "item" and previous == "item"):
                lines.append("")
            lines.append(f"- {text}" if kind == "item" else text)
        previous = kind
    return "\n".join(lines).strip() + "\n"


def convert(data: bytes, filename: str, industry_label: str = "", client: Optional[Any] = None) -> Dict[str, Any]:
    """The same result shape as pdf_to_markdown.convert (`pages` is None: a Word file has no fixed page count). Stores nothing."""
    blocks = _blocks(_open(data))
    if sum(len(text) for _kind, _level, text in blocks) < 40:
        raise DocError("The Word file has almost no text (it may be pictures of pages). Attach it as a PDF instead.")
    markdown = tidy_empty_sections(to_markdown(blocks, re.sub(r"[-_]+", " ", filename.rsplit(".", 1)[0]).strip()))
    return {"markdown": markdown, "header": suggest_header(markdown, filename, industry_label),
            "fidelity": {"status": "review", "precision": None, "coverage": None, "unsupported_numbers": [], "unknown_words": [],
                         "reasons": [_NOT_COPIED]},
            "pages": None, "retried": False, "repairs": []}


# -- PowerPoint and plain text -------------------------------------------------

_SLIDES_NOT_COPIED = "Pictures, charts and speaker notes are not copied from presentations."


def _result(markdown: str, filename: str, industry_label: str, pages: Optional[int], notes: List[str]) -> Dict[str, Any]:
    return {"markdown": markdown, "header": suggest_header(markdown, filename, industry_label),
            "fidelity": {"status": "review" if notes else "ok", "precision": None, "coverage": None, "unsupported_numbers": [],
                         "unknown_words": [], "reasons": notes},
            "pages": pages, "retried": False, "repairs": []}


def _name_title(filename: str) -> str:
    return re.sub(r"[-_]+", " ", filename.rsplit(".", 1)[0]).strip() or "Document"


def convert_pptx(data: bytes, filename: str, industry_label: str = "", client: Optional[Any] = None) -> Dict[str, Any]:
    """One '## ' section per slide, named after the slide's title; text boxes and tables in reading order."""
    if data[:4] == b"\xd0\xcf\x11\xe0":
        raise DocError("This is an old-format .ppt file. Open it, use Save As, choose .pptx, and attach that.")
    if len(data) > MAX_DOCX_BYTES:
        raise DocError(f"The presentation is {len(data) / 1e6:.1f} MB; the limit is {MAX_DOCX_BYTES / 1e6:.0f} MB.")
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(info.file_size for info in archive.infolist()) > MAX_UNPACKED_BYTES:
                raise DocError("The presentation is too large once unpacked.")
        from pptx import Presentation
        slides = list(Presentation(io.BytesIO(data)).slides)
    except DocError:
        raise
    except Exception as exc:
        raise DocError(f"This is not a readable PowerPoint (.pptx) file ({type(exc).__name__}).") from exc

    lines = [f"# {_name_title(filename)}"]
    for number, slide in enumerate(slides, 1):
        title_shape = slide.shapes.title
        title = " ".join((title_shape.text if title_shape is not None else "").split()) or f"Slide {number}"
        body: List[str] = []
        for shape in slide.shapes:
            if title_shape is not None and shape.shape_id == title_shape.shape_id:
                continue
            if shape.has_text_frame:
                body += [f"- {' '.join(p.text.split())}" for p in shape.text_frame.paragraphs if p.text.strip()]
            elif getattr(shape, "has_table", False):
                rows = [[" ".join(c.text.split()).replace("|", "/") for c in row.cells] for row in shape.table.rows]
                if rows:
                    body += ["", "| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * len(rows[0])) + " |"]
                    body += ["| " + " | ".join(r) + " |" for r in rows[1:]]
        if body:
            lines += ["", f"## {title}", ""] + body
    markdown = "\n".join(lines).strip() + "\n"
    if "\n## " not in markdown:
        raise DocError("The presentation has almost no text (it may be pictures). Save it as a PDF and attach that.")
    return _result(markdown, filename, industry_label, len(slides), [_SLIDES_NOT_COPIED])


def convert_txt(data: bytes, filename: str, industry_label: str = "", client: Optional[Any] = None) -> Dict[str, Any]:
    """Plain text: kept as it is under one '## ' heading, unless it already uses Markdown headings."""
    if len(data) > MAX_DOCX_BYTES:
        raise DocError(f"The text file is {len(data) / 1e6:.1f} MB; the limit is {MAX_DOCX_BYTES / 1e6:.0f} MB.")
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            text = data.decode(encoding).strip()
            break
        except UnicodeDecodeError:
            continue
    else:
        raise DocError("The text file could not be read. Save it as UTF-8 and attach it again.")
    if len(text) < 40:
        raise DocError("The text file has almost no text.")
    title = _name_title(filename)
    if re.search(r"^## ", text, re.M):
        markdown = text if text.startswith("# ") else f"# {title}\n\n{text}"
    else:
        markdown = f"# {title}\n\n## {title}\n\n{text}"
    return _result(markdown.strip() + "\n", filename, industry_label, None, [])