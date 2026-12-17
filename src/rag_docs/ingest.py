"""Read PDFs into pages of text lines with PyMuPDF (`Page.get_text("dict")`).

Each line keeps its page number, a heading level read from the font size and a flag for "starts
a new paragraph" read from the vertical gap to the line above. Nothing is guessed across pages.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf


class IngestError(ValueError):
    """A PDF could not be read; the message is one line and names the file only."""


@dataclass(frozen=True)
class Line:
    text: str
    level: int  # 0 body, 1 document title, 2 section heading
    starts_paragraph: bool


@dataclass(frozen=True)
class Page:
    number: int  # 1-based
    lines: tuple[Line, ...]


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    pages: tuple[Page, ...]


def level_of(size: float) -> int:
    """Font size to heading level; matches the sizes in render.py (16 / 12.5 / 10 / 9 pt)."""
    if size >= 15:
        return 1
    if size >= 12:
        return 2
    return 0


PARAGRAPH_GAP = 1.45  # pitch to the line above / this line's height: above it, a new paragraph


def _page_lines(page: pymupdf.Page) -> tuple[Line, ...]:
    out: list[Line] = []
    prev_top = None
    prev_level = 0
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            spans = line["spans"]
            text = "".join(s["text"] for s in spans).strip()
            if not text:
                continue
            size = max(s["size"] for s in spans)
            top, bottom = line["bbox"][1], line["bbox"][3]
            height = max(bottom - top, 1.0)
            gap_new = prev_top is None or (top - prev_top) > PARAGRAPH_GAP * height
            level = level_of(size)
            starts = gap_new or prev_level > 0 or level > 0 or text.startswith(("- ", "|"))
            out.append(Line(text, level, bool(starts)))
            prev_top, prev_level = top, level
    return tuple(out)


def read_pdf(path: Path) -> Document:
    path = Path(path)
    try:
        doc = pymupdf.open(str(path))
    except Exception as exc:  # PyMuPDF raises its own types for broken files
        raise IngestError(f"cannot read {path.name}: {type(exc).__name__}") from None
    try:
        if not doc.is_pdf:
            raise IngestError(f"cannot read {path.name}: not a PDF")
        pages = tuple(Page(i + 1, _page_lines(p)) for i, p in enumerate(doc))
    finally:
        doc.close()
    title = next((ln.text for p in pages for ln in p.lines if ln.level == 1), path.stem)
    return Document(path.stem, title, pages)


def read_pdfs(pdf_dir: Path) -> list[Document]:
    paths = sorted(Path(pdf_dir).glob("*.pdf"))
    if not paths:
        raise IngestError(f"no PDF files in {Path(pdf_dir).name}")
    return [read_pdf(p) for p in paths]
