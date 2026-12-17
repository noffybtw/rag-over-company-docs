"""Render the Markdown corpus to PDF with PyMuPDF (a small Markdown subset, one layout).

Supported: `# title`, `## section`, paragraphs, `- ` bullets, `| a | b |` table rows (the
`|---|` separator row is dropped), blank lines. Text is wrapped with `pymupdf.get_text_length`
and placed line by line with `Page.insert_text`, so the page a line lands on is decided here and
read back by `ingest`. Sizes are the contract with `ingest.level_of`: title 16 pt, section
12.5 pt, body 10 pt, table rows 9 pt Courier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pymupdf

PAGE_W, PAGE_H = 595, 842  # A4 in points
MARGIN = 56
WIDTH = PAGE_W - 2 * MARGIN


@dataclass(frozen=True)
class Style:
    font: str
    size: float
    leading: float
    gap_before: float


TITLE = Style("hebo", 16, 22, 0)
SECTION = Style("hebo", 12.5, 18, 10)
BODY = Style("helv", 10, 14, 6)
TABLE = Style("cour", 9, 12.5, 6)


def parse_markdown(text: str) -> list[tuple[str, str]]:
    """(kind, text) blocks: kind is title, section, para, bullet or row."""
    blocks: list[tuple[str, str]] = []
    para: list[str] = []

    def flush() -> None:
        if para:
            blocks.append(("para", " ".join(para)))
            para.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            flush()
        elif line.startswith("## "):
            flush()
            blocks.append(("section", line[3:].strip()))
        elif line.startswith("# "):
            flush()
            blocks.append(("title", line[2:].strip()))
        elif line.startswith("|"):
            flush()
            cells = [c.strip() for c in line.strip("|").split("|")]
            if all(set(c) <= set("-: ") for c in cells):
                continue
            blocks.append(("row", "| " + " | ".join(cells) + " |"))
        elif line.startswith("- "):
            flush()
            blocks.append(("bullet", line[2:].strip()))
        else:
            para.append(line)
    flush()
    return blocks


def wrap(text: str, style: Style, width: float) -> list[str]:
    lines: list[str] = []
    current = ""
    for word in text.split():
        trial = f"{current} {word}" if current else word
        if current and pymupdf.get_text_length(trial, style.font, style.size) > width:
            lines.append(current)
            current = word
        else:
            current = trial
    if current:
        lines.append(current)
    return lines


class _Writer:
    def __init__(self, doc: pymupdf.Document):
        self.doc = doc
        self.page = None
        self.y = 0.0

    def new_page(self) -> None:
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        self.y = MARGIN

    def room(self) -> float:
        return PAGE_H - MARGIN - self.y

    def block(self, lines: list[str], style: Style, indent: float = 0, keep: float = 0) -> None:
        """Write lines; a block starting near the page end moves on (keep = extra room it needs)."""
        if self.page is None:
            self.new_page()
        if self.y > MARGIN:
            self.y += style.gap_before
        if self.room() < style.leading + keep:
            self.new_page()
        for line in lines:
            if self.room() < style.leading:
                self.new_page()
            self.y += style.leading
            self.page.insert_text(
                (MARGIN + indent, self.y), line, fontname=style.font, fontsize=style.size
            )


def render_markdown(text: str, out: Path) -> Path:
    """Write one PDF for one Markdown document; returns the path."""
    doc = pymupdf.open()
    w = _Writer(doc)
    title = ""
    prev = ""
    for kind, value in parse_markdown(text):
        if kind == "title":
            title = title or value
            w.block(wrap(value, TITLE, WIDTH), TITLE)
        elif kind == "section":
            w.block(wrap(value, SECTION, WIDTH), SECTION, keep=3 * BODY.leading)
        elif kind == "para":
            w.block(wrap(value, BODY, WIDTH), BODY)
        elif kind == "bullet":
            lines = wrap(value, BODY, WIDTH - 12)
            w.block(["- " + lines[0]], BODY)
            if lines[1:]:
                w.y -= BODY.gap_before  # continuation lines belong to the same bullet
                w.block(lines[1:], BODY, indent=12)
        elif kind == "row":
            lines = wrap(value, TABLE, WIDTH)
            if len(lines) > 1:
                raise ValueError(f"table row wider than the page: {value[:40]!r}")
            # rows of one table follow each other without a paragraph gap
            w.block(lines, _NO_GAP if prev == "row" else TABLE)
        prev = kind
    if w.page is None:
        w.new_page()
    doc.set_metadata(
        {
            "title": title,
            "author": "Quillfeather Freight (fictional company)",
            "creator": "rag_docs.render",
            "producer": "PyMuPDF",
            "creationDate": "",  # no dates: a render does not depend on the clock
            "modDate": "",
        }
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out), garbage=3, deflate=True, no_new_id=True)
    doc.close()
    return out


_NO_GAP = Style(TABLE.font, TABLE.size, TABLE.leading, 0)


def render_corpus(corpus_dir: Path, out_dir: Path) -> list[Path]:
    """Render every corpus/*.md to out_dir/<stem>.pdf (sorted by name); returns the PDF paths."""
    sources = sorted(Path(corpus_dir).glob("*.md"))
    if not sources:
        raise FileNotFoundError(f"no .md files in {corpus_dir}")
    return [
        render_markdown(src.read_text(encoding="utf-8"), Path(out_dir) / f"{src.stem}.pdf")
        for src in sources
    ]
