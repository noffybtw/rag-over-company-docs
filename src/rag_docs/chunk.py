"""Page-aware chunker: a chunk never spans two pages and always knows its page and section.

Units are paragraphs (lines joined until the next paragraph start), headings and table rows.
A section heading starts a new chunk; units are added until the next one would pass
`max_words`. A table that is cut keeps its header row: the continuation chunk starts with the
first row of the table again, so a row far down the table still carries the column names.
Chunk ids are `<doc_id>-p<page>-<n>` with n counted per page from 1.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ingest import Document

MAX_WORDS = 110


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    title: str
    page: int
    section: str
    text: str

    @property
    def indexed_text(self) -> str:
        """What the search sees: document title and section name in front of the text."""
        return f"{self.title}\n{self.section}\n{self.text}"


@dataclass
class _Unit:
    kind: str  # heading, para, row
    text: str

    @property
    def words(self) -> int:
        return len(self.text.split())


def _units(lines) -> list[_Unit]:
    units: list[_Unit] = []
    for line in lines:
        if line.level > 0:
            units.append(_Unit("heading", line.text))
        elif line.text.startswith("|"):
            units.append(_Unit("row", line.text))
        elif line.starts_paragraph or not units or units[-1].kind != "para":
            units.append(_Unit("para", line.text))
        else:
            units[-1].text += " " + line.text
    return units


def chunk_document(doc: Document, max_words: int = MAX_WORDS) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = ""
    table_header: str | None = None
    for page in doc.pages:
        groups: list[tuple[str, list[str]]] = []  # (section, lines) of each chunk on this page
        buf: list[str] = []
        count = 0
        for unit in _units(page.lines):
            if unit.kind == "heading":
                table_header = None
                if unit.text != doc.title:
                    section = unit.text
                buf, count = [unit.text], unit.words
                groups.append((section, buf))
                continue
            if unit.kind == "row" and table_header is None:
                table_header = unit.text
            elif unit.kind != "row":
                table_header = None
            if not buf or count + unit.words > max_words:
                buf, count = [], 0
                groups.append((section, buf))
            if not count and unit.kind == "row" and unit.text != table_header:
                # continuation of a table cut by size or by a page break: repeat its header
                buf.append(table_header)
                count = len(table_header.split())
            buf.append(unit.text)
            count += unit.words
        for n, (sec, lines) in enumerate(groups, 1):
            chunks.append(
                Chunk(
                    id=f"{doc.doc_id}-p{page.number}-{n}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    page=page.number,
                    section=sec,
                    text="\n".join(lines),
                )
            )
    return chunks


def chunk_documents(docs: list[Document], max_words: int = MAX_WORDS) -> list[Chunk]:
    out: list[Chunk] = []
    for doc in docs:
        out.extend(chunk_document(doc, max_words))
    ids = [c.id for c in out]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate chunk ids: two documents share a file name")
    return out
