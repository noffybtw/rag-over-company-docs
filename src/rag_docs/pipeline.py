"""Markdown corpus -> PDFs -> pages -> chunks -> one SQLite index, in a build dir of its own."""

from __future__ import annotations

from pathlib import Path

from .chunk import MAX_WORDS, Chunk, chunk_documents
from .embed import Embedder
from .index import Index, build_index
from .ingest import read_pdfs
from .render import render_corpus

INDEX_NAME = "index.sqlite"


def chunks_from_pdfs(pdf_dir: Path, max_words: int = MAX_WORDS) -> list[Chunk]:
    return chunk_documents(read_pdfs(pdf_dir), max_words)


def build(corpus_dir: Path, build_dir: Path, embedder: Embedder) -> Index:
    """Render corpus/*.md into build_dir/pdf, index them into build_dir/index.sqlite.

    build_dir must not hold an index yet (nothing is overwritten or removed).
    """
    build_dir = Path(build_dir)
    pdf_dir = build_dir / "pdf"
    render_corpus(Path(corpus_dir), pdf_dir)
    return build_index(build_dir / INDEX_NAME, chunks_from_pdfs(pdf_dir), embedder)
