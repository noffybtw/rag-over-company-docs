from __future__ import annotations

import pytest
from conftest import CORPUS

from rag_docs.ingest import IngestError, level_of, read_pdf, read_pdfs
from rag_docs.render import parse_markdown, render_corpus, render_markdown

SAMPLE = """# Sample Policy

First paragraph line one
continues here.

## Rules

- one bullet
| A | B |
|---|---|
| x | y |
"""


def test_parse_markdown_kinds_and_table_separator_dropped():
    kinds = parse_markdown(SAMPLE)
    assert kinds == [
        ("title", "Sample Policy"),
        ("para", "First paragraph line one continues here."),
        ("section", "Rules"),
        ("bullet", "one bullet"),
        ("row", "| A | B |"),
        ("row", "| x | y |"),
    ]


def test_table_row_wider_than_the_page_is_refused(tmp_path):
    wide = "# T\n\n| " + " | ".join(["column text"] * 12) + " |\n"
    with pytest.raises(ValueError, match="wider than the page"):
        render_markdown(wide, tmp_path / "t.pdf")


def test_round_trip_keeps_levels_text_and_paragraph_starts(tmp_path):
    doc = read_pdf(render_markdown(SAMPLE, tmp_path / "sample.pdf"))
    assert doc.doc_id == "sample" and doc.title == "Sample Policy"
    lines = doc.pages[0].lines
    assert [(ln.text, ln.level) for ln in lines][:3] == [
        ("Sample Policy", 1),
        ("First paragraph line one continues here.", 0),
        ("Rules", 2),
    ]
    assert all(ln.starts_paragraph for ln in lines)


def test_long_document_flows_onto_numbered_pages(tmp_path):
    body = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(30))
    doc = read_pdf(render_markdown("# Long\n\n" + body, tmp_path / "long.pdf"))
    assert len(doc.pages) >= 3
    assert [p.number for p in doc.pages] == list(range(1, len(doc.pages) + 1))
    first_words = [p.lines[0].text.split()[0] for p in doc.pages]
    assert first_words[0] == "Long"


def test_wrapped_paragraph_lines_continue_the_paragraph(tmp_path):
    doc = read_pdf(render_markdown("# T\n\n" + "alpha " * 80, tmp_path / "w.pdf"))
    body = [ln for ln in doc.pages[0].lines if ln.level == 0]
    assert len(body) > 1
    assert body[0].starts_paragraph and not any(ln.starts_paragraph for ln in body[1:])


def test_level_of_matches_render_sizes():
    assert [level_of(s) for s in (16, 12.5, 10, 9)] == [1, 2, 0, 0]


def test_broken_pdf_is_one_line_error_naming_the_file(tmp_path):
    bad = tmp_path / "broken.pdf"
    bad.write_bytes(b"%PDF-1.7\nthis is not a pdf body")
    with pytest.raises(IngestError) as err:
        read_pdf(bad)
    assert "broken.pdf" in str(err.value) and "\n" not in str(err.value)
    assert str(tmp_path) not in str(err.value)


def test_empty_dir_has_no_pdfs(tmp_path):
    with pytest.raises(IngestError, match="no PDF files"):
        read_pdfs(tmp_path)


def test_corpus_renders_twelve_documents_and_one_runs_onto_page_two(tmp_path):
    paths = render_corpus(CORPUS, tmp_path)
    assert len(paths) == 12
    pages = {p.stem: len(read_pdf(p).pages) for p in paths}
    assert pages["travel-expenses"] == 2
