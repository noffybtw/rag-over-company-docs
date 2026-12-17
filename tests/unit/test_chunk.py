from __future__ import annotations

import pytest

from rag_docs.chunk import MAX_WORDS, chunk_document, chunk_documents
from rag_docs.ingest import Document, Line, Page, read_pdf
from rag_docs.render import render_markdown


def doc(*pages, doc_id="d", title="T"):
    return Document(doc_id, title, tuple(Page(i, tuple(p)) for i, p in enumerate(pages, 1)))


def body(text, new=True):
    return Line(text, 0, new)


def test_chunk_never_spans_pages_and_keeps_the_page_number():
    d = doc([Line("T", 1, True), body("one two")], [body("three four")])
    chunks = chunk_document(d)
    assert [(c.id, c.page) for c in chunks] == [("d-p1-1", 1), ("d-p2-1", 2)]


def test_section_heading_starts_a_chunk_and_carries_onto_the_next_page():
    d = doc(
        [Line("T", 1, True), Line("Rules", 2, True), body("first rule")],
        [body("second rule")],
    )
    chunks = chunk_document(d)
    assert [c.section for c in chunks] == ["", "Rules", "Rules"]
    assert chunks[1].text == "Rules\nfirst rule"
    assert chunks[2].page == 2


def test_wrapped_lines_join_into_one_paragraph():
    d = doc([body("alpha beta"), body("gamma", new=False), body("delta")])
    assert chunk_document(d)[0].text == "alpha beta gamma\ndelta"


def test_size_limit_splits_between_paragraphs():
    paras = [body(" ".join(["w"] * 40)) for _ in range(5)]
    chunks = chunk_document(doc(paras))
    assert len(chunks) == 3
    assert all(len(c.text.split()) <= MAX_WORDS for c in chunks)


def test_cut_table_repeats_its_header_row_in_the_continuation():
    rows = [Line("| City | Meals |", 0, True)] + [
        Line(f"| city{i} | {i} | a b c d e f |", 0, True) for i in range(30)
    ]
    chunks = chunk_document(doc(rows), max_words=60)
    assert len(chunks) > 2
    assert all(c.text.startswith("| City | Meals |") for c in chunks)
    assert sum(c.text.count("| city") for c in chunks) == 30


def test_table_continued_on_next_page_repeats_the_header():
    p1 = [Line("| Name | Value |", 0, True), Line("| a | 1 |", 0, True)]
    p2 = [Line("| b | 2 |", 0, True)]
    chunks = chunk_document(doc(p1, p2))
    assert chunks[1].page == 2 and chunks[1].text == "| Name | Value |\n| b | 2 |"


def test_paragraph_after_a_table_ends_the_header_carry():
    lines = [Line("| H |", 0, True), Line("| r |", 0, True), body("after"), Line("| s |", 0, True)]
    text = chunk_document(doc(lines), max_words=2)[-1].text
    assert text == "| s |"


def test_duplicate_doc_ids_are_refused():
    d = doc([body("x")])
    with pytest.raises(ValueError, match="duplicate chunk ids"):
        chunk_documents([d, d])


def test_real_pdf_chunks_carry_pages_from_the_pdf(tmp_path):
    md = "# Long\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(25))
    chunks = chunk_document(read_pdf(render_markdown(md, tmp_path / "long.pdf")))
    pages = sorted({c.page for c in chunks})
    assert pages == list(range(1, pages[-1] + 1)) and pages[-1] >= 2
    for c in chunks:
        assert c.id.startswith(f"long-p{c.page}-")


def test_corpus_chunk_ids_are_stable(hash_index):
    index, _ = hash_index
    ids = [c.id for c in index.chunks]
    assert len(ids) == len(set(ids)) == 86
    travel = [c for c in index.chunks if c.doc_id == "travel-expenses"]
    assert [c.page for c in travel].count(2) == 4
