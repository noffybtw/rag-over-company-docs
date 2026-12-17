"""The card's bad samples. (1) a question whose answer is not in the corpus must end in a refusal,
and a reply citing a chunk id outside the retrieved set fails the check. (2) a table split across
chunks: the gold chunk of a row far down the table must still be in the top five."""

from __future__ import annotations

from conftest import BAD

from rag_docs.answer import ask, fake_answerer
from rag_docs.providers import FakeProvider
from rag_docs.retrieve import search


def top_chunks(index, embedder, question, k=5):
    return [index.by_id[h.chunk_id] for h in search(index, embedder, question, "hybrid", k)]


def test_bad_sample_unanswerable_question_is_refused(hash_index, questions):
    index, embedder = hash_index
    provider = FakeProvider(fake_answerer())
    for q in (q for q in questions if not q.answerable):
        row = ask(provider, q.question, top_chunks(index, embedder, q.question), q.id)
        assert row["refused"] and row["citations"] == [], q.id


def test_bad_sample_reply_citing_a_chunk_not_retrieved_fails_and_is_refused(hash_index):
    index, embedder = hash_index
    bad_reply = (BAD / "reply_cites_unknown_chunk.json").read_text()
    question = "What is the policy on bringing pets to the office?"
    chunks = top_chunks(index, embedder, question)
    row = ask(FakeProvider(lambda s, u: bad_reply), question, chunks)
    assert row["refused"] and not row["accepted"]
    assert row["problems"] == ["cites 'pets-policy-p1-1', which is not among the retrieved chunks"]
    assert "dogs" not in row["answer"]


def test_bad_sample_reply_citing_a_real_chunk_that_was_not_retrieved_fails(hash_index):
    index, embedder = hash_index
    question = "What is the minimum length of a password?"
    chunks = top_chunks(index, embedder, question)
    outside = next(c.id for c in index.chunks if c.id not in {x.id for x in chunks})
    text = f'{{"answer": "x", "citations": ["{outside}"], "refused": false}}'
    row = ask(FakeProvider(lambda s, u: text), question, chunks)
    assert row["refused"] and outside in row["problems"][0]


def test_bad_sample_split_table_rows_are_retrieved_in_top_five_bm25(hash_index, questions):
    """With the hash stand-in only BM25 is a fair check (hash dense is lexical noise); the hybrid
    check with the real model is tests/local_model/test_fastembed.py."""
    index, embedder = hash_index
    table_qs = [q for q in questions if "table" in q.tags and q.id.startswith("travel-")]
    assert len(table_qs) == 4
    for q in table_qs:
        gold = index.by_id[q.gold[0]]
        assert gold.text.startswith("| City |"), "the gold chunk is a continuation of the table"
        ids = [h.chunk_id for h in search(index, embedder, q.question, "bm25", 5)]
        assert q.gold[0] in ids, q.id
