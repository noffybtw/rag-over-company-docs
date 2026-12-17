"""Retrieval with the hash embedder (no model): metric maths, method wiring, pinned raw results."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import ROOT

from rag_docs.evaluate import evaluate, recall_at_k, reciprocal_rank, write_eval
from rag_docs.retrieve import CANDIDATES, ranked_ids, search


def test_recall_and_reciprocal_rank():
    assert recall_at_k(["a", "b", "c"], ["c", "z"], 2) == 0.0
    assert recall_at_k(["a", "b", "c"], ["c", "z"], 3) == 0.5
    assert reciprocal_rank(["a", "b", "c"], ["c"]) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a"], ["c"]) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], [], 5)


def test_bm25_finds_an_exact_term(hash_index):
    index, embedder = hash_index
    hits = search(index, embedder, "USB storage devices", "bm25", 3)
    assert hits[0].chunk_id == "it-security-p1-4" and hits[0].rank == 1


def test_each_method_returns_k_ranked_hits(hash_index):
    index, embedder = hash_index
    for method in ("bm25", "dense", "hybrid"):
        hits = search(index, embedder, "paid annual leave days per year", method, 5)
        assert [h.rank for h in hits] == [1, 2, 3, 4, 5]
        assert len({h.chunk_id for h in hits}) == 5
    with pytest.raises(ValueError):
        search(index, embedder, "x", "fuzzy", 5)


def test_hybrid_fuses_both_candidate_lists(hash_index):
    index, embedder = hash_index
    q = "Who approves a business class flight?"
    bm = ranked_ids(index, embedder, q, "bm25", CANDIDATES)
    de = ranked_ids(index, embedder, q, "dense", CANDIDATES)
    hy = ranked_ids(index, embedder, q, "hybrid", 500)
    assert set(hy) == set(bm) | set(de)
    assert set(de) - set(bm), "the question must have dense-only candidates"


def test_eval_summary_counts_only_answerable_questions(hash_index, questions):
    index, embedder = hash_index
    rows, summary = evaluate(index, embedder, questions)
    assert summary["questions"] == 40 and summary["scored"] == 34 and len(rows) == 40
    assert set(summary["methods"]) == {"bm25", "dense", "hybrid"}
    assert all("bm25_recall" not in r for r in rows if not r["answerable"])


def _committed(pattern: str) -> Path:
    dirs = sorted((ROOT / "results").glob(pattern))
    if not dirs:
        pytest.skip(f"no committed results/{pattern} yet (added in the results commit)")
    return dirs[-1]


def test_hash_retrieval_numbers_equal_the_committed_raw_files(hash_index, questions, tmp_path):
    raw = _committed("*-retrieval-hash")
    index, embedder = hash_index
    rows, summary = evaluate(index, embedder, questions)
    for fresh in write_eval(tmp_path, rows, summary):
        assert fresh.read_bytes() == (raw / fresh.name).read_bytes(), fresh.name
