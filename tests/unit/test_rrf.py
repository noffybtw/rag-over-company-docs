from __future__ import annotations

import pytest

from rag_docs.retrieve import RRF_K, rrf


def test_scores_are_sums_of_reciprocal_ranks():
    fused = dict(rrf([["a", "b"], ["b", "c"]]))
    assert fused["a"] == pytest.approx(1 / (RRF_K + 1))
    assert fused["b"] == pytest.approx(1 / (RRF_K + 2) + 1 / (RRF_K + 1))
    assert fused["c"] == pytest.approx(1 / (RRF_K + 2))


def test_an_id_in_both_lists_beats_the_top_of_one_list():
    assert [cid for cid, _ in rrf([["a", "b", "c"], ["x", "y", "b"]])][0] == "b"


def test_each_list_counts_an_id_only_in_the_second_list_is_kept():
    ids = [cid for cid, _ in rrf([["a", "b"], ["z"]])]
    assert "z" in ids
    assert ids.index("z") < ids.index("b")


def test_second_list_moves_the_order():
    first_only = [cid for cid, _ in rrf([["a", "b", "c"]])]
    both = [cid for cid, _ in rrf([["a", "b", "c"], ["b", "c", "a"]])]
    assert first_only == ["a", "b", "c"]
    assert both[0] == "b"


def test_ties_break_by_best_rank_then_id():
    # a and x tie on score (rank 1 in one list each); same best rank, so by id
    assert [cid for cid, _ in rrf([["x"], ["a"]])] == ["a", "x"]


def test_k_changes_the_scores():
    assert rrf([["a"]], k=0)[0][1] == pytest.approx(1.0)
    assert rrf([["a"]], k=10)[0][1] == pytest.approx(1 / 11)


def test_empty_lists():
    assert rrf([]) == [] and rrf([[], []]) == []
