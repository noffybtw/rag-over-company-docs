"""Retrieval: BM25 (FTS5), dense (cosine) and hybrid = reciprocal rank fusion of both lists."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from .embed import Embedder
from .index import Index

METHODS = ("bm25", "dense", "hybrid")
RRF_K = 60  # the constant of Cormack et al. (2009); damps the weight of the very top ranks
CANDIDATES = 50  # depth of each list that goes into the fusion


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    rank: int  # 1-based
    score: float


def rrf(lists: Sequence[Sequence[str]], k: int = RRF_K) -> list[tuple[str, float]]:
    """Fuse ranked id lists: score(id) = sum over lists of 1 / (k + rank). Best first.

    Ties are broken by the best single rank, then by the id, so the order never depends on
    dict or set order.
    """
    scores: dict[str, float] = {}
    best: dict[str, int] = {}
    for ranked in lists:
        for rank, cid in enumerate(ranked, 1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            best[cid] = min(best.get(cid, rank), rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], best[kv[0]], kv[0]))


def ranked_ids(index: Index, embedder: Embedder, question: str, method: str, depth: int):
    """Ids best first, up to depth. Hybrid always fuses the top CANDIDATES of each list, so the
    eval and the answer pipeline rank the same way."""
    if method == "bm25":
        return [cid for cid, _ in index.bm25(question, depth)]
    if method == "dense":
        return [cid for cid, _ in index.dense(embedder.embed_query(question), depth)]
    if method == "hybrid":
        return [cid for cid, _ in fuse(index, embedder, question)][:depth]
    raise ValueError(f"unknown method {method!r} ({', '.join(METHODS)})")


def fuse(index: Index, embedder: Embedder, question: str) -> list[tuple[str, float]]:
    return rrf(
        [
            ranked_ids(index, embedder, question, "bm25", CANDIDATES),
            ranked_ids(index, embedder, question, "dense", CANDIDATES),
        ]
    )


def search(index: Index, embedder: Embedder, question: str, method: str = "hybrid", k: int = 5):
    index.check_embedder(embedder)
    if method == "hybrid":
        pairs = fuse(index, embedder, question)[:k]
    elif method == "bm25":
        pairs = index.bm25(question, k)
    elif method == "dense":
        pairs = index.dense(embedder.embed_query(question), k)
    else:
        raise ValueError(f"unknown method {method!r} ({', '.join(METHODS)})")
    return [Hit(cid, i, s) for i, (cid, s) in enumerate(pairs, 1)]
