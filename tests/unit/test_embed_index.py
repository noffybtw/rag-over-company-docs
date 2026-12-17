from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pytest

from rag_docs.chunk import Chunk
from rag_docs.embed import EmbedderError, HashEmbedder, get_embedder
from rag_docs.index import Index, IndexFileError, build_index, fts_query


def chunk(cid, text, page=1):
    return Chunk(cid, "doc", "Doc", page, "Section", text)


def test_hash_vectors_are_unit_length_and_deterministic():
    e = HashEmbedder()
    v = e.embed_documents(["paid annual leave", "laptop lost on a train"])
    assert v.shape == (2, e.dim) and v.dtype == np.float32
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    assert np.array_equal(v[0], e.embed_query("paid annual leave"))
    assert e.embed_documents([]).shape == (0, e.dim)


def test_hash_vectors_equal_across_interpreters_with_different_hash_seeds():
    code = (
        "from rag_docs.embed import HashEmbedder;"
        "print(HashEmbedder().embed_query('meal allowance in Lisbon').tobytes().hex())"
    )
    outs = set()
    for seed in ("1", "2", "3"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        outs.add(
            subprocess.run(
                [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
            ).stdout
        )
    assert len(outs) == 1


def test_unknown_embedder_and_missing_cache_are_errors():
    with pytest.raises(EmbedderError, match="unknown embedder"):
        get_embedder("word2vec")
    with pytest.raises(EmbedderError, match="--model-cache"):
        get_embedder("fastembed")


def test_fts_query_drops_stopwords_and_quotes_terms():
    assert fts_query('What is the "meal" allowance - in Lisbon?') == (
        '"meal" OR "allowance" OR "lisbon"'
    )
    assert fts_query("what is it?") == ""


def test_index_round_trip_and_search(tmp_path):
    chunks = [chunk("a", "annual leave days"), chunk("b", "laptop lost train"), chunk("c", "x")]
    built = build_index(tmp_path / "i.sqlite", chunks, HashEmbedder())
    index = Index(built.path)
    assert [c.id for c in index.chunks] == ["a", "b", "c"]
    assert index.bm25("lost laptop", 5)[0][0] == "b"
    assert index.bm25("AND OR NOT ( ) * :", 5) == []
    q = HashEmbedder().embed_query(chunks[0].indexed_text)
    assert index.dense(q, 2)[0] == ("a", pytest.approx(1.0, abs=1e-5))
    assert len(index.dense(q, 10)) == 3


def test_existing_index_file_is_never_overwritten(tmp_path):
    path = tmp_path / "i.sqlite"
    path.write_bytes(b"keep me")
    with pytest.raises(IndexFileError, match="exists"):
        build_index(path, [chunk("a", "x")], HashEmbedder())
    assert path.read_bytes() == b"keep me"


def test_index_built_with_another_embedder_is_refused(tmp_path):
    index = build_index(tmp_path / "i.sqlite", [chunk("a", "x")], HashEmbedder(dim=64))
    with pytest.raises(IndexFileError, match="rebuild"):
        index.check_embedder(HashEmbedder())
    with pytest.raises(IndexFileError, match="no index file"):
        Index(tmp_path / "missing.sqlite")
