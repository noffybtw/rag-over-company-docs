"""The real local model (BAAI/bge-small-en-v1.5, ONNX, through fastembed). Marked local_model:
skipped where fastembed or the model cache is missing (CI); run in the fenced host run, offline."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import ROOT

from rag_docs.evaluate import evaluate, write_eval
from rag_docs.retrieve import search

pytestmark = pytest.mark.local_model


def test_model_loads_from_the_cache_offline_with_384_dims(real_index):
    index, embedder = real_index
    assert embedder.name == "fastembed:BAAI/bge-small-en-v1.5" and embedder.dim == 384
    v = embedder.embed_documents(["paid annual leave", "lost laptop"])
    assert v.shape == (2, 384) and np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-5)
    assert index.embedder_name == embedder.name


def test_dense_finds_a_paraphrase(real_index):
    index, embedder = real_index
    hits = search(index, embedder, "How many vacation days do I get?", "dense", 5)
    assert "annual-leave-p1-2" in [h.chunk_id for h in hits]


def test_bad_sample_split_table_rows_in_top_five_real_model(real_index, questions):
    index, embedder = real_index
    for q in [q for q in questions if "table" in q.tags and q.id.startswith("travel-")]:
        ids = [h.chunk_id for h in search(index, embedder, q.question, "hybrid", 5)]
        assert q.gold[0] in ids, q.id


def test_real_model_numbers_equal_the_committed_raw_files(real_index, questions, tmp_path):
    dirs = sorted((ROOT / "results").glob("*-retrieval-bge-small"))
    if not dirs:
        pytest.skip("no committed results/*-retrieval-bge-small yet (added in the results commit)")
    index, embedder = real_index
    rows, summary = evaluate(index, embedder, questions)
    for fresh in write_eval(tmp_path, rows, summary):
        assert fresh.read_bytes() == (dirs[-1] / fresh.name).read_bytes(), fresh.name
