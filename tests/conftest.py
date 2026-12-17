from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path

import pytest

from rag_docs.embed import EmbedderError, FastEmbedEmbedder, HashEmbedder
from rag_docs.evaluate import load_questions
from rag_docs.pipeline import build

# urllib3 (pulled in by fastembed) opens a local IPv6 socket at import time to probe support; it
# connects nowhere. Importing it here, before pytest-socket blocks sockets per test, keeps that
# probe from being reported as a blocked socket. Any real connection attempt is still blocked.
with contextlib.suppress(ImportError):
    import urllib3  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "corpus"
QUESTIONS = ROOT / "evals" / "questions.yaml"
CAPTURED = ROOT / "tests" / "fixtures" / "captured"
BAD = ROOT / "tests" / "bad_samples"


def load_captured(name: str) -> dict:
    return json.loads((CAPTURED / name).read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def questions():
    return load_questions(QUESTIONS)


@pytest.fixture(scope="session")
def hash_index(tmp_path_factory):
    """The whole corpus rendered to PDF and indexed with the hash embedder, once per session."""
    embedder = HashEmbedder()
    index = build(CORPUS, tmp_path_factory.mktemp("build-hash"), embedder)
    return index, embedder


@pytest.fixture(scope="session")
def real_index(tmp_path_factory):
    """Same corpus with the local ONNX model. Skips without fastembed or the model cache (CI);
    fails instead when RAG_DOCS_REQUIRE_LOCAL_MODEL=1, so a fenced run cannot skip silently."""
    cache = os.environ.get("RAG_DOCS_MODEL_CACHE")
    required = os.environ.get("RAG_DOCS_REQUIRE_LOCAL_MODEL") == "1"
    try:
        if not cache or not Path(cache).is_dir():
            raise EmbedderError("RAG_DOCS_MODEL_CACHE is not set to a model cache dir")
        embedder = FastEmbedEmbedder(Path(cache))
    except EmbedderError as exc:
        if required:
            pytest.fail(f"local model required but not usable: {exc}")
        pytest.skip(f"local model not available: {exc}")
    index = build(CORPUS, tmp_path_factory.mktemp("build-real"), embedder)
    return index, embedder
