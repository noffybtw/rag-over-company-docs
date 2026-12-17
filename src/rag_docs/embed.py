"""Embedders: `HashEmbedder` (deterministic, no model, used by tests and CI) and
`FastEmbedEmbedder` (a local ONNX model through fastembed, the optional `[local-model]` extra).

Both return L2-normalised float32 rows, so a dot product is the cosine similarity.
"""

from __future__ import annotations

import hashlib
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

WORD = re.compile(r"[a-z0-9]+")
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class EmbedderError(RuntimeError):
    """The embedder cannot run (extra not installed, model not in the cache)."""


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...


def normalise(rows: np.ndarray) -> np.ndarray:
    rows = np.asarray(rows, dtype=np.float32)
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return rows / norms


class HashEmbedder:
    """Feature hashing of words and word pairs into `dim` buckets, signed, then normalised.

    blake2b keys the buckets, so the vectors are the same in every process and under every
    PYTHONHASHSEED. It is a lexical stand-in for a model: good enough to test the dense and hybrid
    code paths, not a measure of semantic search.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _features(self, text: str) -> list[str]:
        words = WORD.findall(text.lower())
        return words + [f"{a}_{b}" for a, b in zip(words, words[1:], strict=False)]

    def _vector(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat in self._features(text):
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            vec[value % self.dim] += 1.0 if (value >> 63) & 1 else -1.0
        return vec

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalise(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return self.embed_documents([text])[0]


class FastEmbedEmbedder:
    """fastembed `TextEmbedding` on onnxruntime, loaded from a local cache only.

    `local_files_only=True` and `HF_HUB_OFFLINE=1` make fastembed read the cache and never
    download; a missing model is an EmbedderError, not a network call.
    """

    def __init__(self, cache_dir: Path, model_name: str = DEFAULT_MODEL, threads: int | None = 1):
        os.environ["HF_HUB_OFFLINE"] = "1"
        try:
            from fastembed import TextEmbedding
        except ImportError:
            raise EmbedderError(
                "fastembed is not installed: pip install -e '.[local-model]'"
            ) from None
        try:
            self._model = TextEmbedding(
                model_name=model_name,
                cache_dir=str(cache_dir),
                threads=threads,
                local_files_only=True,
            )
        except Exception as exc:  # fastembed raises ValueError or hub errors for a missing model
            raise EmbedderError(
                f"model {model_name} not found in the cache dir: {type(exc).__name__}"
            ) from None
        self.dim = int(self._model.embedding_size)
        self.name = f"fastembed:{model_name}"

    def embed_documents(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalise(np.stack(list(self._model.passage_embed(list(texts)))))

    def embed_query(self, text: str) -> np.ndarray:
        return normalise(np.stack(list(self._model.query_embed(text))))[0]


def get_embedder(name: str, cache_dir: Path | None = None) -> Embedder:
    if name == "hash":
        return HashEmbedder()
    if name == "fastembed":
        if cache_dir is None:
            raise EmbedderError("--model-cache is required with --embedder fastembed")
        return FastEmbedEmbedder(Path(cache_dir))
    raise EmbedderError(f"unknown embedder {name!r} (hash or fastembed)")
