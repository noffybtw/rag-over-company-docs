"""One SQLite file holds the chunks, an FTS5 table (BM25) and the vectors as float32 BLOBs.

Dense search is brute-force cosine over all rows with numpy: exact, and fine at this corpus size
(about a hundred chunks); a vector database would add a service and an approximation.
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import numpy as np

from .chunk import Chunk
from .embed import Embedder

SCHEMA = """
CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE chunks(
  rowid INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, doc_id TEXT NOT NULL, title TEXT NOT NULL,
  page INTEGER NOT NULL, section TEXT NOT NULL, text TEXT NOT NULL);
CREATE VIRTUAL TABLE chunks_fts USING fts5(body, tokenize='porter unicode61');
CREATE TABLE vectors(rowid INTEGER PRIMARY KEY, vec BLOB NOT NULL);
"""
TERM = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    TERM.findall(
        "a an and are as at be by can do does for from has have how i if in is it me my of on or "
        "our should the their there this to was we what when where which who why will with you your"
    )
)


class IndexFileError(RuntimeError):
    """The index file is missing, already exists or was built with another embedder."""


def fts_query(text: str) -> str:
    """Question -> FTS5 query: every non-stopword term quoted, joined with OR (BM25 ranks them)."""
    terms = [t for t in TERM.findall(text.lower()) if t not in STOPWORDS]
    seen = list(dict.fromkeys(terms))
    return " OR ".join(f'"{t}"' for t in seen)


def build_index(path: Path, chunks: list[Chunk], embedder: Embedder) -> Index:
    path = Path(path)
    if path.exists():
        raise IndexFileError(f"index {path.name} exists; write a new file instead")
    path.parent.mkdir(parents=True, exist_ok=True)
    vectors = embedder.embed_documents([c.indexed_text for c in chunks])
    con = sqlite3.connect(path)
    try:
        con.executescript(SCHEMA)
        con.executemany(
            "INSERT INTO meta VALUES (?, ?)",
            [("embedder", embedder.name), ("dim", str(embedder.dim)), ("chunks", str(len(chunks)))],
        )
        for rowid, (c, vec) in enumerate(zip(chunks, vectors, strict=True), 1):
            con.execute(
                "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?)",
                (rowid, c.id, c.doc_id, c.title, c.page, c.section, c.text),
            )
            con.execute(
                "INSERT INTO chunks_fts(rowid, body) VALUES (?, ?)", (rowid, c.indexed_text)
            )
            con.execute(
                "INSERT INTO vectors VALUES (?, ?)", (rowid, np.asarray(vec, "<f4").tobytes())
            )
        con.commit()
    finally:
        con.close()
    return Index(path)


class Index:
    def __init__(self, path: Path):
        path = Path(path)
        if not path.is_file():
            raise IndexFileError(f"no index file {path.name}")
        self.path = path
        self.con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        meta = dict(self.con.execute("SELECT key, value FROM meta"))
        self.embedder_name = meta["embedder"]
        self.dim = int(meta["dim"])
        rows = self.con.execute(
            "SELECT rowid, id, doc_id, title, page, section, text FROM chunks ORDER BY rowid"
        ).fetchall()
        self.chunks = [Chunk(*r[1:]) for r in rows]
        self._row_of = {r[0]: i for i, r in enumerate(rows)}
        blobs = self.con.execute("SELECT vec FROM vectors ORDER BY rowid").fetchall()
        self.matrix = (
            np.stack([np.frombuffer(b[0], "<f4") for b in blobs])
            if blobs
            else np.zeros((0, self.dim), np.float32)
        )
        self.by_id = {c.id: c for c in self.chunks}

    def close(self) -> None:
        self.con.close()

    def check_embedder(self, embedder: Embedder) -> None:
        if embedder.name != self.embedder_name:
            raise IndexFileError(
                f"index was built with {self.embedder_name}, not {embedder.name}; rebuild it"
            )

    def bm25(self, question: str, limit: int) -> list[tuple[str, float]]:
        """(chunk id, bm25 score) best first; FTS5 bm25() is lower-is-better, so it is negated."""
        query = fts_query(question)
        if not query:
            return []
        rows = self.con.execute(
            "SELECT rowid, bm25(chunks_fts) AS s FROM chunks_fts WHERE chunks_fts MATCH ? "
            "ORDER BY s, rowid LIMIT ?",
            (query, limit),
        ).fetchall()
        return [(self.chunks[self._row_of[r]].id, -s) for r, s in rows]

    def dense(self, query_vec: np.ndarray, limit: int) -> list[tuple[str, float]]:
        """(chunk id, cosine) best first; ties keep index order."""
        if not len(self.chunks):
            return []
        scores = self.matrix @ np.asarray(query_vec, np.float32)
        order = np.argsort(-scores, kind="stable")[:limit]
        return [(self.chunks[i].id, float(scores[i])) for i in order]
