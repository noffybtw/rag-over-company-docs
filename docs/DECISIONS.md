# Decisions

Longer notes behind the README decision table, plus every dependency and every exception to the
shared repo skeleton.

## Retrieval and answers are measured separately
Retrieval quality (is the chunk that holds the answer in the top five?) is measured with no LLM at
all: recall@k and MRR against gold chunk ids written by hand in `evals/questions.yaml`. Answer
quality (is the answer grounded, does it cite, does it refuse when it should?) needs model calls
and a judge, so it is a separate, capped run (docs/LIVE.md). A bad answer can then be traced to
the stage that failed: a missing chunk is a retrieval fault, a wrong answer over the right chunk
is a generation fault.

## Gold chunk ids with an evidence quote
Each answerable question names its gold chunk ids and a short quote from the corpus. A test checks
that the quote is inside a gold chunk, so a change to the chunker or the corpus that moves the
answer to another chunk fails loudly instead of silently lowering recall. The six unanswerable
questions have no gold and are left out of recall and MRR; they test the refusal rule.

## Page-aware chunks, sized by words, tables keep their header
A chunk never crosses a page, so every citation names one page. Section headings start a new
chunk; inside a section, paragraphs are added until about 110 words. A table that is cut (by size
or by a page break) repeats its header row at the top of each continuation chunk, so a row far
down the table still carries the column names ("Meal allowance per day"). Without that, a
question about Lisbon's meal allowance has to match a chunk that only says `| Lisbon | 165 | 52 |`.

## Hybrid search with reciprocal rank fusion
BM25 is strong on exact terms (USB, CCTV, a city name), embeddings on paraphrase ("vacation" for
"annual leave"). Their scores are on different scales, so they are fused by rank, not by score:
score = sum of 1 / (60 + rank) over the two lists, each cut at fifty candidates. Rank fusion needs
no tuning and no score normalisation; the cost is that a confident top hit in one list can be
outvoted by middling ranks in the other.

## SQLite FTS5 and numpy instead of a vector database
One SQLite file holds the chunks, the FTS5 table (BM25 from the standard library build) and the
vectors as float32 BLOBs. Dense search multiplies the query vector with all rows: exact, a few
milliseconds at about a hundred chunks, no service to run. Past tens of thousands of chunks this
becomes the bottleneck and an approximate index would be needed.

## Two embedders: a hash embedder for tests and CI, a local ONNX model for measurement
`HashEmbedder` hashes words and word pairs into a signed bag of features (blake2b, so the same
vectors in every process). It needs no model, so CI never downloads anything, and it exercises the
dense and hybrid code paths. It is lexical, not semantic: its numbers measure the pipeline, not
semantic search. `FastEmbedEmbedder` runs `BAAI/bge-small-en-v1.5` (ONNX export by Qdrant, 384
dimensions) through fastembed on onnxruntime, from a local cache only (`local_files_only=True`
and `HF_HUB_OFFLINE=1`). The tests that need it are marked `local_model` and skip when fastembed or
the cache is missing; `RAG_DOCS_REQUIRE_LOCAL_MODEL=1` turns that skip into a failure for the
measured run, so the real-model numbers cannot be skipped silently. The query is embedded without
an instruction prefix (fastembed's default for this model).

## Checks in code after the model, failing closed
The model must reply with one JSON object (`answer`, `citations`, `refused`), validated with a
strict pydantic schema. Then, in code: every cited id must be one of the retrieved chunks; an
answer that is not a refusal must cite at least one chunk; a refusal cites nothing. Any failed
check, or a reply that is not that JSON, turns the output into a refusal, and the reason is kept.
A wrong citation is therefore never shown, at the price of refusing some answers that were right
but badly formatted. Whether the cited chunk really supports the sentence is not checked in code;
that is the judge's groundedness score.

## One judge for both answer models
The answer run compares `claude-sonnet-5-5` and `claude-opus-5-5`. If each model judged its own
answers, a difference could come from the judge. All thirty judgments use `claude-sonnet-5-5`, so
both answer sets are scored by the same rubric and the same model. Sonnet judging Opus may be
biased in either direction; with fifteen questions per model this is a stated limit, not a measured
effect. The judge scores three criteria (context relevance, groundedness, answer relevance) from
1 to 5 in one call; a reply that is not the strict JSON verdict is a judge error, never a score.

After the run (2026-12-17): both models got the same scores on every judged criterion (docs/RESULTS.md, R15 to R17
and R22 to R24). That is the point of one judge, since a difference between the two answer sets could not have come
from two judges, but with no difference at all it also means this set of fifteen questions cannot separate the two
models: a ceiling effect is the likely reading, a claim that the models are equal is not made. A harder question set
(more reasoning across chunks, near-miss unanswerable questions) is the next step; it is not done. The judge's
scores were not checked against human labels, and a Sonnet judge may favour Sonnet's own style; neither was measured.

## Live-call cap of sixty-one, no spare
One preflight + 2 x 15 answer calls + 30 judge calls. The counter file is locked (`flock`) around
count and append; retries count; the cap cannot be set above sixty-one. With no spare call a retry
costs the last judgment, which is then reported as missing; this is preferred over raising the cap.
The cap holds per counter file, so every command uses the same `--calls` path.

## PDFs are rendered at run time, not committed
The corpus lives as Markdown in `corpus/`, and `scripts/render_pdfs.py` (or any CLI command)
renders it with PyMuPDF into a build dir. Committed PDFs would be binary blobs that the privacy
gate can only partly inspect (fonts, metadata, object streams), would change byte-wise with every
PyMuPDF version, and would duplicate the Markdown. The render is fixed by the code, and tests read
the rendered PDFs back through the same ingest path a real PDF takes.

## Dependencies
- `pymupdf` - renders the corpus to PDF and reads text, font sizes and positions back out.
- `numpy` - vectors and the brute-force cosine.
- `pydantic` - strict schemas for answers and the question file.
- `pyyaml` - reads `evals/questions.yaml`. Not in the card's list; added because the question
  file is YAML (comments, readable by hand); `safe_load` only.
- `fastembed` (optional extra `[local-model]`) - local ONNX embeddings without torch or an API.
- dev: `pytest`, `pytest-socket` (tests offline by force), `ruff`.
Note: pymupdf 2.2 itself pulls in onnxruntime, networkx, pymupdf-layout and a few others, so the
base install is larger than the three direct dependencies suggest.
CI installs with `pip install -c requirements.lock`, so it gets the tested versions (pymupdf 2.2:
another layout could move chunk ids and the pinned raw files).

## Exceptions to the shared skeleton
- No `replay` provider: the answer run stores every reply and envelope in its rows, and no step
  needs to re-ask a recorded prompt.
- No `authors` field in pyproject.toml: the author's name appears in LICENSE, README and commits.
- The test-count row was taken on the code commit, before the raw result files existed, so the two
  tests that compare fresh numbers with the committed raw files were skipped there (docs/RESULTS.md).
