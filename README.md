# rag-over-company-docs - answers from company PDFs with citations, retrieval and answers measured separately

![demo](docs/demo.svg)

## What it does
Staff ask questions like "how much is the meal allowance in Lisbon?" and the answer sits somewhere in a
pile of policy PDFs. This repo indexes the PDFs, finds the right passages with keyword and embedding
search combined, and answers only from those passages, citing the chunk (document and page) each claim
comes from. When the documents do not hold the answer, it says so instead of guessing.

The documents are twelve policies of an invented company (Quillfeather Freight, fictional: people, addresses
and phone numbers are made up) written for this repo as Markdown and rendered to PDF with PyMuPDF.

## Architecture
```mermaid
flowchart LR
  PDF[PDFs] --> CH[chunker: page-aware]
  CH --> FTS[SQLite FTS5, BM25]
  CH --> EM[embedder: local ONNX model] --> VEC[vectors as BLOBs, numpy cosine]
  Q[question] --> FTS & VEC --> RRF[rank fusion] --> CTX[top-k context]
  CTX --> GEN[LLM answer with citations]
  GEN --> CK[checks: cited chunk exists, refusal rule]
  CK --> EV[eval: recall@k, MRR, triad judge]
```
`ingest` reads text, font sizes and positions from each PDF page; `chunk` cuts pages into chunks that never
cross a page; `index` keeps chunks, an FTS5 table and the vectors in one SQLite file; `retrieve` ranks with
BM25, with cosine over the embeddings, and fuses both by reciprocal rank. The LLM is used in one place only,
to write the answer from the top five chunks; the citation check and the refusal rule after it are plain code,
and so is the whole retrieval evaluation. The judge (context relevance, groundedness, answer relevance) is a
second LLM call used only in the measured answer run.

## Key decisions
| Decision | Options considered | Why this one | Trade-off |
|---|---|---|---|
| Measure retrieval and answers separately | one end-to-end score from a judge | a wrong answer can be traced to a missing chunk or to the generation step; retrieval is measured with no LLM call at all | two eval sets to keep: gold chunk ids for retrieval, a capped live run for answers |
| Hybrid search: BM25 and embeddings fused by rank | embeddings only; BM25 only; weighted score sum | exact terms (USB, CCTV, a city in a table) and paraphrases ("vacation" for "annual leave") both find their chunk; rank fusion needs no score scaling | a strong hit in one list can be outvoted by middling ranks in the other |
| SQLite FTS5 plus numpy brute-force cosine in one file | a vector database; FAISS | no service, exact results, the index is one file | brute force grows linearly with the corpus |
| Page-aware chunks; a cut table repeats its header row | fixed-size windows over the whole text | every citation names one page, and a row far down a table still carries its column names | chunks follow this renderer's layout; tables of real PDFs are not detected |
| Checks in code after the model, failing closed | trust the model's citations; ask the model to self-check | a cited id that was not retrieved, an answer without a citation or a refusal with one never reaches the user | a correct but badly formatted reply is turned into a refusal |
| Hash embedder in tests and CI, local ONNX model for the numbers | download a model in CI; mock the embedder | CI never downloads a model and stays deterministic; the real model runs on the host, offline, from a local cache | CI does not exercise semantic search; the real-model tests skip there |
| One judge model for both answer models | each model judges itself | a difference between the answer models is not a difference between judges | the judge may favour one family; not measured |

Longer notes: [docs/DECISIONS.md](docs/DECISIONS.md).

## How quality is checked
- Tests: unit (chunking, rank fusion, citation check, refusal rule, schema, budget), retrieval with the hash embedder, contract (the claude CLI provider against an injected runner and a synthetic envelope; the docs/LIVE.md commands as written against a fake `claude` on PATH), end to end offline (the CLI), the committed live run pinned to its raw rows, and tests marked `local_model` for the real embedding model; run with `pytest`: 146 tests passed [R29] on the live-import commit, where the four real-model tests skipped (no model in that run); 142 tests passed [R12] on the fix commit, with the same four skipped; on the first code commit 142 tests passed [R1] with the real-model tests run on the host, not skipped (the two tests that compare fresh numbers with the committed raw files were skipped there because those files came in the next commit)
- Bad samples: a question whose answer is not in the corpus ends in a refusal, and a reply citing a chunk id that was not retrieved fails the check and is refused (tests/unit/test_bad_samples.py); a table split across chunks: the gold chunk of each travel-table row must be in the top five (BM25 with the hash embedder, hybrid with the real model in tests/local_model/test_fastembed.py)
- Eval (retrieval only, no LLM call): forty questions with hand-written gold chunk ids, six of them unanswerable and left out of the scores, so thirty-four are scored; recall@k with k five, and MRR over the ranked list. With the real model `BAAI/bge-small-en-v1.5`, one run:

| Method | recall@k | MRR |
|---|---|---|
| BM25 | 0.9706 [R2] | 0.9341 [R3] |
| dense | 0.9706 [R4] | 0.9265 [R5] |
| hybrid (rank fusion) | 1.0000 [R6] | 0.9127 [R7] |

  Hybrid puts a gold chunk into the top five for every scored question, while its first gold hit sits a little lower on average than with either list alone (rank fusion lifts chunks that both lists rank in the middle). With the hash embedder used in CI the dense list is weak (dense 0.7059 [R8], MRR 0.6491 [R9]) and drags hybrid down (0.8529 [R10], MRR 0.8278 [R11]): those numbers show the pipeline works offline, not how good semantic search is. The hash numbers are pinned by a test that recomputes them and compares the raw files byte for byte; the real-model numbers by the same test marked `local_model`
- Answers (part two, one live run): fifteen of the forty questions (twelve answerable, three unanswerable), answered by two models through the Claude Code CLI, `claude-sonnet-5-5` and `claude-opus-5-5`, from the same top five chunks, and scored by one judge, `claude-sonnet-5-5`, for both (docs/LIVE.md). What was measured: whether an answerable question is answered with the gold chunk among the cited chunks, whether the three unanswerable questions are refused, and the judge's three scores on a scale of one to five. The sums come from results/live/answers-summary.json, which a test recomputes from the raw rows:

| Measured | claude-sonnet-5-5 | claude-opus-5-5 |
|---|---|---|
| answerable question answered, or unanswerable one refused, of fifteen | 15 [R13] | 15 [R20] |
| answers citing the gold chunk, of twelve answerable questions | 12 [R14] | 12 [R21] |
| judge mean, answer relevance | 5.0 [R15] | 5.0 [R22] |
| judge mean, groundedness | 5.0 [R16] | 5.0 [R23] |
| judge mean, context relevance (the retrieved chunks, the same for both) | 4.2 [R17] | 4.2 [R24] |
| mean cost per answer, USD (API-equivalent figure from the CLI, not money paid) | 0.0067 [R18] | 0.0136 [R25] |
| median (p50) latency of the answer call, ms | 1857 [R19] | 2432 [R26] |

  Reading: on these fifteen questions the two models cannot be told apart by quality, because every measured metric is identical (the three refusals, the twelve cited gold chunks and the judge means); they differ in cost per answer, where Opus costs about twice as much, and in speed. The likely reason is a ceiling effect: the set is too easy to separate them. This is not a claim that the models are equally good in general, and it ranks neither. The judge costs 0.191512 [R27] USD in total (same kind of figure); the run used 61 [R28] of the sixty-one counted calls, with no retry
- Cost and latency: the cost figures above are the API-equivalent cost reported by the Claude Code CLI; runs were made under a subscription, so they are not money paid; the CLI adds its own system prompt, so cost per call is higher than a bare API call. Retrieval had no LLM call and no cost
- CI: GitHub Actions, lint and tests with the hash embedder only, offline, no secrets

## Failure modes and limits
- Answers were measured once, live, on fifteen questions: one run, no repeat, so no spread is known. The `claude-cli` provider ran against the real CLI only in that run (a preflight call, thirty answer calls, thirty judge calls); error envelopes, timeouts and retries did not occur there (no retry was counted), so those paths were tested only with an injected runner and a fake `claude` script returning a synthetic envelope. Stored rows mask every e-mail address as `<email>` and replace `session_id` and `uuid` with placeholders; no stored file holds an address, and a test checks that.
- The fifteen questions and their gold chunks are the author's own, written with the corpus; the judge is a model (Sonnet, the same for both answer models) and was not checked against human labels; the scores do not show how it would grade other models. With every score identical the set shows no difference between the two models, so a harder set is needed to compare them; it is not done. One cost value in the Sonnet answer file was shortened in its last digits (a difference far below any figure reported here) so that the privacy gate does not read it as a phone number (docs/RESULTS.md).
- The corpus is small and synthetic: twelve documents of one invented company, most of them one page long, written by the same author as the forty questions and their gold labels. Retrieval numbers on it are likely optimistic for real documents, come from one run, and move by whole questions.
- Brute-force cosine, fine for this corpus size; it scans every vector per query.
- The renderer supports a Markdown subset, and ingest reads headings from font sizes and paragraphs from vertical gaps of that renderer. Scanned PDFs, multi-column layouts and tables drawn with lines were not tested; the table header carry works only for this renderer's text tables.
- The hash embedder is lexical, so the dense and hybrid numbers with it measure the pipeline, not semantic search. With it, the split-table rows are checked with BM25 only; with the real model they are checked with hybrid search.
- The citation check proves that a cited chunk was retrieved, not that it supports the sentence; support is the judge's groundedness score in the answer run. Refusal relies on the model's instruction plus these checks; there is no retrieval score threshold.
- Prompt injection: a retrieved chunk that contains instructions can steer the answer; the checks only prove that the cited ids were retrieved; documents are trusted input.
- The live run had no spare call: a retry would have taken the place of the last judgment, which would then be reported as missing; none was needed.
- One judge model scores both answer models; its bias toward either is not measured.
- Model: `BAAI/bge-small-en-v1.5` (ONNX export `Qdrant/bge-small-en-v1.5-onnx-Q`, through fastembed). Its license is MIT according to fastembed's model list (fastembed version 0.10.0); the local cache holds the model files but not the model card, so the license was not read from a model card.
- Install size: pymupdf version 2.2 pulls in onnxruntime, networkx and its layout package even without the `[local-model]` extra.
- The PDFs are rendered at run time and not committed (docs/DECISIONS.md).
- Tests ran on Linux with Python 3.12 only. CI and the pinned action SHAs were not run on a GitHub runner from this build.

## Run it
`pip install -e . && python -m rag_docs demo` (offline: renders the corpus, builds the index with the hash embedder, answers three questions with a deterministic fake model and prints where the output went). Search and the retrieval eval with the real model: `pip install -e '.[local-model]'`, then `rag-docs eval-retrieval --embedder fastembed --model-cache DIR --build build/real --out build/eval` (DIR = a fastembed cache dir holding the model; nothing is downloaded). Live answers, optional, counted against a hard cap of sixty-one calls; the run that is committed: [docs/LIVE.md](docs/LIVE.md).

## Stack
- pymupdf - renders the corpus to PDF and reads text, font sizes and positions back
- numpy - vectors and brute-force cosine
- pydantic - strict schemas for answers and the question file
- pyyaml - reads evals/questions.yaml (`safe_load`)
- fastembed - optional extra `[local-model]`: local ONNX embeddings on onnxruntime, no torch, no API
- SQLite FTS5 - BM25 from the Python standard library build
- pytest, pytest-socket, ruff - dev only (tests offline by force, lint and format)

## How this was built
Designed and reviewed by Yaroslav Kostyk; code written with Claude Code agents under review (see commit trailers).

## License
MIT
