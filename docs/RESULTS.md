# Results
Every number in README.md comes from a row below. Raw output of each run is in results/<run-id>/.

| ID | Metric | Value | Unit | Command | Date (UTC) | Environment | Commit | Raw |
|----|--------|-------|------|---------|------------|-------------|--------|-----|
| R1 | tests passed on the code commit, real model tests included (2 skipped: the raw-file pins, no raw files on that commit) | 142 | tests | `pytest -p no:cacheprovider` | 2026-12-17 | E1 | 5204cff | results/20261217-tests/pytest.txt |
| R2 | recall@5, BM25 (no embedder), 34 answerable of 40 questions | 0.9706 | share of gold chunks | `rag-docs eval-retrieval --embedder fastembed --model-cache DIR --build B --out results/20261217-retrieval-bge-small` | 2026-12-17 | E1 | 5204cff | results/20261217-retrieval-bge-small/summary.json |
| R3 | MRR, BM25 (no embedder), 34 answerable of 40 questions | 0.9341 | mean reciprocal rank | `rag-docs eval-retrieval --embedder fastembed --model-cache DIR --build B --out results/20261217-retrieval-bge-small` | 2026-12-17 | E1 | 5204cff | results/20261217-retrieval-bge-small/summary.json |
| R4 | recall@5, dense, bge-small-en-v1.5, 34 answerable of 40 questions | 0.9706 | share of gold chunks | `rag-docs eval-retrieval --embedder fastembed --model-cache DIR --build B --out results/20261217-retrieval-bge-small` | 2026-12-17 | E1 | 5204cff | results/20261217-retrieval-bge-small/summary.json |
| R5 | MRR, dense, bge-small-en-v1.5, 34 answerable of 40 questions | 0.9265 | mean reciprocal rank | `rag-docs eval-retrieval --embedder fastembed --model-cache DIR --build B --out results/20261217-retrieval-bge-small` | 2026-12-17 | E1 | 5204cff | results/20261217-retrieval-bge-small/summary.json |
| R6 | recall@5, hybrid RRF, bge-small-en-v1.5, 34 answerable of 40 questions | 1.0000 | share of gold chunks | `rag-docs eval-retrieval --embedder fastembed --model-cache DIR --build B --out results/20261217-retrieval-bge-small` | 2026-12-17 | E1 | 5204cff | results/20261217-retrieval-bge-small/summary.json |
| R7 | MRR, hybrid RRF, bge-small-en-v1.5, 34 answerable of 40 questions | 0.9127 | mean reciprocal rank | `rag-docs eval-retrieval --embedder fastembed --model-cache DIR --build B --out results/20261217-retrieval-bge-small` | 2026-12-17 | E1 | 5204cff | results/20261217-retrieval-bge-small/summary.json |
| R8 | recall@5, dense, hash embedder, 34 answerable of 40 questions | 0.7059 | share of gold chunks | `rag-docs eval-retrieval --build B --out results/20261217-retrieval-hash` | 2026-12-17 | E1 | 5204cff | results/20261217-retrieval-hash/summary.json |
| R9 | MRR, dense, hash embedder, 34 answerable of 40 questions | 0.6491 | mean reciprocal rank | `rag-docs eval-retrieval --build B --out results/20261217-retrieval-hash` | 2026-12-17 | E1 | 5204cff | results/20261217-retrieval-hash/summary.json |
| R10 | recall@5, hybrid RRF, hash embedder, 34 answerable of 40 questions | 0.8529 | share of gold chunks | `rag-docs eval-retrieval --build B --out results/20261217-retrieval-hash` | 2026-12-17 | E1 | 5204cff | results/20261217-retrieval-hash/summary.json |
| R11 | MRR, hybrid RRF, hash embedder, 34 answerable of 40 questions | 0.8278 | mean reciprocal rank | `rag-docs eval-retrieval --build B --out results/20261217-retrieval-hash` | 2026-12-17 | E1 | 5204cff | results/20261217-retrieval-hash/summary.json |
| R12 | tests passed on the fix commit, without the real model (4 skipped: the local_model tests) | 142 | tests | `pytest -p no:cacheprovider` | 2026-12-17 | E2 | 4151b64 | results/20261217-tests-fix/pytest.txt |

## Environments
E1: Linux x86_64, 6 vCPU, 11 GB RAM, Python 3.12.3, no network, no LLM call; deps from requirements.lock (pip freeze of the tested venv, editable install excluded); fastembed 0.10.0 with BAAI/bge-small-en-v1.5 (ONNX export Qdrant/bge-small-en-v1.5-onnx-Q) from a local cache, HF_HUB_OFFLINE=1
E2: as E1, but the `[dev]` install only (no fastembed, no model; the local_model tests skip)

## Live-call budget
Cap for this repo: 61 calls (1 preflight + 30 answer + 30 judge, docs/LIVE.md). Used: 0 (run ids: none; part two not run yet). Provider: `claude -p --model <claude-sonnet-5-5 | claude-opus-5-5> --output-format json`, subscription.
Calls that failed or were retried count toward the cap.

The retrieval rows come from one run each; BM25 does not use the embedder, so the hash run gives the same BM25 values (results/20261217-retrieval-hash/summary.json). `DIR` is a fastembed cache dir holding the model, `B` a new build dir.
