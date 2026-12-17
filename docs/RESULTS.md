# Results
Every number in README.md comes from a row below. Raw output of each run is in results/<run-id>/.

| ID | Metric | Value | Unit | Command | Date (UTC) | Environment | Commit | Raw |
|----|--------|-------|------|---------|------------|-------------|--------|-----|

## Environments
E1: Linux x86_64, 6 vCPU, 11 GB RAM, Python 3.12.3, no network, no LLM call; deps from requirements.lock (pip freeze of the tested venv, editable install excluded); fastembed 0.10.0 with BAAI/bge-small-en-v1.5 (ONNX export Qdrant/bge-small-en-v1.5-onnx-Q) from a local cache, HF_HUB_OFFLINE=1

## Live-call budget
Cap for this repo: 61 calls (1 preflight + 30 answer + 30 judge, docs/LIVE.md). Used: 0 (run ids: none). Provider: `claude -p --model <claude-sonnet-5-5 | claude-opus-5-5> --output-format json`, subscription.
Calls that failed or were retried count toward the cap.
