# Live answer run (part two) - run on 2026-12-17

Part one (this commit range) measured retrieval only, with no LLM call. Part two ran the
answers: fifteen fixed questions, two answer models through the same Claude Code CLI, one judge
model for every judgment.

## What is called
- Questions: the fifteen entries of `evals/questions.yaml` with `live: true`, fixed before any call:
  twelve answerable (three of them rows of the split travel table) and three unanswerable
  (`no-answer-pets`, `no-answer-pension`, `no-answer-overtime`).
- Retrieval: hybrid (BM25 + `BAAI/bge-small-en-v1.5` through fastembed, rank fusion), top five
  chunks, the same index for both models.
- Answer models: `claude-sonnet-5-5` and `claude-opus-5-5`, fifteen calls each.
- Judge: `claude-sonnet-5-5` for all thirty judgments (context relevance, groundedness, answer
  relevance in one call per answer). The same judge scores both answer models, so the comparison is
  not a comparison of judges ([DECISIONS.md](DECISIONS.md)).
- Plan: one preflight + thirty answer calls + thirty judge calls = sixty-one counted calls; the cap
  is sixty-one (`--budget 61`, the code refuses any cap above that). There is no spare call: a
  retry takes the place of the last judgment, which then stays missing and is reported as missing.

## Commands
From a fresh clone, with the model cache prepared offline (`RAG_DOCS_MODEL_CACHE` = a fastembed
cache dir holding the model; `HF_HUB_OFFLINE=1` is set by the code, so nothing is downloaded):

```bash
pip install -e '.[local-model]'
rag-docs preflight --provider claude-cli --calls results/live/calls.jsonl --budget 61
rag-docs answer --live-only --provider claude-cli --model claude-sonnet-5-5 --embedder fastembed --model-cache "$RAG_DOCS_MODEL_CACHE" --build results/live/build --out results/live/answers-claude-sonnet-5-5.jsonl --calls results/live/calls.jsonl --budget 61
rag-docs answer --live-only --provider claude-cli --model claude-opus-5-5 --embedder fastembed --model-cache "$RAG_DOCS_MODEL_CACHE" --build results/live/build --out results/live/answers-claude-opus-5-5.jsonl --calls results/live/calls.jsonl --budget 61
rag-docs judge --provider claude-cli --model claude-sonnet-5-5 --embedder fastembed --model-cache "$RAG_DOCS_MODEL_CACHE" --build results/live/build --answers results/live/answers-claude-sonnet-5-5.jsonl results/live/answers-claude-opus-5-5.jsonl --out results/live/judgments.jsonl --calls results/live/calls.jsonl --budget 61
rag-docs report --live-only --answers results/live/answers-claude-sonnet-5-5.jsonl results/live/answers-claude-opus-5-5.jsonl --judgments results/live/judgments.jsonl --out results/live
grep -rEl '[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}' results/live --include='*.json*'
```

A test runs these command lines as written (with the hash embedder and a fake `claude` on PATH)
and checks that they spend exactly the sixty-one calls and that call sixty-two is refused.

## Rules during the run
- One `rag-docs` process at a time on `results/live/calls.jsonl` (the counter is also locked with
  `flock`, count and append under one lock).
- Never change `--calls`; a new counter file means a new cap of 61.
- Every attempt is counted before the process starts, retries too. A timeout or unreadable reply is
  retried once; an error envelope or a `claude` binary that cannot start stops the batch at once
  (exit 1), and three failed calls in a row stop it too.
- `answer` and `judge` skip questions that already have a row, so a stopped batch is resumed by
  running the same command again; nothing is paid twice.
- Stop as soon as a command exits 1 and read its error line before going on.

## What is stored, and how
- `answers-<model>.jsonl`: one row per question: retrieved chunk ids, the raw reply, the checked
  answer, citations, `refused`, `accepted`, `problems`, requested and reported model, cost, duration,
  and the CLI envelope. `judgments.jsonl`: one row per answer with the three scores or a judge error.
- Every row is scrubbed when it is written: `session_id` and `uuid` become fixed placeholders and
  every e-mail address becomes `<email>` (the CLI can pass the account e-mail to the model). The last
  command lists any stored JSON file that still holds an address: expect no output.
- `ts` (UTC) and `project` are written next to every envelope; the model is read from `modelUsage`
  of the envelope and the requested model is kept too.

## Cost per answer
For each answer row, `cost_usd` = `modelUsage[<reported model>].costUSD` of that call's envelope
(falling back to `total_cost_usd` when the model is not listed). `answers-summary.json` gives per
model the mean and total of `cost_usd` over the fifteen answer calls (`answer_cost_usd_mean`,
`answer_cost_usd_total`); judge calls are summed separately (`judge_cost_usd_total`). These are
API-equivalent figures reported by the Claude Code CLI, not money paid under the subscription, and
they include the CLI's own overhead (system prompt, cache writes).

## What happened
The commands above ran once on 2026-12-17, 13:04:32 to 13:10:24 UTC, in the order written, from a `--no-local`
clone of commit ada78f0 (Claude Code CLI 2.1.318, subscription; the environment is E3 in
[RESULTS.md](RESULTS.md)). Every command exited 0, the counter file holds sixty-one lines (one preflight, thirty
answer, thirty judge), no retry [R28], and the e-mail grep printed nothing. The command lines and their output
are in `results/live/run-log.txt`, the rows in `results/live/answers-*.jsonl` and `judgments.jsonl`, the summary
in `results/live/answers-summary.json`.

Both models, the same fifteen questions, the same top five chunks, the same judge:
- Twelve answerable questions answered with at least one cited chunk equal to the gold chunk: both models
  (Sonnet 12 [R14], Opus 12 [R21]). Three unanswerable questions refused: both models, so 15 of fifteen
  answers were right on refusal for each (Sonnet [R13], Opus [R20]). No judge errors, no missing answer.
- Judge means, scale one to five, identical for the two models: answer relevance 5.0 (Sonnet [R15], Opus [R22]),
  groundedness 5.0 ([R16], [R23]), context relevance 4.2 ([R17], [R24]). Context relevance scores the retrieved
  chunks, which are the same for both models.
- Cost per answer (API-equivalent figure reported by the CLI, not money paid): Sonnet 0.0067 USD [R18], Opus 0.0136 USD
  [R25]. The judge calls cost 0.191512 USD in total [R27].
- Latency, median of the answer call: Sonnet 1857 ms [R19], Opus 2432 ms [R26].

Reading: on these fifteen questions the two models cannot be told apart by quality, because every measured metric
is identical; they differ in cost per answer (Opus about twice Sonnet) and in speed. The likely reason is a
ceiling effect: the set is too easy to separate them. It does not show that the two models are equally good in
general. Limits: fifteen questions written by the author of the corpus, one run, one judge (Sonnet, the same for
both), and the judge is a model whose scores were not checked against human labels.

One value was changed after the run: in `answers-claude-sonnet-5-5.jsonl` line 10 the cost, a 19-digit float for
0.00759 USD, was written as 0.00759 (about 8.7e-19 USD) because its digits matched the privacy gate's phone-number check; the
summary was regenerated from the committed rows and equals the file the run wrote.
