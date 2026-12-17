"""Batches for the answer measurement: answers per model, judge calls, the summary.

Resumable: a question that already has a row in the output file is skipped, so a run stopped by
the cap or a dead CLI continues where it stopped and never pays twice. A failed call writes no
row (the question stays missing); three failed calls in a row stop the batch.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from .answer import ask
from .embed import Embedder
from .evaluate import Question
from .index import Index
from .judge import VERSION, judge
from .providers import Provider, ProviderError, StopRun, append_row, read_rows
from .providers.budget import utc_now
from .retrieve import search

PROJECT = "rag-over-company-docs"
MAX_ERRORS_IN_ROW = 3
PREFLIGHT_SYSTEM = "Reply with the single word: pong"


def preflight(provider: Provider) -> bool:
    done = provider.complete(PREFLIGHT_SYSTEM, "ping", "preflight", "preflight")
    return "pong" in done.text.lower()


class _Errors:
    def __init__(self):
        self.in_row = 0

    def failed(self, exc: ProviderError) -> None:
        self.in_row += 1
        if self.in_row >= MAX_ERRORS_IN_ROW:
            raise StopRun(f"{self.in_row} failed calls in a row, last: {exc}") from None

    def ok(self) -> None:
        self.in_row = 0


def run_answers(
    questions: list[Question],
    index: Index,
    embedder: Embedder,
    provider: Provider,
    out: Path,
    k: int = 5,
) -> int:
    """Answer every question without a row in out; returns the number answered now."""
    done = {r["id"] for r in read_rows(out)}
    errors = _Errors()
    n = 0
    for q in questions:
        if q.id in done:
            continue
        hits = search(index, embedder, q.question, "hybrid", k)
        chunks = [index.by_id[h.chunk_id] for h in hits]
        try:
            row = ask(provider, q.question, chunks, item=q.id)
        except StopRun:
            raise
        except ProviderError as exc:
            errors.failed(exc)
            continue
        errors.ok()
        meta = {"id": q.id, "answerable": q.answerable, "gold": q.gold, "ts": utc_now()}
        meta.update(project=PROJECT, embedder=embedder.name, retrieval="hybrid", k=k)
        append_row(out, {**meta, **row})
        n += 1
    return n


def run_judgments(answer_files: list[Path], index: Index, provider: Provider, out: Path) -> int:
    """Judge every answer row that has no verdict row yet (keyed by answer model and id)."""
    done = {(r["answer_model"], r["id"]) for r in read_rows(out) if r["judge_version"] == VERSION}
    errors = _Errors()
    n = 0
    for path in answer_files:
        for a in read_rows(path):
            key = (a["requested_model"], a["id"])
            if key in done:
                continue
            context = [(cid, index.by_id[cid].text) for cid in a["retrieved"]]
            try:
                row = judge(provider, a["question"], context, a["answer"], a["refused"], a["id"])
            except StopRun:
                raise
            except ProviderError as exc:
                errors.failed(exc)
                continue
            errors.ok()
            meta = {"id": a["id"], "answer_model": a["requested_model"], "ts": utc_now()}
            append_row(out, {**meta, "project": PROJECT, **row})
            done.add(key)
            n += 1
    return n


def _mean(values):
    return round(statistics.fmean(values), 4) if values else None


def summarise(questions: list[Question], answer_files: list[Path], judgments: Path) -> dict:
    wanted = {q.id: q for q in questions}
    verdicts = read_rows(judgments)
    models = {}
    for path in answer_files:
        rows = [r for r in read_rows(path) if r["id"] in wanted]
        if not rows:
            continue
        model = rows[0]["requested_model"]
        mine = [v for v in verdicts if v["answer_model"] == model and v["scores"]]
        answerable = [r for r in rows if r["answerable"]]
        costs = [r["cost_usd"] for r in rows if r["cost_usd"] is not None]
        models[model] = {
            "answers": len(rows),
            "missing": sorted(set(wanted) - {r["id"] for r in rows}),
            "reported_models": sorted({r["reported_model"] for r in rows}),
            "accepted_as_returned": sum(r["accepted"] for r in rows),
            "refusal_correct": sum(r["refused"] != r["answerable"] for r in rows),
            "answerable_answered": sum(not r["refused"] for r in answerable),
            "cites_gold": sum(bool(set(r["citations"]) & set(r["gold"])) for r in answerable),
            "unanswerable_refused": sum(r["refused"] for r in rows if not r["answerable"]),
            "judged": len(mine),
            "judge_errors": sum(
                1 for v in verdicts if v["answer_model"] == model and not v["scores"]
            ),
            "judge_means": {
                c: _mean([v["scores"][c] for v in mine])
                for c in ("context_relevance", "groundedness", "answer_relevance")
            },
            "answer_cost_usd_mean": _mean(costs),
            "answer_cost_usd_total": round(sum(costs), 6) if costs else None,
            "answer_latency_ms_p50": statistics.median([r["duration_ms"] for r in rows])
            if rows
            else None,
        }
    judge_costs = [v["cost_usd"] for v in verdicts if v["cost_usd"] is not None]
    return {
        "questions": len(questions),
        "models": models,
        "judge_cost_usd_total": round(sum(judge_costs), 6) if judge_costs else None,
        "cost_note": "API-equivalent cost reported by the Claude Code CLI, not money paid",
    }


def write_summary(out_dir: Path, summary: dict) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "answers-summary.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
