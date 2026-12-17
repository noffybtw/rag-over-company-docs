"""Question set and retrieval metrics: recall@k and MRR per method, measured without any LLM.

recall@k = share of a question's gold chunks found in the top k, averaged over questions.
MRR = mean of 1 / rank of the first gold chunk in the method's ranked list (0 when it is absent).
Only questions with gold chunks count; the unanswerable ones test the refusal rule instead.
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .embed import Embedder
from .index import Index
from .retrieve import METHODS, ranked_ids

DEPTH = 100  # ranked-list depth used for MRR; larger than the corpus, so dense ranks every chunk


class QuestionError(ValueError):
    """The question file is invalid; one line naming the problem."""


class Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    question: str = Field(min_length=5)
    gold: list[str] = Field(default_factory=list)
    evidence: str = ""
    live: bool = False
    tags: list[str] = Field(default_factory=list)

    @property
    def answerable(self) -> bool:
        return bool(self.gold)

    @model_validator(mode="after")
    def _evidence_with_gold(self):
        if bool(self.gold) != bool(self.evidence):
            raise ValueError("gold chunks and an evidence quote go together")
        return self


def load_questions(path: Path) -> list[Question]:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise QuestionError(f"cannot read {path.name}: {type(exc).__name__}") from None
    if not isinstance(data, dict) or not isinstance(data.get("questions"), list):
        raise QuestionError(f"{path.name}: expected a mapping with a 'questions' list")
    out: list[Question] = []
    for i, item in enumerate(data["questions"], 1):
        try:
            out.append(Question.model_validate(item))
        except ValidationError as exc:
            first = exc.errors()[0]
            where = ".".join(str(p) for p in first["loc"]) or "item"
            raise QuestionError(f"{path.name}: question {i}: {where}: {first['msg']}") from None
    ids = [q.id for q in out]
    dupes = sorted({x for x in ids if ids.count(x) > 1})
    if dupes:
        raise QuestionError(f"{path.name}: duplicate question id(s): {', '.join(dupes)}")
    return out


def recall_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    if not gold:
        raise ValueError("recall needs gold chunks")
    return len(set(ranked[:k]) & set(gold)) / len(set(gold))


def reciprocal_rank(ranked: list[str], gold: list[str]) -> float:
    golds = set(gold)
    for rank, cid in enumerate(ranked, 1):
        if cid in golds:
            return 1.0 / rank
    return 0.0


def evaluate(index: Index, embedder: Embedder, questions: list[Question], k: int = 5):
    """(per-question rows, summary) for every method. Deterministic for a fixed index."""
    index.check_embedder(embedder)
    missing = sorted({g for q in questions for g in q.gold if g not in index.by_id})
    if missing:
        raise QuestionError(f"gold chunk id(s) not in the index: {', '.join(missing[:5])}")
    rows = []
    sums = {m: {"recall": 0.0, "rr": 0.0} for m in METHODS}
    scored = [q for q in questions if q.answerable]
    for q in questions:
        row = {"id": q.id, "answerable": q.answerable, "gold": q.gold}
        for m in METHODS:
            ranked = ranked_ids(index, embedder, q.question, m, DEPTH)
            row[f"{m}_top{k}"] = ranked[:k]
            if q.answerable:
                r, rr = recall_at_k(ranked, q.gold, k), reciprocal_rank(ranked, q.gold)
                row[f"{m}_recall"] = round(r, 4)
                row[f"{m}_rr"] = round(rr, 4)
                sums[m]["recall"] += r
                sums[m]["rr"] += rr
        rows.append(row)
    n = len(scored)
    summary = {
        "embedder": embedder.name,
        "k": k,
        "questions": len(questions),
        "scored": n,
        "chunks": len(index.chunks),
        "methods": {
            m: {
                f"recall@{k}": round(sums[m]["recall"] / n, 4) if n else None,
                "mrr": round(sums[m]["rr"] / n, 4) if n else None,
            }
            for m in METHODS
        },
    }
    return rows, summary


def write_eval(out_dir: Path, rows: list[dict], summary: dict) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per = out_dir / "per-question.jsonl"
    per.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")
    summ = out_dir / "summary.json"
    summ.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    k = summary["k"]
    lines = [
        f"retrieval eval: {summary['embedder']}, {summary['scored']} scored of "
        f"{summary['questions']} questions, {summary['chunks']} chunks",
        f"| method | recall@{k} | MRR |",
        "|---|---|---|",
    ]
    for m, v in summary["methods"].items():
        lines.append(f"| {m} | {v[f'recall@{k}']:.4f} | {v['mrr']:.4f} |")
    table = out_dir / "summary.md"
    table.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [per, summ, table]
