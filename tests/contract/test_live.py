"""Part-two batches offline: resume, stops, cap, masking, and the docs/LIVE.md commands as written,
run against a fake `claude` executable on PATH (no real CLI, no network)."""

from __future__ import annotations

import json
import os
import re
import shlex
import shutil
import stat
import subprocess
import sys

import pytest
from conftest import CAPTURED, ROOT

from rag_docs import live
from rag_docs.answer import fake_answerer
from rag_docs.evaluate import Question
from rag_docs.judge import fake_judge
from rag_docs.providers import (
    BudgetExceeded,
    CallBudget,
    FakeProvider,
    ProviderError,
    StopRun,
    read_rows,
)

ADDRESS = "account.owner@quillfeather.example.com"


def test_answers_resume_without_paying_twice(hash_index, questions, tmp_path):
    index, embedder = hash_index
    subset = [q for q in questions if q.live]
    out = tmp_path / "a.jsonl"
    p = FakeProvider(fake_answerer(), model="m1")
    assert live.run_answers(subset[:5], index, embedder, p, out) == 5
    assert live.run_answers(subset, index, embedder, p, out) == 10
    assert len(p.calls) == 15 and len(read_rows(out)) == 15
    assert live.run_answers(subset, index, embedder, p, out) == 0


def test_cap_stop_keeps_finished_rows_and_resumes(hash_index, questions, tmp_path):
    index, embedder = hash_index
    subset = [q for q in questions if q.live]
    budget = CallBudget(tmp_path / "calls.jsonl", 4)

    def capped(system, user):
        budget.spend("call", "m")
        return fake_answerer()(system, user)

    out = tmp_path / "a.jsonl"
    with pytest.raises(BudgetExceeded):
        live.run_answers(subset, index, embedder, FakeProvider(capped), out)
    assert [r["id"] for r in read_rows(out)] == [q.id for q in subset[:4]]


def test_three_failed_calls_in_a_row_stop_the_batch(hash_index, questions, tmp_path):
    index, embedder = hash_index

    def broken(system, user):
        raise ProviderError("no valid reply")

    p = FakeProvider(broken)
    with pytest.raises(StopRun, match="3 failed calls in a row"):
        live.run_answers(questions, index, embedder, p, tmp_path / "a.jsonl")
    assert len(p.calls) == 3 and read_rows(tmp_path / "a.jsonl") == []


def test_judge_cap_stop_keeps_paid_verdicts(hash_index, questions, tmp_path):
    index, embedder = hash_index
    subset = [q for q in questions if q.live]
    answers = tmp_path / "a.jsonl"
    live.run_answers(subset, index, embedder, FakeProvider(fake_answerer(), "m1"), answers)
    budget = CallBudget(tmp_path / "calls.jsonl", 6)

    def capped(system, user):
        budget.spend("judge", "j")
        return fake_judge(system, user)

    out = tmp_path / "j.jsonl"
    with pytest.raises(BudgetExceeded):
        live.run_judgments([answers], index, FakeProvider(capped, "j"), out)
    assert len(read_rows(out)) == 6
    assert live.run_judgments([answers], index, FakeProvider(fake_judge, "j"), out) == 9
    assert len(read_rows(out)) == 15


def test_summary_counts_refusals_citations_and_cost(hash_index, questions, tmp_path):
    index, embedder = hash_index
    subset = [q for q in questions if q.live]
    answers = tmp_path / "a.jsonl"
    live.run_answers(subset, index, embedder, FakeProvider(fake_answerer(), "m1"), answers)
    judged = tmp_path / "j.jsonl"
    live.run_judgments([answers], index, FakeProvider(fake_judge, "j"), judged)
    s = live.summarise(subset, [answers], judged)["models"]["m1"]
    assert s["answers"] == 15 and s["missing"] == [] and s["judged"] == 15
    assert s["refusal_correct"] == 13
    assert s["answer_cost_usd_mean"] == 0.0 and s["reported_models"] == ["m1"]


def _q(qid, gold=()):
    return Question(id=qid, question=f"Question {qid}?", gold=list(gold), evidence="e" * bool(gold))


def _answer(qid, model, gold, citations, refused, accepted, cost, ms, reported=None):
    return {
        "id": qid,
        "answerable": bool(gold),
        "gold": gold,
        "requested_model": model,
        "reported_model": reported or model,
        "citations": citations,
        "refused": refused,
        "accepted": accepted,
        "cost_usd": cost,
        "duration_ms": ms,
    }


def _verdict(qid, model, scores, cost):
    keys = ("context_relevance", "groundedness", "answer_relevance")
    return {
        "id": qid,
        "answer_model": model,
        "scores": dict(zip(keys, scores, strict=True)) if scores else None,
        "cost_usd": cost,
    }


def test_summary_file_from_hand_written_rows_equals_literal_values(tmp_path):
    questions = [_q("a1", ["g1"]), _q("a2", ["g2"]), _q("a3", ["g3", "g4"]), _q("a4", ["g5"])]
    questions += [_q("u1"), _q("u2"), _q("a5", ["g6"])]
    m1 = [
        _answer("a1", "m1", ["g1"], ["g1"], False, True, 0.01, 1000),  # cites gold
        _answer("a2", "m1", ["g2"], ["x9"], False, True, 0.02, 3000, "m1-alt"),  # cites a miss
        _answer("a3", "m1", ["g3", "g4"], ["g4", "x1"], False, True, 0.03, 2000),  # one of two
        _answer("a4", "m1", ["g5"], [], True, False, 0.04, 4000),  # answerable, refused
        _answer("u1", "m1", [], [], True, True, None, 500),  # unanswerable, refused, no cost
        _answer("u2", "m1", [], ["c7"], False, True, 0.05, 6000),  # unanswerable, answered
        _answer("zz", "m1", ["g1"], ["g1"], False, True, 9.0, 9),  # not in the question set
    ]
    m2 = [_answer("a1", "m2", ["g1"], ["g1"], False, True, 0.5, 100)]
    verdicts = [
        _verdict("a1", "m1", (5, 5, 4), 0.001),
        _verdict("a2", "m1", (4, 2, 3), 0.002),
        _verdict("a3", "m1", (3, 4, 5), 0.003),
        _verdict("a4", "m1", None, None),  # judge error
        _verdict("u2", "m1", (3, 1, 2), 0.004),
        _verdict("a1", "m2", (1, 1, 1), 0.005),
    ]
    files = [tmp_path / "m1.jsonl", tmp_path / "m2.jsonl", tmp_path / "j.jsonl"]
    for path, rows in zip(files, (m1, m2, verdicts), strict=True):
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = live.write_summary(tmp_path / "out", live.summarise(questions, files[:2], files[2]))
    assert json.loads(out.read_text()) == {
        "questions": 7,
        "models": {
            "m1": {
                "answers": 6,
                "missing": ["a5"],
                "reported_models": ["m1", "m1-alt"],
                "accepted_as_returned": 5,
                "refusal_correct": 4,
                "answerable_answered": 3,
                "cites_gold": 2,
                "unanswerable_refused": 1,
                "judged": 4,
                "judge_errors": 1,
                "judge_means": {
                    "context_relevance": 3.75,
                    "groundedness": 3.0,
                    "answer_relevance": 3.5,
                },
                "answer_cost_usd_mean": 0.03,
                "answer_cost_usd_total": 0.15,
                "answer_latency_ms_p50": 2500.0,
            },
            "m2": {
                "answers": 1,
                "missing": ["a2", "a3", "a4", "a5", "u1", "u2"],
                "reported_models": ["m2"],
                "accepted_as_returned": 1,
                "refusal_correct": 1,
                "answerable_answered": 1,
                "cites_gold": 1,
                "unanswerable_refused": 0,
                "judged": 1,
                "judge_errors": 0,
                "judge_means": {
                    "context_relevance": 1.0,
                    "groundedness": 1.0,
                    "answer_relevance": 1.0,
                },
                "answer_cost_usd_mean": 0.5,
                "answer_cost_usd_total": 0.5,
                "answer_latency_ms_p50": 100,
            },
        },
        "judge_cost_usd_total": 0.015,
        "cost_note": "API-equivalent cost reported by the Claude Code CLI, not money paid",
    }


FAKE_CLAUDE = '''#!{python}
"""Fake claude CLI for tests, stdlib only so it starts fast; prints a synthetic envelope."""
import json, re, sys
argv = sys.argv[1:]
system = argv[argv.index("--system-prompt") + 1]
model = argv[argv.index("--model") + 1]
user = sys.stdin.read()
if "pong" in system:
    text = "pong"
elif system.startswith("You grade"):
    text = json.dumps({{"context_relevance": 4, "groundedness": 5, "answer_relevance": 4,
                       "reason": "Ask {address}."}})
else:
    question = re.search(r"<question>(.*?)</question>", user, re.S).group(1).lower()
    first = re.search(r'<chunk id="([^"]+)"', user).group(1)
    if re.search(r"pets|pension|overtime", question):
        text = json.dumps({{"answer": "", "citations": [], "refused": True}})
    else:
        text = json.dumps({{"answer": "See {address}.", "citations": [first], "refused": False}})
env = json.load(open({fixture!r}))
usage = env["modelUsage"].pop("claude-sonnet-5-5")
env["modelUsage"] = {{model: usage}}
env["result"] = text
print(json.dumps(env))
'''


def live_md_commands() -> list[str]:
    text = (ROOT / "docs" / "LIVE.md").read_text(encoding="utf-8")
    block = re.search(r"```bash\n(.*?)\n```", text, re.S).group(1)
    return [ln for ln in block.splitlines() if ln.startswith("rag-docs ")]


def test_live_md_plan_is_61_calls_with_both_answer_models_and_one_judge():
    cmds = live_md_commands()
    assert [c.split()[1] for c in cmds] == ["preflight", "answer", "answer", "judge", "report"]
    assert all("--budget 61" in c for c in cmds if "--provider claude-cli" in c)
    joined = " ".join(cmds)
    assert "--model claude-sonnet-5-5" in cmds[1] and "--model claude-opus-5-5" in cmds[2]
    assert "--model claude-sonnet-5-5" in cmds[3] and "haiku" not in joined


def test_live_md_commands_run_as_written_within_the_cap(tmp_path):
    work = tmp_path / "repo"
    for name in ("corpus", "evals"):
        shutil.copytree(ROOT / name, work / name)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    fake = bindir / "claude"
    fixture = str(CAPTURED / "claude-cli-success.synthetic.json")
    fake.write_text(FAKE_CLAUDE.format(python=sys.executable, address=ADDRESS, fixture=fixture))
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    env = {**os.environ, "PATH": f"{bindir}{os.pathsep}{os.environ['PATH']}"}
    swap = '--embedder fastembed --model-cache "$RAG_DOCS_MODEL_CACHE"'
    for cmd in live_md_commands():
        assert swap in cmd or cmd.split()[1] in ("preflight", "report")
        argv = [
            sys.executable,
            "-m",
            "rag_docs",
            *shlex.split(cmd.replace(swap, "--embedder hash"))[1:],
        ]
        proc = subprocess.run(argv, cwd=work, env=env, capture_output=True, text=True)
        assert proc.returncode == 0, (cmd, proc.stderr)
    calls = [json.loads(x) for x in (work / "results/live/calls.jsonl").read_text().splitlines()]
    assert len(calls) == 61
    assert [c["kind"] for c in calls].count("judge") == 30 and calls[0]["kind"] == "preflight"
    again = subprocess.run(
        argv[:3]
        + [
            "preflight",
            "--provider",
            "claude-cli",
            "--calls",
            "results/live/calls.jsonl",
            "--budget",
            "61",
        ],
        cwd=work,
        env=env,
        capture_output=True,
        text=True,
    )
    assert again.returncode == 1 and "cap 61 reached" in again.stderr
    summary = json.loads((work / "results/live/answers-summary.json").read_text())
    assert set(summary["models"]) == {"claude-sonnet-5-5", "claude-opus-5-5"}
    assert all(m["answers"] == 15 and m["judged"] == 15 for m in summary["models"].values())
    invented = json.loads((CAPTURED / "claude-cli-success.synthetic.json").read_text())
    for path in (work / "results").rglob("*"):
        if path.is_file() and path.suffix in (".jsonl", ".json"):
            text = path.read_text()
            assert ADDRESS not in text, path.name
            assert invented["session_id"] not in text and invented["uuid"] not in text, path.name
    rows = (work / "results/live/answers-claude-sonnet-5-5.jsonl").read_text()
    assert "<email>" in rows
