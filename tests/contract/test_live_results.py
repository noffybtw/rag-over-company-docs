"""The committed live run (results/live) pinned to its raw rows.

The summary file is what a fresh `report` writes; a recount of the raw rows gives the same
numbers; no file holds an address or a real id; the counter file has the planned shape; and
every live number in README.md and docs/RESULTS.md equals the summary file."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
from collections import Counter

from conftest import ROOT

LIVE = ROOT / "results" / "live"
MODELS = ("claude-sonnet-5-5", "claude-opus-5-5")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[A-Za-z]{2,}")
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.I)
PLACEHOLDERS = {"aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee1", "aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeee2"}

_spec = importlib.util.spec_from_file_location(
    "check_results", ROOT / "scripts" / "check_results.py"
)
check_results = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_results)


def jsonl(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def summary():
    return json.loads((LIVE / "answers-summary.json").read_text(encoding="utf-8"))


def test_fresh_report_over_the_committed_rows_equals_the_committed_summary(tmp_path):
    argv = [sys.executable, "-m", "rag_docs", "report", "--live-only", "--answers"]
    argv += [f"results/live/answers-{m}.jsonl" for m in MODELS]
    argv += ["--judgments", "results/live/judgments.jsonl", "--out", str(tmp_path)]
    proc = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "answers-summary.json").read_bytes() == (
        LIVE / "answers-summary.json"
    ).read_bytes()


def test_summary_numbers_equal_a_recount_of_the_raw_rows():
    s = summary()
    verdicts = jsonl(LIVE / "judgments.jsonl")
    assert s["questions"] == 15 and set(s["models"]) == set(MODELS)
    assert s["judge_cost_usd_total"] == round(sum(v["cost_usd"] for v in verdicts), 6)
    for model in MODELS:
        m, rows = s["models"][model], jsonl(LIVE / f"answers-{model}.jsonl")
        mine = [v for v in verdicts if v["answer_model"] == model]
        costs, ms = [r["cost_usd"] for r in rows], sorted(r["duration_ms"] for r in rows)
        assert len(rows) == m["answers"] == len({r["id"] for r in rows}) == 15
        assert m["cites_gold"] == sum(
            bool(set(r["citations"]) & set(r["gold"])) for r in rows if r["gold"]
        )
        assert m["refusal_correct"] == sum(r["refused"] == (not r["gold"]) for r in rows)
        assert m["answerable_answered"] == sum(not r["refused"] for r in rows if r["gold"])
        assert m["unanswerable_refused"] == sum(r["refused"] for r in rows if not r["gold"])
        assert m["answer_cost_usd_mean"] == round(sum(costs) / len(costs), 4)
        assert m["answer_cost_usd_total"] == round(sum(costs), 6)
        assert m["answer_latency_ms_p50"] == ms[len(ms) // 2]
        assert m["judged"] == len(mine) == 15 and m["judge_errors"] == 0 and m["missing"] == []
        for crit, mean in m["judge_means"].items():
            assert mean == round(sum(v["scores"][crit] for v in mine) / len(mine), 4)


def test_committed_live_files_hold_no_address_no_other_id_and_the_planned_calls():
    files = [p for p in LIVE.rglob("*") if p.is_file()]
    assert {p.name for p in files} >= {
        "answers-summary.json",
        "calls.jsonl",
        "judgments.jsonl",
        "run-log.txt",
    }
    found = set()
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not EMAIL.search(text), path.name
        found |= set(UUID.findall(text))
    assert found == PLACEHOLDERS
    calls = jsonl(LIVE / "calls.jsonl")
    assert len(calls) == 61 and [c["n"] for c in calls] == list(range(1, 62))
    assert Counter(c["kind"] for c in calls) == {"preflight": 1, "call": 30, "judge": 30}
    per_item = Counter((c["kind"], c["model"], c["item"]) for c in calls)
    # no retry: preflight and each answer item once, each judge item twice (once per answer model)
    shape = Counter((kind, n) for (kind, _, _), n in per_item.items())
    assert shape == {("preflight", 1): 1, ("call", 1): 30, ("judge", 2): 15}


def expected_value(metric: str, s: dict, calls: int) -> str:
    """The value a live RESULTS row must hold, read from the summary file (never typed here)."""
    if metric.startswith("judge cost"):
        return str(s["judge_cost_usd_total"])
    if metric.startswith("counted live calls"):
        return str(calls)
    model, _, what = metric.partition(": ")
    m = s["models"][model]
    for needle, value in (
        ("cite the gold chunk", m["cites_gold"]),
        ("answerable questions answered", m["refusal_correct"]),
        ("mean answer relevance", m["judge_means"]["answer_relevance"]),
        ("mean groundedness", m["judge_means"]["groundedness"]),
        ("mean context relevance", m["judge_means"]["context_relevance"]),
        ("mean cost per answer", m["answer_cost_usd_mean"]),
        ("p50 latency", m["answer_latency_ms_p50"]),
    ):
        if needle in what:
            return str(value)
    raise AssertionError(f"no summary value for the row {metric!r}")


def test_every_live_number_in_results_and_readme_equals_the_summary_file():
    s = summary()
    rows, problems = check_results.parse_results(
        (ROOT / "docs" / "RESULTS.md").read_text(encoding="utf-8")
    )
    assert problems == []
    live_rows = {rid: r for rid, r in rows.items() if r["Environment"] == "E3"}
    assert len(live_rows) == 16  # 7 per answer model, the judge cost, the calls used
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for rid, row in live_rows.items():
        want = expected_value(row["Metric"], s, len(jsonl(LIVE / "calls.jsonl")))
        assert row["Value"] == want, rid
        assert row["Raw"].startswith("results/live/") and (ROOT / row["Raw"]).is_file(), rid
        quoted = re.findall(rf"([0-9][0-9.,]*) \[{rid}\]", readme)
        assert quoted and set(quoted) == {want}, f"README does not quote {rid} as {want}"
    assert "plan, not run yet" not in (ROOT / "docs" / "LIVE.md").read_text(encoding="utf-8")
    assert (
        "not run yet" not in readme
        and "Used: 61 of 61" in (ROOT / "docs" / "RESULTS.md").read_text()
    )
    assert "ceiling effect" in readme and "human labels" in readme and "as good as" not in readme
