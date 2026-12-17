from __future__ import annotations

import json
import subprocess
import sys

import pytest

from rag_docs.providers import HARD_CAP, BudgetExceeded, CallBudget


def fixed_now():
    return "2026-12-17T00:00:00+00:00"


def test_cap_holds_and_counts_persist_across_instances(tmp_path):
    path = tmp_path / "calls.jsonl"
    assert CallBudget(path, 2, fixed_now).spend("preflight", "m") == 1
    assert CallBudget(path, 2, fixed_now).spend("retry", "m", "q1") == 2
    with pytest.raises(BudgetExceeded):
        CallBudget(path, 2, fixed_now).spend("call", "m")
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    assert [r["n"] for r in rows] == [1, 2] and rows[1]["kind"] == "retry"
    assert CallBudget(path, 2).used() == 2


def test_cap_n_allows_exactly_n_calls(tmp_path):
    budget = CallBudget(tmp_path / "c.jsonl", 3, fixed_now)
    assert [budget.spend("call", "m") for _ in range(3)] == [1, 2, 3]
    with pytest.raises(BudgetExceeded):
        budget.spend("call", "m")
    assert budget.used() == 3


@pytest.mark.parametrize("cap", [-1, HARD_CAP + 1])
def test_cap_outside_the_hard_cap_is_refused(tmp_path, cap):
    with pytest.raises(ValueError):
        CallBudget(tmp_path / "c.jsonl", cap)


RACER = """
import pathlib, sys
from rag_docs.providers import BudgetExceeded, CallBudget
path, start = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
while not start.exists():
    pass
taken = 0
budget = CallBudget(path, 20, lambda: "2026-12-17T00:00:00+00:00")
for _ in range(20):
    try:
        budget.spend("call", "m")
        taken += 1
    except BudgetExceeded:
        break
print(taken)
"""


def test_parallel_processes_never_pass_the_cap(tmp_path):
    path, start = tmp_path / "calls.jsonl", tmp_path / "start"
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", RACER, str(path), str(start)], stdout=subprocess.PIPE, text=True
        )
        for _ in range(6)
    ]
    start.write_text("go")  # every process spins until this file exists, so they really race
    taken = [int(p.communicate(timeout=60)[0]) for p in procs]
    assert sum(taken) == 20
    assert len(path.read_text().splitlines()) == 20
