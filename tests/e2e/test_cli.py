"""End to end, offline: the CLI as a user runs it (hash embedder, fake provider)."""

from __future__ import annotations

import html
import json
import re
import subprocess
import sys

import pytest
from conftest import ROOT

from rag_docs.cli import main


def run(*args, cwd=ROOT):
    return subprocess.run(
        [sys.executable, "-m", "rag_docs", *args], cwd=cwd, capture_output=True, text=True
    )


def test_demo_runs_offline_and_says_where_the_output_went(tmp_path):
    out = tmp_path / "demo"
    proc = run("demo", "--out", str(out))
    assert proc.returncode == 0, proc.stderr
    assert f"demo output written to {out / 'demo-answers.jsonl'}" in proc.stdout
    rows = [json.loads(x) for x in (out / "demo-answers.jsonl").read_text().splitlines()]
    assert [r["refused"] for r in rows] == [False, False, True]
    assert rows[0]["citations"] == ["annual-leave-p1-2"]
    assert "26 days" in rows[0]["answer"]


def test_demo_picture_shows_the_output_of_a_fresh_demo_run(tmp_path):
    out = tmp_path / "results" / "tmp" / "demo"
    proc = run("demo", "--out", "results/tmp/demo", "--corpus", str(ROOT / "corpus"), cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    svg = (ROOT / "docs" / "demo.svg").read_text(encoding="utf-8")
    shown = [html.unescape(x) for x in re.findall(r'xml:space="preserve">(.*?)</text>', svg)]
    assert shown == ["$ python -m rag_docs demo", *proc.stdout.splitlines()]
    assert (out / "demo-answers.jsonl").is_file()


def test_demo_refuses_a_non_empty_out_dir(tmp_path):
    (tmp_path / "keep.txt").write_text("x")
    assert main(["demo", "--out", str(tmp_path)]) == 2
    assert (tmp_path / "keep.txt").read_text() == "x"


def test_search_prints_ranked_chunks_with_pages(tmp_path):
    proc = run("search", "hotel cap in Zurich", "--build", str(tmp_path / "b"), "-k", "3")
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert len(lines) == 3 and lines[0].startswith("1. ")
    assert "(page " in lines[0]


def test_eval_retrieval_writes_summary_files(tmp_path):
    proc = run("eval-retrieval", "--build", str(tmp_path / "b"), "--out", str(tmp_path / "e"))
    assert proc.returncode == 0, proc.stderr
    summary = json.loads((tmp_path / "e" / "summary.json").read_text())
    assert summary["scored"] == 34 and summary["embedder"] == "hash-512"
    assert "| hybrid |" in proc.stdout


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (
            ["eval-retrieval", "--questions", "missing.yaml", "--out", "x"],
            "cannot read missing.yaml",
        ),
        (["index", "--corpus", "no-such-dir", "--build", "{tmp}/b"], "no .md files"),
        (["index", "--embedder", "fastembed", "--build", "{tmp}/b"], "--model-cache"),
        (["ask", "q?", "--provider", "claude-cli", "--build", "{tmp}/b"], "--calls"),
        (["preflight", "--provider", "claude-cli", "--calls", "{tmp}/c", "--budget", "62"], "cap"),
    ],
)
def test_bad_input_is_one_error_line_and_exit_2(tmp_path, args, message):
    proc = run(*[a.replace("{tmp}", str(tmp_path)) for a in args])
    assert proc.returncode == 2, proc.stderr
    assert proc.stderr.count("\n") == 1 and "Traceback" not in proc.stderr
    assert message in proc.stderr


def test_cap_zero_refuses_the_preflight_without_starting_anything(tmp_path):
    proc = run("preflight", "--provider", "claude-cli", "--calls", str(tmp_path / "c.jsonl"))
    assert proc.returncode == 1 and "cap 0 reached" in proc.stderr
    assert not (tmp_path / "c.jsonl").read_text().strip()
