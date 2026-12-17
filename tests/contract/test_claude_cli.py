"""claude-cli provider against an injected runner returning the synthetic success envelope."""

from __future__ import annotations

import json
import subprocess

import pytest
from conftest import BAD, CAPTURED, load_captured

from rag_docs.providers import (
    BudgetExceeded,
    CallBudget,
    ClaudeCliProvider,
    ProviderDown,
    ProviderError,
)
from rag_docs.providers.fake import ENVELOPE


class Runner:
    def __init__(self, *outputs):
        self.outputs = list(outputs)
        self.calls = []

    def __call__(self, argv, **kw):
        self.calls.append((argv, kw))
        out = self.outputs.pop(0)
        if out is TimeoutError:
            raise subprocess.TimeoutExpired(argv, kw["timeout"])
        if isinstance(out, BaseException):
            raise out
        return subprocess.CompletedProcess(argv, 0, out, "")


def success(**changes) -> str:
    env = load_captured("claude-cli-success.synthetic.json")
    env.update(changes)
    return json.dumps(env)


def provider(tmp_path, runner, cap=5, model="claude-sonnet-5-5"):
    dirs = iter(str(tmp_path / f"cwd{i}") for i in range(20))
    budget = CallBudget(tmp_path / "calls.jsonl", cap, lambda: "2026-12-17T00:00:00+00:00")
    return ClaudeCliProvider(model, budget, runner=runner, workdir_factory=lambda: next(dirs))


def kinds(tmp_path):
    return [json.loads(x)["kind"] for x in (tmp_path / "calls.jsonl").read_text().splitlines()]


def test_argv_disables_tools_mcp_settings_and_session_files(tmp_path):
    argv = provider(tmp_path, Runner(), model="claude-opus-5-5").argv("SYSTEM TEXT")
    assert argv[:2] == ["claude", "-p"]
    assert argv[argv.index("--model") + 1] == "claude-opus-5-5"
    assert argv[argv.index("--output-format") + 1] == "json"
    assert argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--mcp-config") + 1] == '{"mcpServers":{}}'
    assert argv[argv.index("--system-prompt") + 1] == "SYSTEM TEXT"
    for flag in (
        "--strict-mcp-config",
        "--restricted",
        "--safe-mode",
        "--disable-slash-commands",
        "--no-session-persistence",
    ):
        assert flag in argv
    assert not [a for a in argv if "dangerously" in a or "bypass" in a or a == "--bare"]


def test_user_text_on_stdin_in_a_fresh_cwd_and_model_from_model_usage(tmp_path):
    runner = Runner(success())
    done = provider(tmp_path, runner).complete("sys", "the question", "call", "q1")
    argv, kw = runner.calls[0]
    assert kw["input"] == "the question" and "the question" not in argv
    assert kw["cwd"] == str(tmp_path / "cwd0") and kw["timeout"] == 180
    assert done.reported_model == "claude-sonnet-5-5"
    assert done.cost_usd == pytest.approx(0.0291) and done.duration_ms == 2640
    assert json.loads(done.text)["citations"] == ["annual-leave-p1-2"]
    assert kinds(tmp_path) == ["call"]


def test_other_model_in_model_usage_is_reported(tmp_path):
    env = load_captured("claude-cli-success.synthetic.json")
    env["modelUsage"] = {"claude-opus-5-5": env["modelUsage"]["claude-sonnet-5-5"]}
    done = provider(tmp_path, Runner(json.dumps(env))).complete("s", "u")
    assert done.requested_model == "claude-sonnet-5-5"
    assert done.reported_model == "claude-opus-5-5" and done.cost_usd == pytest.approx(0.0291)


def test_error_envelope_stops_without_retry(tmp_path):
    runner = Runner(success(is_error=True, modelUsage={}), success())
    with pytest.raises(ProviderDown, match="error envelope"):
        provider(tmp_path, runner).complete("s", "u")
    assert len(runner.calls) == 1 and kinds(tmp_path) == ["call"]


def test_error_envelope_with_null_result_stops_after_one_counted_call(tmp_path):
    runner = Runner(success(is_error=True, result=None, modelUsage={}), success())
    with pytest.raises(ProviderDown, match="error envelope"):
        provider(tmp_path, runner).complete("s", "u")
    assert len(runner.calls) == 1 and kinds(tmp_path) == ["call"]


def test_missing_binary_stops(tmp_path):
    with pytest.raises(ProviderDown, match="cannot start"):
        provider(tmp_path, Runner(FileNotFoundError(2, "x"))).complete("s", "u")


def test_bad_sample_truncated_json_is_retried_once_then_fails(tmp_path):
    bad = (BAD / "claude_cli_truncated.json").read_text()
    with pytest.raises(json.JSONDecodeError):
        json.loads(bad)
    with pytest.raises(ProviderError):
        provider(tmp_path, Runner(bad, bad)).complete("s", "u")
    assert kinds(tmp_path) == ["call", "retry"]


def test_timeout_then_success_counts_both(tmp_path):
    done = provider(tmp_path, Runner(TimeoutError, success())).complete("s", "u")
    assert done.reported_model == "claude-sonnet-5-5" and kinds(tmp_path) == ["call", "retry"]


def test_cap_refuses_before_the_process_starts(tmp_path):
    runner = Runner(success())
    with pytest.raises(BudgetExceeded):
        provider(tmp_path, runner, cap=0).complete("s", "u")
    assert runner.calls == []


def test_retry_stops_at_the_cap(tmp_path):
    runner = Runner("not json", success())
    with pytest.raises(BudgetExceeded):
        provider(tmp_path, runner, cap=1).complete("s", "u")
    assert len(runner.calls) == 1


def test_fake_envelope_follows_the_fixture_key_by_key():
    fixture = load_captured("claude-cli-success.synthetic.json")

    def paths(v, p=""):
        if isinstance(v, dict):
            return [(p, "dict")] + [x for k, w in v.items() for x in paths(w, f"{p}.{k}")]
        if isinstance(v, list):
            return [(p, "list")] + [x for w in v[:1] for x in paths(w, p + "[]")]
        return [(p, type(v).__name__)]

    fixture.pop("modelUsage")
    fake = dict(ENVELOPE)
    fake.pop("modelUsage")
    assert paths(fake) == paths(fixture)
    assert (CAPTURED / "claude-cli-success.synthetic.meta.json").is_file()
