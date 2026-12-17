"""claude-cli provider: one `claude -p` process per call (CONVENTIONS 5.1).

Flags as confirmed with `claude --help` (claude CLI 2.1.299): no tools, no MCP servers, no
settings files, no CLAUDE.md / skills / plugins / hooks, no slash commands, no session file. The
system text goes in `--system-prompt`, the user text on stdin, and every call runs in a fresh
empty temp directory (left in place). Each attempt is counted in the budget before the process
starts. A timeout or an unreadable reply gets one retry (counted too); an error envelope or a
binary that cannot start stops the batch (ProviderDown) without a retry.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from collections.abc import Callable
from typing import Any

from .base import Completion, ProviderDown, ProviderError, model_cost, reported_model
from .budget import CallBudget

BASE_ARGS = (
    "-p",
    "--output-format",
    "json",
    "--tools",
    "",
    "--strict-mcp-config",
    "--mcp-config",
    '{"mcpServers":{}}',
    "--restricted",
    "--safe-mode",
    "--disable-slash-commands",
    "--no-session-persistence",
)
ANSWER_MODELS = ("claude-sonnet-5-5", "claude-opus-5-5")
JUDGE_MODEL = "claude-sonnet-5-5"


def read_envelope(stdout: str) -> dict:
    """The result envelope as a dict; ValueError when stdout is not one, ProviderDown when it is
    an error envelope (checked before the result text, so `result: null` stops too)."""
    data = json.loads(stdout)
    if not isinstance(data, dict) or data.get("type") != "result":
        raise ValueError("not a claude CLI result envelope")
    if data.get("is_error") is True:
        raise ProviderDown("the claude CLI returned an error envelope (is_error is true)")
    if not isinstance(data.get("result"), str) or not isinstance(data.get("is_error"), bool):
        raise ValueError("result envelope without result text or is_error flag")
    return data


class ClaudeCliProvider:
    name = "claude-cli"

    def __init__(
        self,
        model: str,
        budget: CallBudget,
        timeout_s: float = 180,
        executable: str = "claude",
        runner: Callable[..., Any] = subprocess.run,
        workdir_factory: Callable[[], str] = lambda: tempfile.mkdtemp(prefix="rag-docs-cli-"),
        retries: int = 1,
    ):
        self.model = model
        self.budget = budget
        self.timeout_s = timeout_s
        self.executable = executable
        self.runner = runner
        self.workdir_factory = workdir_factory
        self.retries = retries

    def argv(self, system: str) -> list[str]:
        return [self.executable, *BASE_ARGS, "--model", self.model, "--system-prompt", system]

    def _attempt(self, system: str, user: str, kind: str, item: str) -> Completion | None:
        self.budget.spend(kind, self.model, item)
        try:
            proc = self.runner(
                self.argv(system),
                input=user,
                capture_output=True,
                text=True,
                timeout=self.timeout_s,
                cwd=self.workdir_factory(),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None
        except OSError as exc:
            raise ProviderDown(f"cannot start {self.executable!r}: {type(exc).__name__}") from None
        try:
            env = read_envelope(proc.stdout)
        except (ValueError, TypeError, RecursionError):
            return None
        model = reported_model(env, self.model)
        duration = env.get("duration_ms")
        return Completion(
            text=env["result"],
            requested_model=self.model,
            reported_model=model,
            cost_usd=model_cost(env, model),
            duration_ms=int(duration) if isinstance(duration, int | float) else None,
            envelope=env,
        )

    def complete(self, system: str, user: str, kind: str = "call", item: str = "") -> Completion:
        done = self._attempt(system, user, kind, item)
        for _ in range(self.retries):
            if done is not None:
                break
            done = self._attempt(system, user, "retry", item)
        if done is None:
            raise ProviderError(f"no valid reply from the claude CLI for {item or kind!r}")
        return done
