"""LLM providers: fake (default, offline) and claude-cli (live, counted against the cap)."""

from .base import (
    BudgetExceeded,
    Completion,
    Provider,
    ProviderDown,
    ProviderError,
    StopRun,
    append_row,
    read_rows,
    scrub,
)
from .budget import HARD_CAP, CallBudget
from .claude_cli import ANSWER_MODELS, JUDGE_MODEL, ClaudeCliProvider
from .fake import FakeProvider

__all__ = [
    "ANSWER_MODELS",
    "HARD_CAP",
    "JUDGE_MODEL",
    "BudgetExceeded",
    "CallBudget",
    "ClaudeCliProvider",
    "Completion",
    "FakeProvider",
    "Provider",
    "ProviderDown",
    "ProviderError",
    "StopRun",
    "append_row",
    "read_rows",
    "scrub",
]
