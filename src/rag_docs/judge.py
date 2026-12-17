"""Triad judge: context relevance, groundedness, answer relevance, each scored 1-5 by one call.

The same judge model scores the answers of both answer models, so a difference between them is
not a difference between judges. The reply must be one strict JSON object; anything else is a
judge error, never a score.
"""

from __future__ import annotations

import json
import re

from .providers import Provider

VERSION = "triad-v1"
CRITERIA = ("context_relevance", "groundedness", "answer_relevance")
SYSTEM = (
    "You grade one answer of a retrieval system. Score each criterion from 1 (worst) to 5 (best):\n"
    "- context_relevance: do the context chunks hold what is needed to answer the question?\n"
    "- groundedness: is every claim of the answer supported by the context? A refusal is fully "
    "grounded.\n"
    "- answer_relevance: does the answer address the question? A refusal scores 5 only when the "
    "context really does not contain the answer, otherwise 1.\n"
    "Reply with exactly one JSON object and nothing else: "
    '{"context_relevance": n, "groundedness": n, "answer_relevance": n, "reason": "<one sentence>"}'
)


class JudgeError(ValueError):
    """The judge reply is not a valid verdict."""


def _esc(text: str) -> str:
    return text.replace("</", "&lt;/")


def build_user_prompt(question: str, context: list[tuple[str, str]], answer: str, refused: bool):
    lines = [f"<question>{_esc(question)}</question>", "<context>"]
    for cid, text in context:
        lines.append(f'<chunk id="{cid}">{_esc(text)}</chunk>')
    lines.append("</context>")
    shown = (
        "(refused: the system said the documents do not contain the answer)" if refused else answer
    )
    lines.append(f"<answer>{_esc(shown)}</answer>")
    return "\n".join(lines)


FENCE = re.compile(r"^```(?:json)?\s*\n(.*)\n```$", re.S)


def _pairs(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise JudgeError("duplicate key in the verdict")
    return dict(pairs)


def parse_verdict(text: str) -> dict:
    body = text.strip()
    m = FENCE.match(body)
    if m:
        body = m.group(1).strip()
    try:
        data = json.loads(body, object_pairs_hook=_pairs)
    except json.JSONDecodeError:
        raise JudgeError("verdict is not JSON") from None
    if not isinstance(data, dict) or set(data) != {*CRITERIA, "reason"}:
        raise JudgeError("verdict keys must be the three criteria and reason")
    for c in CRITERIA:
        v = data[c]
        if isinstance(v, bool) or not isinstance(v, int) or not 1 <= v <= 5:
            raise JudgeError(f"{c} must be an integer from 1 to 5")
    if not isinstance(data["reason"], str):
        raise JudgeError("reason must be text")
    return data


def judge(provider: Provider, question: str, context, answer: str, refused: bool, item: str = ""):
    """One judge call -> row. Stop errors (cap, dead CLI) propagate; a bad verdict is a row."""
    done = provider.complete(
        SYSTEM, build_user_prompt(question, context, answer, refused), "judge", item
    )
    row = {
        "judge_version": VERSION,
        "requested_model": done.requested_model,
        "reported_model": done.reported_model,
        "cost_usd": done.cost_usd,
        "duration_ms": done.duration_ms,
        "reply": done.text,
        "envelope": done.envelope,
    }
    try:
        row["scores"] = {c: v for c, v in parse_verdict(done.text).items() if c in CRITERIA}
        row["error"] = None
    except JudgeError as exc:
        row["scores"] = None
        row["error"] = str(exc)
    return row


def fake_judge(system: str, user: str) -> str:
    """Offline stand-in: fixed scores, lower answer relevance for refusals."""
    refused = "<answer>(refused:" in user
    return json.dumps(
        {
            "context_relevance": 4,
            "groundedness": 5,
            "answer_relevance": 3 if refused else 4,
            "reason": "fake judge: fixed scores",
        }
    )
