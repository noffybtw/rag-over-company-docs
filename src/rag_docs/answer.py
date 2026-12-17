"""Answer with citations, then check it in code before anyone sees it.

The model gets the top-k chunks with their ids and must reply with one JSON object
(`Answer`). Checks, all in code:
- citation check: every cited id must be one of the retrieved chunks;
- refusal rule: an answer that is not a refusal must cite at least one chunk and say something;
  a refusal cites nothing. Any failed check, or a reply that is not valid JSON, turns the final
  output into a refusal (fail closed), and the reason is kept in `problems`.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .chunk import Chunk
from .index import STOPWORDS
from .providers import Provider

REFUSAL = "The documents do not say."
SYSTEM = (
    "You answer questions about the internal policies of one company, using only the numbered "
    "context chunks you are given. Reply with exactly one JSON object and nothing else:\n"
    '{"answer": "<one to three sentences>", "citations": ["<chunk id>", ...], "refused": false}\n'
    "Cite the id of every chunk your answer uses, copied exactly from the context. If the chunks "
    'do not contain the answer, reply {"answer": "", "citations": [], "refused": true}. Do not '
    "use outside knowledge and do not guess."
)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    answer: str
    citations: list[str] = Field(default_factory=list)
    refused: bool


class AnswerFormatError(ValueError):
    """The reply is not one JSON object of the Answer shape."""


def _escape(text: str) -> str:
    # a chunk or a question cannot close the tags it is wrapped in
    return text.replace("</", "&lt;/")


def build_user_prompt(question: str, chunks: list[Chunk]) -> str:
    parts = ["<context>"]
    for c in chunks:
        parts.append(
            f'<chunk id="{c.id}" document="{_escape(c.title)}" page="{c.page}">\n'
            f"{_escape(c.section)}\n{_escape(c.text)}\n</chunk>"
        )
    parts.append("</context>")
    parts.append(f"<question>{_escape(question)}</question>")
    return "\n".join(parts)


FENCE = re.compile(r"^```(?:json)?\s*\n(.*)\n```$", re.S)


def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise AnswerFormatError("duplicate key in the reply")
    return dict(pairs)


def parse_answer(text: str) -> Answer:
    """One JSON object, optionally inside a single ```json fence; nothing else is accepted."""
    body = text.strip()
    m = FENCE.match(body)
    if m:
        body = m.group(1).strip()
    try:
        data = json.loads(body, object_pairs_hook=_no_duplicates)
    except json.JSONDecodeError:
        raise AnswerFormatError("reply is not JSON") from None
    try:
        return Answer.model_validate(data)
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(p) for p in first["loc"]) or "reply"
        raise AnswerFormatError(f"reply does not match the schema: {where}") from None


def check_answer(answer: Answer, retrieved_ids: list[str]) -> list[str]:
    """Problems with an answer; empty means it may be shown."""
    problems: list[str] = []
    allowed = set(retrieved_ids)
    for cid in answer.citations:
        if cid not in allowed:
            problems.append(f"cites {cid!r}, which is not among the retrieved chunks")
    if answer.refused:
        if answer.citations:
            problems.append("a refusal must not cite chunks")
    else:
        if not answer.citations:
            problems.append("an answer must cite at least one retrieved chunk")
        if not answer.answer.strip():
            problems.append("an answer that is not a refusal must not be empty")
    return problems


@dataclass(frozen=True)
class Outcome:
    answer: str
    citations: list[str]
    refused: bool
    accepted: bool  # the model's reply passed every check as it was
    problems: list[str]


def decide(reply_text: str, retrieved_ids: list[str]) -> Outcome:
    """Parse and check a reply; any problem makes the final output a refusal."""
    try:
        parsed = parse_answer(reply_text)
    except AnswerFormatError as exc:
        return Outcome(REFUSAL, [], True, False, [str(exc)])
    problems = check_answer(parsed, retrieved_ids)
    if problems:
        return Outcome(REFUSAL, [], True, False, problems)
    if parsed.refused:
        return Outcome(REFUSAL, [], True, True, [])
    return Outcome(parsed.answer.strip(), list(dict.fromkeys(parsed.citations)), False, True, [])


def ask(provider: Provider, question: str, chunks: list[Chunk], item: str = "") -> dict:
    """One answer call; returns a row (masked when written with providers.append_row)."""
    ids = [c.id for c in chunks]
    done = provider.complete(SYSTEM, build_user_prompt(question, chunks), "call", item)
    out = decide(done.text, ids)
    return {
        "question": question,
        "retrieved": ids,
        "reply": done.text,
        "answer": out.answer,
        "citations": out.citations,
        "refused": out.refused,
        "accepted": out.accepted,
        "problems": out.problems,
        "requested_model": done.requested_model,
        "reported_model": done.reported_model,
        "cost_usd": done.cost_usd,
        "duration_ms": done.duration_ms,
        "envelope": done.envelope,
    }


# ---- offline stand-in for a model (demo and tests) ------------------------------------------

CHUNK_RE = re.compile(r'<chunk id="([^"]+)"[^>]*>\n(.*?)\n</chunk>', re.S)
QUESTION_RE = re.compile(r"<question>(.*?)</question>", re.S)
WORDS = re.compile(r"[a-z0-9]+")


def fake_answerer(min_overlap: int = 3):
    """respond(system, user) for FakeProvider: cite the chunk sharing most question words.

    Below min_overlap shared words it refuses. Deterministic, a word-overlap rule, not a model.
    """

    def respond(system: str, user: str) -> str:
        q = QUESTION_RE.search(user)
        qwords = {w for w in WORDS.findall((q.group(1) if q else "").lower()) if w not in STOPWORDS}
        best, best_n = None, 0
        for cid, body in CHUNK_RE.findall(user):
            n = len(qwords & set(WORDS.findall(body.lower())))
            if n > best_n:
                best, best_n = (cid, body), n
        if best is None or best_n < min_overlap:
            return json.dumps({"answer": "", "citations": [], "refused": True})
        lines = best[1].split("\n")[1:]  # the first line is the section name
        sentences = [x for ln in lines for x in re.split(r"(?<=[.!?])\s", ln) if len(x.split()) > 3]
        sentence = max(
            sentences or lines, key=lambda x: len(qwords & set(WORDS.findall(x.lower())))
        ).strip()
        return json.dumps({"answer": sentence, "citations": [best[0]], "refused": False})

    return respond
