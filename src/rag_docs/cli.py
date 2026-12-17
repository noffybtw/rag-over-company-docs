"""Command line. Offline by default (hash embedder, fake provider); exit 0 ok, 1 stopped or a
check failed, 2 bad input (one error line, no traceback)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import live
from .answer import ask, fake_answerer
from .embed import EmbedderError, get_embedder
from .evaluate import QuestionError, evaluate, load_questions, write_eval
from .index import Index, IndexFileError
from .ingest import IngestError
from .judge import fake_judge
from .pipeline import INDEX_NAME, build
from .providers import (
    ANSWER_MODELS,
    HARD_CAP,
    JUDGE_MODEL,
    CallBudget,
    ClaudeCliProvider,
    FakeProvider,
    ProviderError,
    StopRun,
    append_row,
)
from .render import render_corpus
from .retrieve import METHODS, search

DEMO_QUESTIONS = (
    "How many days of paid annual leave does a full-time employee get?",
    "How much is paid per mile when I use my own car for work?",
    "What is the company's policy on bringing pets to the office?",
)


class UsageError(ValueError):
    pass


def open_index(args) -> tuple[Index, object]:
    embedder = get_embedder(args.embedder, args.model_cache)
    build_dir = Path(args.build)
    if not (build_dir / INDEX_NAME).is_file():
        build(Path(args.corpus), build_dir, embedder)
    index = Index(build_dir / INDEX_NAME)
    index.check_embedder(embedder)
    return index, embedder


def provider_for(args, model: str, role: str):
    if args.provider == "fake":
        return FakeProvider(fake_judge if role == "judge" else fake_answerer(), model=model)
    if args.calls is None:
        raise UsageError("--calls FILE is required with --provider claude-cli")
    return ClaudeCliProvider(model, CallBudget(Path(args.calls), args.budget))


def cmd_render(args) -> int:
    paths = render_corpus(Path(args.corpus), Path(args.out))
    print(f"rendered {len(paths)} PDF(s) into {args.out}")
    return 0


def cmd_index(args) -> int:
    index, _ = open_index(args)
    print(
        f"index {Path(args.build) / INDEX_NAME}: {len(index.chunks)} chunks, {index.embedder_name}"
    )
    return 0


def cmd_chunks(args) -> int:
    index, _ = open_index(args)
    for c in index.chunks:
        print(f"{c.id}\t{c.section}\t{' '.join(c.text.split())[:110]}")
    return 0


def cmd_search(args) -> int:
    index, embedder = open_index(args)
    for h in search(index, embedder, args.question, args.method, args.k):
        c = index.by_id[h.chunk_id]
        print(f"{h.rank}. {h.chunk_id} (page {c.page}, {c.section}) {h.score:.4f}")
    return 0


def cmd_eval(args) -> int:
    questions = load_questions(Path(args.questions))
    index, embedder = open_index(args)
    rows, summary = evaluate(index, embedder, questions, args.k)
    paths = write_eval(Path(args.out), rows, summary)
    print(paths[2].read_text(encoding="utf-8"), end="")
    print(f"written to {args.out}")
    return 0


def cmd_ask(args) -> int:
    index, embedder = open_index(args)
    hits = search(index, embedder, args.question, "hybrid", args.k)
    chunks = [index.by_id[h.chunk_id] for h in hits]
    row = ask(provider_for(args, args.model, "answer"), args.question, chunks)
    print("refused" if row["refused"] else row["answer"])
    if row["citations"]:
        print("cites: " + ", ".join(row["citations"]))
    for p in row["problems"]:
        print(f"check: {p}")
    return 0


def cmd_preflight(args) -> int:
    ok = live.preflight(provider_for(args, args.model, "answer"))
    print("preflight ok" if ok else "preflight: reply without pong")
    return 0 if ok else 1


def selected(questions, live_only: bool):
    return [q for q in questions if q.live] if live_only else questions


def cmd_answer(args) -> int:
    questions = selected(load_questions(Path(args.questions)), args.live_only)
    index, embedder = open_index(args)
    n = live.run_answers(
        questions, index, embedder, provider_for(args, args.model, "answer"), Path(args.out), args.k
    )
    print(f"answered {n} question(s) with {args.model} -> {args.out}")
    return 0


def cmd_judge(args) -> int:
    index, _ = open_index(args)
    files = [Path(a) for a in args.answers]
    n = live.run_judgments(files, index, provider_for(args, args.model, "judge"), Path(args.out))
    print(f"judged {n} answer(s) with {args.model} -> {args.out}")
    return 0


def cmd_report(args) -> int:
    questions = selected(load_questions(Path(args.questions)), args.live_only)
    summary = live.summarise(questions, [Path(a) for a in args.answers], Path(args.judgments))
    path = live.write_summary(Path(args.out), summary)
    print(json.dumps(summary["models"], indent=2, sort_keys=True))
    print(f"written to {path}")
    return 0


def cmd_demo(args) -> int:
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise UsageError(f"{args.out} is not empty; pass a new --out dir")
    args.build = str(out / "build")
    index, embedder = open_index(args)
    provider = FakeProvider(fake_answerer(), model="fake-model")
    for i, q in enumerate(DEMO_QUESTIONS, 1):
        chunks = [index.by_id[h.chunk_id] for h in search(index, embedder, q, "hybrid", 5)]
        row = ask(provider, q, chunks, item=f"demo-{i}")
        append_row(out / "demo-answers.jsonl", {"id": f"demo-{i}", **row})
        print(f"Q: {q}")
        print("A: " + ("refused" if row["refused"] else row["answer"]))
        if row["citations"]:
            print("   cites " + ", ".join(row["citations"]))
    print(f"demo output written to {out / 'demo-answers.jsonl'}")
    return 0


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rag-docs", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, func, help_text, index=True, provider=False):
        s = sub.add_parser(name, help=help_text)
        s.set_defaults(func=func)
        if index:
            s.add_argument("--corpus", default="corpus", help="Markdown corpus dir")
            s.add_argument("--build", default="results/tmp/build", help="dir for PDFs + index")
            s.add_argument("--embedder", default="hash", choices=["hash", "fastembed"])
            s.add_argument("--model-cache", help="fastembed cache dir (model files, no download)")
            s.add_argument("-k", type=int, default=5)
        if provider:
            s.add_argument("--provider", default="fake", choices=["fake", "claude-cli"])
            s.add_argument("--calls", help="counter file of the live-call cap (claude-cli)")
            s.add_argument("--budget", type=int, default=0, help=f"live-call cap, 0-{HARD_CAP}")
        return s

    s = add("render", cmd_render, "render corpus/*.md to PDF", index=False)
    s.add_argument("--corpus", default="corpus")
    s.add_argument("--out", required=True)
    add("index", cmd_index, "render and index the corpus into --build")
    add("chunks", cmd_chunks, "list chunk ids")
    s = add("search", cmd_search, "top-k chunks for a question")
    s.add_argument("question")
    s.add_argument("--method", default="hybrid", choices=METHODS)
    s = add("eval-retrieval", cmd_eval, "recall@k and MRR for bm25, dense, hybrid")
    s.add_argument("--questions", default="evals/questions.yaml")
    s.add_argument("--out", required=True)
    s = add("ask", cmd_ask, "answer one question", provider=True)
    s.add_argument("question")
    s.add_argument("--model", default=ANSWER_MODELS[0])
    s = add(
        "preflight",
        cmd_preflight,
        "one counted call that must answer pong",
        index=False,
        provider=True,
    )
    s.add_argument("--model", default=ANSWER_MODELS[0])
    for name, func, role in (("answer", cmd_answer, "answer"), ("judge", cmd_judge, "judge")):
        s = add(name, func, f"{role} batch (resumable)", provider=True)
        s.add_argument("--model", default=JUDGE_MODEL if role == "judge" else ANSWER_MODELS[0])
        s.add_argument("--out", required=True)
        if role == "answer":
            s.add_argument("--questions", default="evals/questions.yaml")
            s.add_argument(
                "--live-only", action="store_true", help="only questions with live: true"
            )
        else:
            s.add_argument("--answers", nargs="+", required=True)
    s = add("report", cmd_report, "summary of answer and judge rows", index=False)
    s.add_argument("--questions", default="evals/questions.yaml")
    s.add_argument("--live-only", action="store_true")
    s.add_argument("--answers", nargs="+", required=True)
    s.add_argument("--judgments", required=True)
    s.add_argument("--out", required=True)
    s = add("demo", cmd_demo, "offline: build, retrieve, answer three questions with the fake")
    s.add_argument("--out", default="results/tmp/demo")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        return args.func(args)
    except StopRun as exc:
        print(f"rag-docs: stopped: {exc}", file=sys.stderr)
        return 1
    except ProviderError as exc:
        print(f"rag-docs: provider error: {exc}", file=sys.stderr)
        return 1
    except (
        UsageError,
        QuestionError,
        IngestError,
        IndexFileError,
        EmbedderError,
        ValueError,
    ) as exc:
        print(f"rag-docs: error: {exc}", file=sys.stderr)
        return 2
    except OSError as exc:
        print(f"rag-docs: error: {type(exc).__name__}: {exc.strerror or exc}", file=sys.stderr)
        return 2
