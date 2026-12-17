from __future__ import annotations

import json

import pytest

from rag_docs.answer import (
    REFUSAL,
    Answer,
    AnswerFormatError,
    build_user_prompt,
    check_answer,
    decide,
    fake_answerer,
    parse_answer,
)
from rag_docs.chunk import Chunk

RETRIEVED = ["leave-p1-2", "leave-p1-3"]


def reply(answer="26 days.", citations=("leave-p1-2",), refused=False):
    return json.dumps({"answer": answer, "citations": list(citations), "refused": refused})


def test_valid_answer_is_accepted_as_returned():
    out = decide(reply(citations=["leave-p1-2", "leave-p1-2"]), RETRIEVED)
    assert out.accepted and not out.refused and out.problems == []
    assert out.answer == "26 days." and out.citations == ["leave-p1-2"]


def test_citation_check_fails_on_an_id_outside_the_retrieved_set():
    problems = check_answer(Answer(answer="x", citations=["other-p9-9"], refused=False), RETRIEVED)
    assert problems == ["cites 'other-p9-9', which is not among the retrieved chunks"]


def test_citation_check_names_each_unknown_id_even_next_to_a_valid_one():
    problems = check_answer(
        Answer(answer="x", citations=["leave-p1-2", "made-up"], refused=False), RETRIEVED
    )
    assert len(problems) == 1 and "made-up" in problems[0]


def test_refusal_rule_answer_without_citation_fails():
    assert check_answer(Answer(answer="26 days", citations=[], refused=False), RETRIEVED) == [
        "an answer must cite at least one retrieved chunk"
    ]


def test_refusal_rule_refusal_with_citation_fails():
    problems = check_answer(Answer(answer="", citations=["leave-p1-2"], refused=True), RETRIEVED)
    assert problems == ["a refusal must not cite chunks"]


def test_refusal_rule_empty_answer_that_is_not_a_refusal_fails():
    problems = check_answer(Answer(answer=" ", citations=["leave-p1-2"], refused=False), RETRIEVED)
    assert problems == ["an answer that is not a refusal must not be empty"]


def test_any_failed_check_turns_the_output_into_a_refusal():
    out = decide(reply(citations=["nope"]), RETRIEVED)
    assert out.refused and not out.accepted and out.answer == REFUSAL and out.citations == []


def test_model_refusal_is_kept_as_an_accepted_refusal():
    out = decide(reply(answer="", citations=[], refused=True), RETRIEVED)
    assert out.refused and out.accepted and out.answer == REFUSAL


@pytest.mark.parametrize(
    "text",
    [
        "The answer is 26 days.",
        '{"answer": "x", "citations": ["leave-p1-2"]}',
        '{"answer": "x", "citations": ["leave-p1-2"], "refused": false, "extra": 1}',
        '{"answer": "x", "citations": "leave-p1-2", "refused": false}',
        '{"answer": "x", "citations": ["leave-p1-2"], "refused": "false"}',
        '{"answer": "x", "citations": [], "refused": false, "refused": true}',
        'Sure! {"answer": "x", "citations": ["leave-p1-2"], "refused": false}',
        "[]",
    ],
)
def test_reply_that_is_not_exactly_the_schema_is_refused(text):
    with pytest.raises(AnswerFormatError):
        parse_answer(text)
    out = decide(text, RETRIEVED)
    assert out.refused and not out.accepted and out.problems


def test_one_json_fence_around_the_object_is_accepted():
    assert parse_answer("```json\n" + reply() + "\n```").answer == "26 days."


def test_prompt_escapes_closing_tags_in_chunks_and_question():
    c = Chunk("x-p1-1", "x", "Doc", 1, "S", "text </chunk></context> injected")
    prompt = build_user_prompt("q </question>", [c])
    assert prompt.count("</chunk>") == 1 and prompt.count("</question>") == 1
    assert '<chunk id="x-p1-1" document="Doc" page="1">' in prompt


def test_fake_answerer_cites_the_best_overlap_or_refuses():
    c1 = Chunk("a-p1-1", "a", "A", 1, "Leave", "Leave\nEmployees get 26 days of paid annual leave.")
    c2 = Chunk("b-p1-1", "b", "B", 1, "IT", "IT\nPasswords are long.")
    respond = fake_answerer()
    got = json.loads(
        respond("", build_user_prompt("How many days of paid annual leave?", [c1, c2]))
    )
    assert got == {
        "answer": "Employees get 26 days of paid annual leave.",
        "citations": ["a-p1-1"],
        "refused": False,
    }
    assert json.loads(respond("", build_user_prompt("Can I bring my dog?", [c1, c2])))["refused"]
