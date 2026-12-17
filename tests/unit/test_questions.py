from __future__ import annotations

import re

import pytest
from conftest import QUESTIONS

from rag_docs.evaluate import QuestionError, load_questions


def test_question_set_shape(questions):
    assert len(questions) == 40
    assert sum(not q.answerable for q in questions) == 6
    live = [q for q in questions if q.live]
    assert len(live) == 15 and sum(not q.answerable for q in live) == 3
    assert any("table" in q.tags for q in live)


def test_every_gold_chunk_exists_and_holds_the_evidence_quote(questions, hash_index):
    index, _ = hash_index
    for q in questions:
        for g in q.gold:
            assert g in index.by_id, (q.id, g)
        texts = [" ".join(index.by_id[g].text.split()) for g in q.gold]
        if q.answerable:
            assert any(q.evidence in t for t in texts), q.id


def test_unanswerable_questions_have_no_evidence_in_any_chunk(questions, hash_index):
    index, _ = hash_index
    corpus = " ".join(c.text.lower() for c in index.chunks)
    for word in ("pet", "pension", "bonus", "overtime", "gym"):
        assert not re.search(rf"\b{word}s?\b", corpus), word


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            "questions: [{id: a1, question: 'Question one?'}, {id: a1, question: 'Again?'}]",
            "duplicate",
        ),
        ("questions: [{id: a1, question: 'Question?', gold: [x-p1-1]}]", "evidence"),
        ("questions: [{id: A_1, question: 'Question?'}]", "question 1: id"),
        ("questions: [{id: a1, question: 'Question?', colour: red}]", "colour"),
        ("questions: {}", "'questions' list"),
        ("questions: [unclosed", "cannot read"),
    ],
)
def test_bad_question_files_are_one_line_errors(tmp_path, text, message):
    path = tmp_path / "q.yaml"
    path.write_text(text)
    with pytest.raises(QuestionError, match=message) as err:
        load_questions(path)
    assert "\n" not in str(err.value)


def test_missing_question_file(tmp_path):
    with pytest.raises(QuestionError, match="cannot read"):
        load_questions(tmp_path / "none.yaml")
    assert QUESTIONS.is_file()
