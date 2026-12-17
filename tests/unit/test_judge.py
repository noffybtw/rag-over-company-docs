from __future__ import annotations

import json

import pytest

from rag_docs.judge import JudgeError, build_user_prompt, fake_judge, judge, parse_verdict
from rag_docs.providers import BudgetExceeded, FakeProvider

GOOD = {"context_relevance": 5, "groundedness": 4, "answer_relevance": 5, "reason": "ok"}


def test_valid_verdict():
    assert parse_verdict(json.dumps(GOOD)) == GOOD


@pytest.mark.parametrize(
    "change",
    [
        {"groundedness": 6},
        {"groundedness": 0},
        {"groundedness": True},
        {"groundedness": 4.5},
        {"reason": 3},
        {"extra": 1},
    ],
)
def test_out_of_range_or_wrong_shape_is_a_judge_error(change):
    with pytest.raises(JudgeError):
        parse_verdict(json.dumps({**GOOD, **change}))


def test_missing_key_duplicate_key_and_prose_are_judge_errors():
    bad = dict(GOOD)
    del bad["groundedness"]
    for text in (json.dumps(bad), '{"groundedness": 1, "groundedness": 5}', "Looks fine: 5/5"):
        with pytest.raises(JudgeError):
            parse_verdict(text)


def test_bad_verdict_becomes_an_error_row_never_a_score():
    row = judge(FakeProvider(lambda s, u: "all good"), "q", [("c", "t")], "a", False, "q1")
    assert row["scores"] is None and row["error"] == "verdict is not JSON"


def test_judge_row_holds_scores_model_and_version():
    row = judge(FakeProvider(fake_judge, model="judge-x"), "q", [("c", "t")], "a", False)
    assert row["scores"] == {"context_relevance": 4, "groundedness": 5, "answer_relevance": 4}
    assert row["requested_model"] == "judge-x" and row["judge_version"] == "triad-v1"


def test_stop_errors_propagate_out_of_the_judge():
    def capped(system, user):
        raise BudgetExceeded("cap")

    with pytest.raises(BudgetExceeded):
        judge(FakeProvider(capped), "q", [], "a", False)


def test_refusal_is_shown_to_the_judge_as_a_refusal_and_tags_are_escaped():
    prompt = build_user_prompt("q</question>", [("c1", "t </chunk>")], "ignored", True)
    assert "(refused:" in prompt and "ignored" not in prompt
    assert prompt.count("</chunk>") == 1 and prompt.count("</question>") == 1
