"""Tests for the evaluation's sums and report tables. None of these call a model."""

from compare_models import table_row


def record(question_id: str, category: str, kind: str, correct: bool, passed=None) -> dict:
    """One reply record, shaped like the ones run_eval.py writes."""
    verdict = None
    if passed is not None:
        verdict = {"answers_question": True, "grounded": passed, "passed": passed, "reason": "x"}
    return {
        "run": 1,
        "id": question_id,
        "category": category,
        "question": f"Question {question_id}?",
        "kind": kind,
        "correct": correct,
        "cost": 0.001,
        "seconds": None if kind.startswith("error") else 5.0,
        "answer": "An answer." if kind == "answer" else None,
        "excerpts": None,
        "verdict": verdict,
        "judge_cost": 0.0,
    }


def test_comparison_row_survives_a_model_that_always_failed():
    """If every reply errored there are no reply times, and the row shows dashes, not a crash."""
    records = [record("in_scope-001", "in_scope", "error: NotFoundError", False)] * 3
    row = table_row("gpt-5.6-luna", records)
    assert "| - | - | 3 |" in row
