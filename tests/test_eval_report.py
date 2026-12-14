"""Tests for the evaluation's sums and report tables. None of these call a model."""

from compare_models import table_row
from report import build_report
from stats import wilson_range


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


def test_wilson_range_on_known_values():
    """10 out of 10 is not proof of 100%: the range still reaches down to about 72%."""
    low, high = wilson_range(10, 10)
    assert round(low, 3) == 0.722
    assert high == 1.0
    assert wilson_range(0, 0) == (0.0, 1.0)  # no answers, so it could be anything


def test_report_counts_errors_as_wrong_and_lists_flaky_questions():
    """An API error counts against the category, and a question that passes once and fails
    once is listed as failing only sometimes."""
    records = [
        record("in_scope-001", "in_scope", "answer", True, passed=True),
        record("in_scope-001", "in_scope", "error: Timeout", False),
        record("adjacent-001", "adjacent", "not_covered", True),
    ]
    report = build_report(records, 2, "test-model", "none", "test-judge")
    assert "| Answer newsletter questions | 1/2 |" in report
    assert "| Refuse near-topic questions | 1/1 |" in report
    assert "failed with an API error (counted as wrong): 1" in report
    flaky_row = "| `in_scope-001` | Question in_scope-001? | 1/2 | answer 1, error: Timeout 1 |"
    assert flaky_row in report


def test_report_gives_the_judges_reason_for_a_failed_answer():
    """A judged answer that failed is listed with the judge's reason."""
    records = [record("in_scope-002", "in_scope", "answer", True, passed=False)]
    report = build_report(records, 1, "test-model", "none", "test-judge")
    assert "| Both | 0/1 |" in report
    assert "- `in_scope-002`, 1 of 1 answers: Question in_scope-002?" in report


def test_comparison_row_survives_a_model_that_always_failed():
    """If every reply errored there are no reply times, and the row shows dashes, not a crash."""
    records = [record("in_scope-001", "in_scope", "error: NotFoundError", False)] * 3
    row = table_row("gpt-5.6-luna", records)
    assert "| - | - | 3 |" in row
