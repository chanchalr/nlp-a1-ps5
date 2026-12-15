"""Tests for the Task A4 evaluation runner's aggregation logic.

These use a dummy system function (no engine), so they are fast and deterministic
and check the metric bookkeeping rather than the checker's quality.
"""

from __future__ import annotations

from evaluation.run_task_a_eval import Report, evaluate, load_dataset


def _rows():
    return [
        # one non-word error, rest correct
        {"sentence": "the docter is here", "expected": "the doctor is here", "error_category": "non_word"},
        # a correct sentence
        {"sentence": "all words are fine", "expected": "all words are fine", "error_category": "correct"},
    ]


def test_evaluate__perfect_system_scores_one():
    # A system that always returns the expected sentence.
    expected_by_sentence = {r["sentence"]: r["expected"] for r in _rows()}
    report = evaluate(_rows(), lambda s: expected_by_sentence[s])
    summary = report.summary()
    assert summary["detection_precision"] == 1.0
    assert summary["detection_recall"] == 1.0
    assert summary["correction_accuracy"] == 1.0
    assert summary["false_correction_rate"] == 0.0
    assert report.failures == []


def test_evaluate__do_nothing_system_misses_errors():
    # A system that returns the input unchanged misses the one real error.
    report = evaluate(_rows(), lambda s: s)
    summary = report.summary()
    assert summary["detection_recall"] == 0.0        # missed the error
    assert summary["correction_accuracy"] == 0.0
    assert summary["false_correction_rate"] == 0.0   # but changed nothing wrongly
    assert any(f.kind == "missed" for f in report.failures)


def test_evaluate__over_correcting_system_has_false_corrections():
    # A system that mangles a correct word.
    def system(s: str) -> str:
        return s.replace("fine", "fin")
    report = evaluate(_rows(), system)
    assert report.summary()["false_correction_rate"] > 0.0
    assert any(f.kind == "false_correction" for f in report.failures)


def test_load_dataset__has_thirty_rows():
    rows = load_dataset()
    assert len(rows) == 30
    assert {"sentence", "expected", "error_category"} <= set(rows[0])


def test_report_constructs_real_instance():
    r = Report()
    assert r.total_errors == 0
    assert r.summary()["detection_f1"] == 0.0
