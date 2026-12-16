"""Unit tests for the evaluation metrics."""

from __future__ import annotations

import pytest

from evaluation.metrics import (
    DetectionCounts,
    correction_accuracy,
    detection_prf,
    f05_score,
    false_correction_rate,
    named_entity_preservation_rate,
    precision,
    recall,
    f1_score,
)


def test_precision_recall_f1__basic_values():
    # tp=8, fp=2, fn=4
    assert precision(8, 2) == pytest.approx(0.8)
    assert recall(8, 4) == pytest.approx(8 / 12)
    assert f1_score(8, 2, 4) == pytest.approx(2 * 0.8 * (8 / 12) / (0.8 + 8 / 12))


def test_f05_score__weights_precision_above_recall():
    # tp=8, fp=2, fn=4 -> precision 0.8 > recall 0.667, so F0.5 > F1.
    expected = 1.25 * 0.8 * (8 / 12) / (0.25 * 0.8 + 8 / 12)
    assert f05_score(8, 2, 4) == pytest.approx(expected)
    assert f05_score(8, 2, 4) > f1_score(8, 2, 4)


def test_f05_score__equals_precision_recall_when_balanced():
    # When precision == recall, every F-beta collapses to that shared value.
    assert f05_score(5, 5, 5) == pytest.approx(0.5)
    assert f05_score(5, 5, 5) == pytest.approx(f1_score(5, 5, 5))


def test_detection_prf__perfect_detection():
    prf = detection_prf(tp=10, fp=0, fn=0)
    assert prf == {"precision": 1.0, "recall": 1.0, "f1": 1.0, "f05": 1.0}


def test_metrics__empty_denominator_returns_zero():
    assert precision(0, 0) == 0.0
    assert recall(0, 0) == 0.0
    assert f1_score(0, 0, 0) == 0.0
    assert f05_score(0, 0, 0) == 0.0
    assert correction_accuracy(0, 0) == 0.0
    assert false_correction_rate(0, 0) == 0.0
    assert named_entity_preservation_rate(0, 0) == 0.0


def test_correction_accuracy_and_false_correction_rate():
    assert correction_accuracy(corrected=15, total_errors=20) == pytest.approx(0.75)
    assert false_correction_rate(wrongly_changed=3, total_correct=30) == pytest.approx(0.1)


def test_named_entity_preservation_rate():
    assert named_entity_preservation_rate(preserved=9, total_entities=10) == pytest.approx(0.9)


def test_detection_counts__tallies_each_case():
    c = DetectionCounts()
    c.add(is_real_error=True, was_flagged=True)    # TP
    c.add(is_real_error=True, was_flagged=False)   # FN
    c.add(is_real_error=False, was_flagged=True)   # FP
    c.add(is_real_error=False, was_flagged=False)  # TN (ignored)
    assert (c.tp, c.fp, c.fn) == (1, 1, 1)
    assert c.prf() == detection_prf(1, 1, 1)
