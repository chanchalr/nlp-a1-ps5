"""Evaluation metrics with explicit definitions (the assignment requires each to
be defined). These are pure functions over already-counted tallies, so they are
easy to unit-test and reuse for both Task A and Task B.

Detection -- was a token correctly flagged as an error?
    precision = TP / (TP + FP)
    recall    = TP / (TP + FN)
    f1        = 2PR / (P + R)
    f0.5      = 1.25PR / (0.25P + R)
  where
    TP = a real error that was flagged,
    FP = a correct word that was flagged,
    FN = a real error that was missed.
  F0.5 weights precision twice as heavily as recall (beta = 0.5): for a spell
  checker a false correction is more damaging than a missed error, so it is the
  conventional GEC-style score alongside F1.

Correction
    correction_accuracy   = (# errors corrected to the expected word) / (# real errors)
    false_correction_rate = (# originally-correct words that were changed) / (# correct words)

Task B additionally
    named_entity_preservation_rate = (# named entities left unchanged) / (# named entities)

Every function guards against division by zero by returning 0.0 for an empty
denominator, which is the conventional choice when a category has no instances.
"""

from __future__ import annotations

from dataclasses import dataclass


def _safe_div(numer: float, denom: float) -> float:
    return numer / denom if denom else 0.0


def precision(tp: int, fp: int) -> float:
    return _safe_div(tp, tp + fp)


def recall(tp: int, fn: int) -> float:
    return _safe_div(tp, tp + fn)


def f1_score(tp: int, fp: int, fn: int) -> float:
    p, r = precision(tp, fp), recall(tp, fn)
    return _safe_div(2 * p * r, p + r)


def f05_score(tp: int, fp: int, fn: int) -> float:
    """F0.5 (beta = 0.5): weights precision twice as heavily as recall.

    This is the precision-favouring score GEC systems report, because wrongly
    changing a correct word costs more than leaving an error uncorrected.
    """
    p, r = precision(tp, fp), recall(tp, fn)
    beta_sq = 0.25
    return _safe_div((1 + beta_sq) * p * r, beta_sq * p + r)


def detection_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Detection precision, recall, F1 and F0.5 as a dict."""
    return {
        "precision": precision(tp, fp),
        "recall": recall(tp, fn),
        "f1": f1_score(tp, fp, fn),
        "f05": f05_score(tp, fp, fn),
    }


def correction_accuracy(corrected: int, total_errors: int) -> float:
    """Fraction of real errors that were corrected to the expected word."""
    return _safe_div(corrected, total_errors)


def false_correction_rate(wrongly_changed: int, total_correct: int) -> float:
    """Fraction of originally-correct words that were (wrongly) changed."""
    return _safe_div(wrongly_changed, total_correct)


def named_entity_preservation_rate(preserved: int, total_entities: int) -> float:
    """Fraction of named entities that were left unchanged."""
    return _safe_div(preserved, total_entities)


@dataclass
class DetectionCounts:
    """Running tallies for a detection evaluation; `add` keeps a loop readable."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    def add(self, *, is_real_error: bool, was_flagged: bool) -> None:
        if is_real_error and was_flagged:
            self.tp += 1
        elif is_real_error and not was_flagged:
            self.fn += 1
        elif (not is_real_error) and was_flagged:
            self.fp += 1
        # correct word, not flagged -> true negative, not counted in P/R/F1.

    def prf(self) -> dict[str, float]:
        return detection_prf(self.tp, self.fp, self.fn)
