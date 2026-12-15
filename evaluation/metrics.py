"""Evaluation metrics with explicit definitions (the assignment requires each to
be defined).

Detection (was a token correctly flagged as an error?):
    precision = TP / (TP + FP)
    recall    = TP / (TP + FN)
    f1        = 2PR / (P + R)
      TP: real error flagged; FP: correct word flagged; FN: real error missed.

Correction:
    correction_accuracy   = (# errors fixed to the expected word) / (# real errors)
    false_correction_rate = (# correct words changed) / (# correct words)

Task B additionally:
    named_entity_preservation_rate = (# entities left unchanged) / (# entities)
"""

from __future__ import annotations


def detection_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    raise NotImplementedError


def correction_accuracy(fixed: int, total_errors: int) -> float:
    raise NotImplementedError


def false_correction_rate(wrongly_changed: int, total_correct: int) -> float:
    raise NotImplementedError


def named_entity_preservation_rate(preserved: int, total_entities: int) -> float:
    raise NotImplementedError
