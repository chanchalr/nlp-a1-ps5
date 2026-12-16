"""Task A4: compare the proposed engine against a dictionary/edit-distance
baseline over evaluation/datasets/task_a_dataset.csv, print the metric table, and
list failure cases.

Baseline: pyspellchecker only (pure edit distance + frequency, no context, no
entity protection) -- it corrects any unknown token, proper nouns included.
Proposed: checker.engine.SpellChecker (candidates + context + protection + retain).

Both systems are treated as a function sentence -> corrected sentence. Ground
truth is read word-for-word from each row's (sentence, expected) pair, which are
aligned by position because every correction in the dataset is a single-word
substitution.

Definitions used here (see evaluation/metrics.py for the formulas):
  - a word is a *real error* when its original token differs from the expected token;
  - a system *flags* a word when it changes it (output token != original token);
  - detection TP/FP/FN follow from those two booleans;
  - correction is counted right when the system's output token equals the expected one;
  - a false correction is a change to a word that was already correct.
"""

from __future__ import annotations

import csv
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field

from spellchecker import SpellChecker as _PySpell

from checker.engine import SpellChecker
from evaluation.metrics import (
    DetectionCounts,
    correction_accuracy,
    false_correction_rate,
)

_WORD_RE = re.compile(r"[A-Za-z']+")
_DATASET = os.path.join(os.path.dirname(__file__), "datasets", "task_a_dataset.csv")

System = Callable[[str], str]


@dataclass
class Failure:
    sentence: str
    word: str
    expected: str
    got: str
    kind: str          # "missed" | "wrong_fix" | "false_correction"
    category: str


@dataclass
class Report:
    detection: DetectionCounts = field(default_factory=DetectionCounts)
    corrected: int = 0
    total_errors: int = 0
    wrongly_changed: int = 0
    total_correct: int = 0
    failures: list[Failure] = field(default_factory=list)

    def summary(self) -> dict[str, float]:
        d = self.detection.prf()
        return {
            "detection_precision": d["precision"],
            "detection_recall": d["recall"],
            "detection_f1": d["f1"],
            "detection_f05": d["f05"],
            "correction_accuracy": correction_accuracy(self.corrected, self.total_errors),
            "false_correction_rate": false_correction_rate(self.wrongly_changed, self.total_correct),
        }


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text)


def load_dataset(path: str = _DATASET) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def evaluate(rows: list[dict[str, str]], system: System) -> Report:
    report = Report()
    for row in rows:
        original, expected = row["sentence"], row["expected"]
        ow, ew = _words(original), _words(expected)
        sw = _words(system(original))
        if not (len(ow) == len(ew) == len(sw)):
            # Length changed (e.g. a split correction); skip for position alignment.
            continue
        for o, e, s in zip(ow, ew, sw):
            is_error = o.lower() != e.lower()
            flagged = s.lower() != o.lower()
            report.detection.add(is_real_error=is_error, was_flagged=flagged)
            if is_error:
                report.total_errors += 1
                if s.lower() == e.lower():
                    report.corrected += 1
                else:
                    kind = "missed" if not flagged else "wrong_fix"
                    report.failures.append(
                        Failure(original, o, e, s, kind, row["error_category"])
                    )
            else:
                report.total_correct += 1
                if flagged:
                    report.wrongly_changed += 1
                    report.failures.append(
                        Failure(original, o, o, s, "false_correction", row["error_category"])
                    )
    return report


def make_baseline() -> System:
    base = _PySpell(distance=2)

    def correct_word(word: str) -> str:
        if word.lower() in base:
            return word
        fixed = base.correction(word.lower())
        return fixed if fixed else word

    def system(sentence: str) -> str:
        return _WORD_RE.sub(lambda m: correct_word(m.group(0)), sentence)

    return system


def make_proposed() -> System:
    engine = SpellChecker(enable_kg=False)
    return lambda sentence: engine.check(sentence).corrected_text


def _print_table(baseline: dict[str, float], proposed: dict[str, float]) -> None:
    metrics = [
        ("Detection precision", "detection_precision"),
        ("Detection recall", "detection_recall"),
        ("Detection F1", "detection_f1"),
        ("Detection F0.5", "detection_f05"),
        ("Correction accuracy", "correction_accuracy"),
        ("False correction rate", "false_correction_rate"),
    ]
    print(f"{'Metric':<24}{'Baseline':>12}{'Proposed':>12}")
    print("-" * 48)
    for label, key in metrics:
        print(f"{label:<24}{baseline[key]:>12.3f}{proposed[key]:>12.3f}")


def _print_failures(report: Report, limit: int = 5) -> None:
    print(f"\nProposed-system failure cases ({len(report.failures)} total, showing {limit}):")
    for fail in report.failures[:limit]:
        print(f"  [{fail.kind} / {fail.category}] \"{fail.word}\" -> got \"{fail.got}\", "
              f"expected \"{fail.expected}\"")
        print(f"      in: {fail.sentence}")


def main() -> None:
    rows = load_dataset()
    baseline = evaluate(rows, make_baseline())
    proposed = evaluate(rows, make_proposed())

    print(f"Evaluated {len(rows)} sentences.\n")
    _print_table(baseline.summary(), proposed.summary())
    _print_failures(proposed)


if __name__ == "__main__":
    main()
