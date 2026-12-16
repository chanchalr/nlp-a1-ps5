"""Task B1: compare Strategy 1 (no knowledge graph) against Strategy 2 (KG-assisted)
over evaluation/datasets/task_b_dataset.csv, print the metric table, list the cases
where the KG changed the correction, and show remaining failures.

Strategy 1: checker.engine.SpellChecker(enable_kg=False) -- lexical + context only.
Strategy 2: checker.engine.SpellChecker(enable_kg=True)  -- the same engine with the
            KG enhancer adding alias + relationship evidence to ranking.

The only difference between the two systems is the enable_kg flag, so any metric
gap is attributable to the knowledge graph. Scoring reuses the Task A machinery
(same sentence -> corrected-sentence contract, same position-aligned metrics);
Malayalam tokens are non-ASCII and are ignored by the word aligner, so code-mixed
rows are scored on their English words while the Malayalam is left in place.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable

from checker.engine import SpellChecker
from evaluation.metrics import named_entity_preservation_rate
from evaluation.run_task_a_eval import Report, _print_failures, evaluate, load_dataset

_DATASET = os.path.join(os.path.dirname(__file__), "datasets", "task_b_dataset.csv")
_WORD_RE = re.compile(r"[A-Za-z']+")

System = Callable[[str], str]


def make_strategy1() -> System:
    engine = SpellChecker(enable_kg=False)
    return lambda sentence: engine.check(sentence).corrected_text


def make_strategy2() -> System:
    engine = SpellChecker(enable_kg=True)
    return lambda sentence: engine.check(sentence).corrected_text


def _named_entities(sentence: str) -> list[str]:
    """Capitalised tokens other than the sentence-initial one.

    Sentence-initial capitalisation is grammatical, not a name, so it is excluded;
    the remaining capitalised tokens (Nair, Kochi, ...) are the named entities a
    good spell checker must leave untouched.
    """
    tokens = _WORD_RE.findall(sentence)
    return [t for t in tokens[1:] if t[0].isupper()]


def ne_preservation(rows: list[dict[str, str]], system: System) -> float:
    preserved = 0
    total = 0
    for row in rows:
        entities = _named_entities(row["sentence"])
        if not entities:
            continue
        output_tokens = set(_WORD_RE.findall(system(row["sentence"])))
        for entity in entities:
            total += 1
            if entity in output_tokens:
                preserved += 1
    return named_entity_preservation_rate(preserved, total)


def kg_decisive_cases(
    rows: list[dict[str, str]], strategy1: System, strategy2: System
) -> list[tuple[str, str, str]]:
    """(sentence, strategy-1 output, strategy-2 output) for rows where they differ."""
    cases: list[tuple[str, str, str]] = []
    for row in rows:
        out1 = strategy1(row["sentence"])
        out2 = strategy2(row["sentence"])
        if out1 != out2:
            cases.append((row["sentence"], out1, out2))
    return cases


def _print_table(strategy1: dict[str, float], strategy2: dict[str, float]) -> None:
    metrics = [
        ("Detection precision", "detection_precision"),
        ("Detection recall", "detection_recall"),
        ("Detection F1", "detection_f1"),
        ("Detection F0.5", "detection_f05"),
        ("Correction accuracy", "correction_accuracy"),
        ("False correction rate", "false_correction_rate"),
        ("Named-entity preservation", "ne_preservation"),
    ]
    print(f"{'Metric':<28}{'Strategy 1':>12}{'Strategy 2':>12}")
    print(f"{'':<28}{'(no KG)':>12}{'(+KG)':>12}")
    print("-" * 52)
    for label, key in metrics:
        print(f"{label:<28}{strategy1[key]:>12.3f}{strategy2[key]:>12.3f}")


def _print_kg_cases(cases: list[tuple[str, str, str]]) -> None:
    print(f"\nCases where the KG changed the correction ({len(cases)}):")
    if not cases:
        print("  (none)")
    for sentence, out1, out2 in cases:
        print(f"  in: {sentence}")
        print(f"    Strategy 1: {out1}")
        print(f"    Strategy 2: {out2}")


def main() -> None:
    rows = load_dataset(_DATASET)
    strategy1 = make_strategy1()
    strategy2 = make_strategy2()

    report1: Report = evaluate(rows, strategy1)
    report2: Report = evaluate(rows, strategy2)
    summary1 = report1.summary()
    summary2 = report2.summary()
    summary1["ne_preservation"] = ne_preservation(rows, strategy1)
    summary2["ne_preservation"] = ne_preservation(rows, strategy2)

    print(f"Evaluated {len(rows)} sentences (Malayalam + healthcare).\n")
    _print_table(summary1, summary2)
    _print_kg_cases(kg_decisive_cases(rows, strategy1, strategy2))
    _print_failures(report2)


if __name__ == "__main__":
    main()
