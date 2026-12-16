"""Tests for the Task B Strategy 1 vs 2 evaluation runner."""

from __future__ import annotations

import pytest

from evaluation.run_task_a_eval import evaluate, load_dataset
from evaluation.run_task_b_eval import (
    _DATASET,
    _named_entities,
    kg_decisive_cases,
    make_strategy1,
    make_strategy2,
    ne_preservation,
)


def test__named_entities__excludes_sentence_initial_cap():
    assert _named_entities("Rajesh visited the hospital in Kochi") == ["Kochi"]


def test__named_entities__none_when_all_lowercase():
    assert _named_entities("the nurse checked his blood pressure") == []


def test_ne_preservation__perfect_for_identity_system():
    rows = [{"sentence": "Dr. Nair prescribed paracetamol for the fever"}]
    assert ne_preservation(rows, lambda s: s) == 1.0


def test_ne_preservation__drops_when_entity_is_changed():
    rows = [{"sentence": "Dr. Nair prescribed paracetamol for the fever"}]
    # Lowercasing loses the "Nair" surface form.
    assert ne_preservation(rows, lambda s: s.lower()) == 0.0


def test_kg_decisive_cases__reports_only_differing_rows():
    rows = [{"sentence": "same"}, {"sentence": "diff"}]
    strategy1 = lambda s: s
    strategy2 = lambda s: "changed" if s == "diff" else s
    assert kg_decisive_cases(rows, strategy1, strategy2) == [("diff", "diff", "changed")]


@pytest.fixture(scope="module")
def strategies():
    # Each builds a real SpellChecker (corpus + KG), so build once for the module.
    return make_strategy1(), make_strategy2()


def test_strategy2_corrects_better_than_strategy1(strategies):
    strategy1, strategy2 = strategies
    rows = load_dataset(_DATASET)
    acc1 = evaluate(rows, strategy1).summary()["correction_accuracy"]
    acc2 = evaluate(rows, strategy2).summary()["correction_accuracy"]
    assert acc2 > acc1


def test_strategy2_introduces_no_false_corrections(strategies):
    _, strategy2 = strategies
    rows = load_dataset(_DATASET)
    assert evaluate(rows, strategy2).summary()["false_correction_rate"] == 0.0


def test_kg_changes_at_least_one_correction(strategies):
    strategy1, strategy2 = strategies
    rows = load_dataset(_DATASET)
    assert len(kg_decisive_cases(rows, strategy1, strategy2)) >= 1
