"""Tests for the Task B KG perturbation experiment."""

from __future__ import annotations

import pytest

from checker.engine import SpellChecker
from evaluation.run_perturbation_eval import (
    _load_data,
    default_cases,
    drop_edge,
    drop_entity,
    run_case,
)


def test_drop_entity__removes_node_and_its_edges():
    data = _load_data()
    out = drop_entity(data, "asthma")
    assert all(e["id"] != "asthma" for e in out["entities"])
    assert all(
        r["source"] != "asthma" and r["target"] != "asthma" for r in out["relationships"]
    )
    assert len(out["entities"]) == len(data["entities"]) - 1


def test_drop_entity__keeps_unrelated_entities():
    out = drop_entity(_load_data(), "asthma")
    ids = {e["id"] for e in out["entities"]}
    assert "paracetamol" in ids
    assert "fever" in ids


def test_drop_edge__removes_only_that_relationship():
    data = _load_data()
    out = drop_edge(data, "paracetamol", "fever", "treats")
    assert not any(
        r["source"] == "paracetamol" and r["target"] == "fever" and r["type"] == "treats"
        for r in out["relationships"]
    )
    # Entities are untouched and paracetamol's other edge survives.
    assert len(out["entities"]) == len(data["entities"])
    assert any(
        r["source"] == "paracetamol" and r["target"] == "analgesic" for r in out["relationships"]
    )


@pytest.fixture(scope="module")
def engine() -> SpellChecker:
    return SpellChecker(enable_kg=True)


def test_run_case__entity_removal_drops_score_and_changes_pick(engine: SpellChecker):
    case = next(c for c in default_cases() if c.target == "asthma")
    out = run_case(engine, _load_data(), case)
    assert out["full_score"] == 0.5
    assert out["pert_score"] == 0.0
    assert out["full_text"] != out["pert_text"]


def test_run_case__edge_removal_lowers_score_without_changing_pick(engine: SpellChecker):
    case = next(c for c in default_cases() if "edge removed" in c.label)
    out = run_case(engine, _load_data(), case)
    assert out["full_score"] == 1.0
    assert out["pert_score"] == 0.5
    assert out["full_text"] == out["pert_text"]
