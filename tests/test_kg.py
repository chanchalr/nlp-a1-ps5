"""Unit tests for the healthcare knowledge graph loader (Task B)."""

from __future__ import annotations

import json

import pytest

import config
from kg.graph import HealthcareKG, _surface_forms


@pytest.fixture(scope="module")
def kg() -> HealthcareKG:
    return HealthcareKG.load(config.KG_PATH)


def test_load__meets_assignment_minimums(kg: HealthcareKG):
    # Task B requires >=20 entities and >=3 relationship types.
    assert len(kg.entity_ids()) >= 20
    rel_types = {data["type"] for _, _, data in kg.graph.edges(data=True)}
    assert {"treats", "is_a", "interacts_with"} <= rel_types


def test_load__has_multilingual_aliases_on_several_entities():
    # Task B requires multilingual aliases on >=5 entities.
    kg = HealthcareKG.load(config.KG_PATH)
    with_ml = [
        node
        for node, data in kg.graph.nodes(data=True)
        if data.get("aliases", {}).get("ml")
    ]
    assert len(with_ml) >= 5


def test_from_data__builds_same_entities_as_load(kg: HealthcareKG):
    with open(config.KG_PATH, encoding="utf-8") as fh:
        rebuilt = HealthcareKG.from_data(json.load(fh))
    assert set(rebuilt.entity_ids()) == set(kg.entity_ids())


def test_resolve__english_alias_maps_to_canonical(kg: HealthcareKG):
    assert kg.resolve("acetaminophen") == "paracetamol"


def test_resolve__is_case_insensitive(kg: HealthcareKG):
    assert kg.resolve("Paracetamol") == "paracetamol"


def test_resolve__malayalam_alias_maps_to_canonical(kg: HealthcareKG):
    assert kg.resolve("പനി") == "fever"


def test_resolve__unknown_token_is_none(kg: HealthcareKG):
    assert kg.resolve("stethoscope") is None


def test_match_aliases__exact_match_wins_outright(kg: HealthcareKG):
    assert kg.match_aliases("paracetamol") == ["paracetamol"]


def test_match_aliases__misspelling_within_distance(kg: HealthcareKG):
    # "paracetmol" (dropped an 'a') is one edit from the canonical form.
    assert "paracetamol" in kg.match_aliases("paracetmol", max_edit_distance=2)


def test_match_aliases__no_near_entity_returns_empty(kg: HealthcareKG):
    assert kg.match_aliases("helicopter", max_edit_distance=2) == []


def test_neighbors__returns_outgoing_relationships(kg: HealthcareKG):
    pairs = kg.neighbors("paracetamol")
    assert ("fever", "treats") in pairs
    assert ("analgesic", "is_a") in pairs


def test_neighbors__is_symmetric_for_incoming_edges(kg: HealthcareKG):
    # fever has no outgoing edges, but paracetamol treats it, so the incoming
    # edge must still surface as evidence.
    pairs = kg.neighbors("fever")
    assert ("paracetamol", "treats") in pairs


def test_neighbors__unknown_entity_returns_empty(kg: HealthcareKG):
    assert kg.neighbors("not_an_entity") == []


def test__surface_forms__includes_id_and_all_language_aliases():
    forms = _surface_forms(
        entity_id="Fever",
        aliases={"en": ["Pyrexia"], "ml": ["പനി"], "hi": []},
    )
    assert forms == {"fever", "pyrexia", "പനി"}
