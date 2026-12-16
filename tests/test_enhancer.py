"""Unit tests for the KG-assisted ranking enhancer (Task B, Strategy 2)."""

from __future__ import annotations

import pytest

import config
from checker.types import Candidate
from kg.enhancer import KG_ALIAS_SCORE, KG_RELATION_SCORE, KGEnhancer
from kg.graph import HealthcareKG


@pytest.fixture(scope="module")
def enhancer() -> KGEnhancer:
    return KGEnhancer(HealthcareKG.load(config.KG_PATH))


def test_enhance__non_domain_candidate_scores_zero(enhancer: KGEnhancer):
    cands = [Candidate(text="helicopter")]
    enhancer.enhance(sentence="the helicopter landed", candidates=cands)
    assert cands[0].kg_score == 0.0
    assert "kg_alias" not in cands[0].sources


def test_enhance__domain_entity_without_neighbour_gets_alias_score(enhancer: KGEnhancer):
    # paracetamol is a KG entity, but nothing it treats/relates-to is in the sentence.
    cands = [Candidate(text="paracetamol")]
    enhancer.enhance(sentence="i bought paracetamol today", candidates=cands)
    assert cands[0].kg_score == KG_ALIAS_SCORE
    assert "kg_alias" in cands[0].sources
    assert "kg_relation" not in cands[0].sources


def test_enhance__relationship_evidence_gives_full_score(enhancer: KGEnhancer):
    # paracetamol treats fever, and "fever" appears in the sentence.
    cands = [Candidate(text="paracetamol")]
    enhancer.enhance(sentence="i took paracetamol for my fever", candidates=cands)
    assert cands[0].kg_score == KG_ALIAS_SCORE + KG_RELATION_SCORE
    assert "kg_relation" in cands[0].sources


def test_enhance__malayalam_neighbour_counts_as_relationship_evidence(enhancer: KGEnhancer):
    # "പനി" is the Malayalam alias for fever; it should still fire the relationship
    # boost for paracetamol -- evidence is language-agnostic.
    cands = [Candidate(text="paracetamol")]
    enhancer.enhance(sentence="paracetamol പനി", candidates=cands)
    assert cands[0].kg_score == KG_ALIAS_SCORE + KG_RELATION_SCORE


def test_enhance__scores_each_candidate_independently(enhancer: KGEnhancer):
    cands = [Candidate(text="paracetamol"), Candidate(text="helicopter")]
    enhancer.enhance(sentence="paracetamol for fever", candidates=cands)
    scores = {c.text: c.kg_score for c in cands}
    assert scores["paracetamol"] == KG_ALIAS_SCORE + KG_RELATION_SCORE
    assert scores["helicopter"] == 0.0


def test_enhance__mutates_in_place_and_returns_same_list(enhancer: KGEnhancer):
    cands = [Candidate(text="aspirin")]
    returned = enhancer.enhance(sentence="aspirin for headache", candidates=cands)
    assert returned is cands


def test__sentence_entities__resolves_english_and_malayalam(enhancer: KGEnhancer):
    found = enhancer._sentence_entities("aspirin helps a headache and പനി")
    assert found == {"aspirin", "headache", "fever"}
