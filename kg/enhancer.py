"""Knowledge-graph-assisted ranking boost (Task B, Strategy 2).

Given the candidates the base engine already scored, raise a candidate's kg_score
when the KG backs it up:
  - the candidate matches an entity alias (incl. multilingual aliases),
  - a KG neighbour of the candidate also appears in the sentence (relationship
    evidence -- e.g. a drug near a disease it "treats").

This is the component the assignment insists must *influence* the decision, not
just query the graph. It also powers the perturbation experiment: drop an
edge/alias and the kg_score (and sometimes the final pick) changes.

kg_score is in [0, 1] so it combines with the already-0..1 lexical and context
scores in ranking.score_candidates:
  - 0.0  candidate is not a domain entity
  - KG_ALIAS_SCORE        candidate is a domain entity, no related entity nearby
  - KG_ALIAS_SCORE + KG_RELATION_SCORE (== 1.0)  a KG neighbour also appears in
    the sentence (relationship evidence)
"""

from __future__ import annotations

import string

from checker.types import Candidate
from kg.graph import HealthcareKG

# A candidate that is a known domain term gets a base boost; a candidate whose KG
# neighbour also appears in the sentence gets the full score. The two sum to 1.0.
KG_ALIAS_SCORE = 0.5
KG_RELATION_SCORE = 0.5

# Stripped from token edges so "fever," and "paracetamol." still resolve. We split
# on whitespace rather than a \w regex because Malayalam vowel signs are combining
# marks that \w drops, which would truncate words like "പനി".
_EDGE_PUNCT = string.punctuation


class KGEnhancer:
    def __init__(self, kg: HealthcareKG) -> None:
        self.kg = kg

    def _sentence_entities(self, sentence: str) -> set[str]:
        """Entity ids whose alias appears verbatim in the sentence."""
        found: set[str] = set()
        for raw in sentence.split():
            word = raw.strip(_EDGE_PUNCT)
            if not word:
                continue
            entity_id = self.kg.resolve(word)
            if entity_id is not None:
                found.add(entity_id)
        return found

    def enhance(self, sentence: str, candidates: list[Candidate]) -> list[Candidate]:
        """Set kg_score on each candidate using alias + relationship evidence."""
        sentence_entities = self._sentence_entities(sentence)

        for candidate in candidates:
            entity_id = self.kg.resolve(candidate.text)
            if entity_id is None:
                candidate.kg_score = 0.0
                continue

            score = KG_ALIAS_SCORE
            candidate.sources.append("kg_alias")

            # Relationship evidence: a neighbour of this entity (other than the
            # candidate's own entity) is mentioned elsewhere in the sentence.
            neighbour_ids = {nid for nid, _ in self.kg.neighbors(entity_id)}
            if neighbour_ids & (sentence_entities - {entity_id}):
                score += KG_RELATION_SCORE
                candidate.sources.append("kg_relation")

            candidate.kg_score = score

        return candidates
