"""Knowledge-graph-assisted ranking boost (Task B, Strategy 2).

Given the candidates the base engine already scored, raise a candidate's kg_score
when the KG backs it up:
  - the candidate matches an entity alias (incl. multilingual aliases),
  - a KG neighbour of the candidate also appears in the sentence (relationship
    evidence -- e.g. a drug near a disease it "treats").

This is the component the assignment insists must *influence* the decision, not
just query the graph. It also powers the perturbation experiment: drop an
edge/alias and the kg_score (and sometimes the final pick) changes.
"""

from __future__ import annotations

from kg.graph import HealthcareKG
from spellchecker.types import Candidate


class KGEnhancer:
    def __init__(self, kg: HealthcareKG) -> None:
        self.kg = kg

    def enhance(self, sentence: str, candidates: list[Candidate]) -> list[Candidate]:
        """Set kg_score on each candidate using alias + relationship evidence."""
        raise NotImplementedError
