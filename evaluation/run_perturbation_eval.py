"""Task B1 perturbation experiment: show that the knowledge graph *drives* the
correction, by removing a node or an edge and watching the KG score (and
sometimes the final pick) change.

Two kinds of perturbation:
  - drop an entity  -> its alias evidence disappears, so a lexically-competitive
    non-domain word can win again (the correction flips back to wrong);
  - drop an edge    -> the relationship evidence disappears, so the entity's KG
    score falls even when the pick stays the same.

The engine is built once with the KG on; each case swaps in a KGEnhancer built on
a perturbed copy of the graph, rebuilt in memory via HealthcareKG.from_data so the
data file on disk is never touched.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass

import config
from checker.engine import SpellChecker
from kg.enhancer import KGEnhancer
from kg.graph import HealthcareKG

Perturb = Callable[[dict], dict]


@dataclass
class Case:
    sentence: str
    target: str          # the domain word whose fate we track
    label: str           # what was removed, for the report
    perturb: Perturb


def _load_data() -> dict:
    with open(config.KG_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def drop_entity(data: dict, entity_id: str) -> dict:
    """A copy of the KG data with one entity and all its edges removed."""
    return {
        "entities": [e for e in data["entities"] if e["id"] != entity_id],
        "relationships": [
            r
            for r in data["relationships"]
            if r["source"] != entity_id and r["target"] != entity_id
        ],
    }


def drop_edge(data: dict, source: str, target: str, rel_type: str) -> dict:
    """A copy of the KG data with one relationship removed (entities kept)."""
    return {
        "entities": data["entities"],
        "relationships": [
            r
            for r in data["relationships"]
            if not (r["source"] == source and r["target"] == target and r["type"] == rel_type)
        ],
    }


def _score_for(engine: SpellChecker, sentence: str, target: str) -> tuple[str, float]:
    """(corrected sentence, kg_score of the target candidate) under the engine's
    current KG enhancer."""
    result = engine.check(sentence)
    for token in result.tokens:
        for candidate in token.candidates:
            if candidate.text.lower() == target.lower():
                return result.corrected_text, candidate.kg_score
    return result.corrected_text, 0.0


def run_case(engine: SpellChecker, full_data: dict, case: Case) -> dict[str, object]:
    engine.kg_enhancer = KGEnhancer(HealthcareKG.from_data(full_data))
    full_text, full_score = _score_for(engine, case.sentence, case.target)

    engine.kg_enhancer = KGEnhancer(HealthcareKG.from_data(case.perturb(full_data)))
    pert_text, pert_score = _score_for(engine, case.sentence, case.target)

    return {
        "label": case.label,
        "sentence": case.sentence,
        "full_text": full_text,
        "full_score": full_score,
        "pert_text": pert_text,
        "pert_score": pert_score,
    }


def default_cases() -> list[Case]:
    return [
        Case(
            sentence="the child has astma and cough",
            target="asthma",
            label="entity removed: asthma",
            perturb=lambda d: drop_entity(d, "asthma"),
        ),
        Case(
            sentence="the drug caused naseau and vomiting",
            target="nausea",
            label="entity removed: nausea",
            perturb=lambda d: drop_entity(d, "nausea"),
        ),
        Case(
            sentence="take paracetmol for your fever",
            target="paracetamol",
            label="edge removed: paracetamol -treats-> fever",
            perturb=lambda d: drop_edge(d, "paracetamol", "fever", "treats"),
        ),
    ]


def _print_case(outcome: dict[str, object]) -> None:
    changed = "  <-- pick changed" if outcome["full_text"] != outcome["pert_text"] else ""
    print(f"[{outcome['label']}]")
    print(f"  sentence : {outcome['sentence']}")
    print(f"  full KG  : {outcome['full_text']}   (kg_score {outcome['full_score']:.2f})")
    print(f"  perturbed: {outcome['pert_text']}   (kg_score {outcome['pert_score']:.2f}){changed}")
    print()


def main() -> None:
    full_data = _load_data()
    engine = SpellChecker(enable_kg=True)
    print("KG perturbation experiment -- removing evidence changes the outcome.\n")
    for case in default_cases():
        _print_case(run_case(engine, full_data, case))


if __name__ == "__main__":
    main()
