"""Domain knowledge graph (Task B).

Loads the healthcare KG from kg/data/healthcare_kg.json into a NetworkX graph and
offers the lookups the enhancer needs: alias -> entity, entity neighbours, and
fuzzy alias matching against a (possibly misspelled) token.

Node shape in the JSON:
    {"id": "paracetamol", "type": "Drug",
     "aliases": {"en": ["acetaminophen"], "ml": ["..."], "hi": ["..."]}}
Edge shape:
    {"source": "...", "target": "...", "type": "treats" | "is_a" | "interacts_with"}

Aliases are keyed by language code, so a new language is just more alias entries.
The alias index maps every surface form (entity id, canonical name and all
aliases in all languages, lowercased) back to the entity id.
"""

from __future__ import annotations

import json

import networkx as nx

from checker.candidates import damerau_levenshtein


def _surface_forms(entity_id: str, aliases: dict[str, list[str]]) -> set[str]:
    """Every lowercased string that should resolve to this entity."""
    forms = {entity_id.lower()}
    for alias_list in aliases.values():
        for alias in alias_list:
            forms.add(alias.lower())
    return forms


class HealthcareKG:
    def __init__(self, graph: nx.MultiDiGraph, alias_index: dict[str, str]) -> None:
        self.graph = graph
        self._alias_index = alias_index

    @classmethod
    def load(cls, path: str) -> "HealthcareKG":
        with open(path, encoding="utf-8") as fh:
            return cls.from_data(json.load(fh))

    @classmethod
    def from_data(cls, data: dict) -> "HealthcareKG":
        """Build a KG from an already-parsed JSON dict.

        Kept separate from load so the perturbation experiment can drop a node or
        edge from the dict and rebuild without touching the data file on disk.
        """
        graph: nx.MultiDiGraph = nx.MultiDiGraph()
        alias_index: dict[str, str] = {}

        for entity in data["entities"]:
            entity_id = entity["id"]
            aliases = entity.get("aliases", {})
            graph.add_node(entity_id, type=entity.get("type"), aliases=aliases)
            for form in _surface_forms(entity_id=entity_id, aliases=aliases):
                alias_index[form] = entity_id

        for rel in data["relationships"]:
            graph.add_edge(rel["source"], rel["target"], type=rel["type"])

        return cls(graph=graph, alias_index=alias_index)

    def entity_ids(self) -> list[str]:
        return list(self.graph.nodes)

    def resolve(self, token: str) -> str | None:
        """Entity id for an exact (case-insensitive) alias match, else None."""
        return self._alias_index.get(token.lower())

    def match_aliases(self, token: str, max_edit_distance: int = 2) -> list[str]:
        """Entity ids whose alias (any language) is within edit distance of the token.

        An exact match wins outright; otherwise every alias within the distance is
        returned, nearest first. Edit distance is only meaningful within one script,
        so a Latin token naturally matches Latin aliases and a Malayalam token
        matches Malayalam aliases.
        """
        exact = self.resolve(token)
        if exact is not None:
            return [exact]

        token_lower = token.lower()
        scored: list[tuple[int, str]] = []
        seen: set[str] = set()
        for form, entity_id in self._alias_index.items():
            distance = damerau_levenshtein(token_lower, form)
            if distance <= max_edit_distance and entity_id not in seen:
                scored.append((distance, entity_id))
                seen.add(entity_id)
        scored.sort(key=lambda pair: pair[0])
        return [entity_id for _, entity_id in scored]

    def neighbors(self, entity_id: str) -> list[tuple[str, str]]:
        """(neighbour_id, relationship_type) pairs for context evidence.

        Relationships are directional in the graph but evidence is symmetric for
        spell correction (a drug near the disease it treats, or vice versa), so
        both outgoing and incoming edges are returned.
        """
        if entity_id not in self.graph:
            return []
        pairs: list[tuple[str, str]] = []
        for _, target, data in self.graph.out_edges(entity_id, data=True):
            pairs.append((target, data["type"]))
        for source, _, data in self.graph.in_edges(entity_id, data=True):
            pairs.append((source, data["type"]))
        return pairs
