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
"""

from __future__ import annotations

import networkx as nx


class HealthcareKG:
    def __init__(self, graph: nx.MultiDiGraph) -> None:
        self.graph = graph

    @classmethod
    def load(cls, path: str) -> "HealthcareKG":
        # TODO: read JSON, build nodes/edges, index aliases across all languages.
        raise NotImplementedError

    def match_aliases(self, token: str, max_edit_distance: int = 2) -> list[str]:
        """Entity ids whose alias (any language) is close to the token."""
        raise NotImplementedError

    def neighbors(self, entity_id: str) -> list[tuple[str, str]]:
        """(neighbour_id, relationship_type) pairs for context evidence."""
        raise NotImplementedError
