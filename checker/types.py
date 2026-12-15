"""Shared data structures for the spell-checking engine.

Keeping these in one place means the engine, the Flask API, the KG enhancer and
the evaluation scripts all agree on the same shapes.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Candidate:
    """A single correction candidate for a token."""

    text: str
    lexical_score: float = 0.0       # similarity to the original word (edit/phonetic)
    context_score: float = 0.0       # how well it fits the sentence (masked-LM)
    kg_score: float = 0.0            # Task B: boost from knowledge-graph evidence
    final_score: float = 0.0         # combined ranking score used to pick the best

    # Where the candidate came from, for the write-up / debugging.
    sources: list[str] = field(default_factory=list)   # e.g. ["edit_distance", "phonetic"]


@dataclass
class TokenResult:
    """Result for one input token."""

    original: str
    start: int                       # char offset in the input text
    end: int
    is_error: bool = False
    error_type: str | None = None    # "non_word" | "real_word" | None
    protected: bool = False          # proper noun / abbreviation / domain term -> left alone
    candidates: list[Candidate] = field(default_factory=list)
    suggestion: str | None = None    # top-ranked candidate, or original if retained


@dataclass
class CheckResult:
    """Result for a full piece of input text."""

    original_text: str
    corrected_text: str
    tokens: list[TokenResult] = field(default_factory=list)
