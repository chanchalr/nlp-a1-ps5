"""Spell-checking orchestrator.

This is the single entry point the Flask API and the evaluation scripts call.
It wires together the stages:

    tokenize -> protect (NER/vocab) -> detect error -> generate candidates
    -> score (lexical + context [+ kg]) -> rank -> decide (correct or retain)

Everything below is a stub; the real logic lands in the per-stage modules.
"""

from __future__ import annotations

from spellchecker.types import CheckResult


class SpellChecker:
    def __init__(self, enable_kg: bool = False) -> None:
        # enable_kg toggles the Task B knowledge-graph enhancer on top of the
        # same engine, so Strategy 1 vs Strategy 2 is one flag, not two code paths.
        self.enable_kg = enable_kg
        # TODO: load lexicon, context model, NER, protected vocab, (optional) KG.

    def check(self, text: str) -> CheckResult:
        """Check a multi-sentence string and return structured results."""
        # TODO: implement the pipeline.
        raise NotImplementedError
