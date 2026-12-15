"""Decide which tokens must NOT be "corrected".

Proper nouns, abbreviations and domain-specific terminology are frequent false
positives for a plain spell checker. We shield them using:
  - spaCy NER (PERSON/ORG/GPE/etc.),
  - a protected vocabulary list (domain terms, abbreviations),
  - the active languages' alias tables (so multilingual terms survive -- Task B).

A protected token is reported but never auto-changed.
"""

from __future__ import annotations


class Protector:
    def __init__(self, protected_vocab: set[str] | None = None) -> None:
        self.protected_vocab = protected_vocab or set()
        # TODO: load spaCy pipeline for NER.

    def is_protected(self, token: str, sentence: str, index: int) -> bool:
        raise NotImplementedError
