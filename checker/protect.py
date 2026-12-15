"""Decide which tokens must NOT be "corrected".

Proper nouns, abbreviations and domain terminology are the main false positives
for a spell checker. We shield a token when any of these hold:
  - POS tag is a proper noun (NNP/NNPS) -- NLTK's averaged-perceptron tagger,
  - it looks like an abbreviation / acronym (all caps, or mixed-case like "mRNA"),
  - it is in the protected vocabulary (domain terms, product names),
  - it is non-ASCII script (a multilingual token -- handled further in Task B).

A protected token is reported but never auto-changed.
"""

from __future__ import annotations

import nltk

_PROPER_NOUN_TAGS = {"NNP", "NNPS"}


class Protector:
    def __init__(self, protected_vocab: set[str] | None = None) -> None:
        self.protected_vocab = {w.lower() for w in (protected_vocab or set())}

    def _looks_like_abbreviation(self, token: str) -> bool:
        letters = [c for c in token if c.isalpha()]
        if not letters:
            return False
        # ALLCAPS (USA, ECG) or internal capital after lowercase (mRNA, iOS).
        if token.isupper() and len(token) > 1:
            return True
        return any(c.isupper() for c in token[1:]) and not token.istitle()

    def protected_mask(self, tokens: list[str]) -> list[bool]:
        """Return a per-token boolean: True = leave this token alone.

        Tagging is done once over the whole token list for efficiency. The first
        token is never treated as a proper noun on capitalisation alone (sentences
        start with a capital), so only its POS tag counts.
        """
        tags = dict(nltk.pos_tag(tokens))
        mask: list[bool] = []
        for i, tok in enumerate(tokens):
            protected = (
                tok.lower() in self.protected_vocab
                or self._looks_like_abbreviation(tok)
                or any(ord(c) > 127 for c in tok)
                or tags.get(tok) in _PROPER_NOUN_TAGS
            )
            mask.append(protected)
        return mask
