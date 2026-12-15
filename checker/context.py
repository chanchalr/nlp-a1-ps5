"""Contextual scoring via an n-gram language model (pure Python, NLTK corpus).

Two jobs:
  1. Rank candidates by how well they fit the sentence -- a bigram model scores
     P(prev | cand) and P(next | cand) around the target position.
  2. Real-word error detection -- a token can be a valid word yet wrong for its
     context (e.g. "their" vs "there"). If a candidate fits the context far
     better than the original and is lexically close, we flag a real-word error.

The model is built once from the Brown corpus with Laplace smoothing. This is the
"contextual representation" the assignment asks us to justify: cheap, offline,
and good enough to separate obvious context mismatches.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict

import nltk
from nltk.corpus import brown

_BOUNDARY = "<s>"


class ContextModel:
    def __init__(self, corpus: str = "brown") -> None:
        self._corpus = corpus
        self._unigram: Counter[str] = Counter()
        self._bigram: dict[str, Counter[str]] = defaultdict(Counter)
        self._vocab_size = 0
        self._build()

    def _build(self) -> None:
        words = [w.lower() for w in brown.words()]
        self._unigram.update(words)
        prev = _BOUNDARY
        for w in words:
            self._bigram[prev][w] += 1
            prev = w
        self._vocab_size = len(self._unigram)

    def _bigram_logprob(self, prev: str, word: str) -> float:
        """log P(word | prev) with add-1 smoothing."""
        prev, word = prev.lower(), word.lower()
        numer = self._bigram[prev][word] + 1
        denom = sum(self._bigram[prev].values()) + self._vocab_size
        return math.log(numer / denom)

    def context_score(self, prev_word: str | None, candidate: str, next_word: str | None) -> float:
        """Average bigram log-prob of the candidate given its neighbours.

        Returns a log-probability (higher = better fit). Callers compare scores
        relative to each other, so the absolute scale does not matter.
        """
        scores = []
        if prev_word is not None:
            scores.append(self._bigram_logprob(prev_word, candidate))
        if next_word is not None:
            scores.append(self._bigram_logprob(candidate, next_word))
        if not scores:
            # No context: fall back to unigram prevalence.
            count = self._unigram[candidate.lower()] + 1
            return math.log(count / (self._vocab_size + self._unigram.total()))
        return sum(scores) / len(scores)

    def is_known_word(self, word: str) -> bool:
        return word.lower() in self._unigram
