"""Correction-candidate generation.

Covers the four edit operations the assignment names: insertion, deletion,
substitution and transposition. Transposition is why we use Damerau-Levenshtein
(optimal string alignment) rather than plain Levenshtein. Phonetic matching
(Double Metaphone) adds sound-alike candidates that edit distance alone misses
(e.g. "fisikal" -> "physical").

Each candidate carries a lexical_score blending:
  - edit similarity (1 - normalised edit distance),
  - a phonetic-match bonus,
  - a small frequency prior (common words beat obscure ones).
"""

from __future__ import annotations

from functools import lru_cache

from metaphone import doublemetaphone

from checker.lexicon import Lexicon
from checker.types import Candidate

# Lexical-score weights (justified in the report).
_W_EDIT = 0.7
_W_PHON = 0.2
_W_FREQ = 0.1


def damerau_levenshtein(a: str, b: str) -> int:
    """Optimal string alignment distance (handles adjacent transpositions)."""
    a, b = a.lower(), b.lower()
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev2: list[int] = []
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(
                prev[j] + 1,        # deletion
                cur[j - 1] + 1,     # insertion
                prev[j - 1] + cost,  # substitution
            )
            if (
                i > 1 and j > 1
                and a[i - 1] == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                cur[j] = min(cur[j], prev2[j - 2] + 1)  # transposition
        prev2, prev = prev, cur
    return prev[lb]


def phonetic_key(word: str) -> str:
    primary, secondary = doublemetaphone(word)
    return primary or secondary or ""


@lru_cache(maxsize=1)
def _phonetic_index(lexicon: Lexicon) -> dict[str, set[str]]:
    """Map Double-Metaphone key -> set of dictionary words with that sound."""
    index: dict[str, set[str]] = {}
    for word in lexicon.iter_words():
        key = phonetic_key(word)
        if key:
            index.setdefault(key, set()).add(word)
    return index


def _lexical_score(original: str, candidate: str, dist: int, same_phonetic: bool, prob: float) -> float:
    maxlen = max(len(original), len(candidate), 1)
    edit_sim = 1.0 - (dist / maxlen)
    freq_prior = min(prob * 50.0, 1.0)   # squash the tiny probabilities into 0..1
    score = _W_EDIT * edit_sim + _W_PHON * (1.0 if same_phonetic else 0.0) + _W_FREQ * freq_prior
    return max(0.0, min(1.0, score))


def generate_candidates(word: str, lexicon: Lexicon, max_edit_distance: int = 2) -> list[Candidate]:
    """Return scored candidates for a word, before context/KG scoring."""
    pool: set[str] = set(lexicon.edit_candidates(word))
    pkey = phonetic_key(word)
    phon_pool = _phonetic_index(lexicon).get(pkey, set())
    pool |= phon_pool
    pool.add(word)

    out: list[Candidate] = []
    for cand in pool:
        dist = damerau_levenshtein(word, cand)
        same_phonetic = cand in phon_pool
        # Keep near-edits and sound-alikes; drop distant, unrelated words.
        if cand.lower() != word.lower() and dist > max_edit_distance and not same_phonetic:
            continue
        sources: list[str] = []
        if dist <= max_edit_distance:
            sources.append("edit_distance")
        if same_phonetic:
            sources.append("phonetic")
        if cand.lower() == word.lower():
            sources.append("original")
        out.append(
            Candidate(
                text=cand,
                lexical_score=_lexical_score(word, cand, dist, same_phonetic, lexicon.prob(cand)),
                sources=sources,
            )
        )
    out.sort(key=lambda c: c.lexical_score, reverse=True)
    return out
