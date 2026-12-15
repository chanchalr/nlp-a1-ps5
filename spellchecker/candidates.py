"""Correction-candidate generation.

Covers the four edit operations the assignment names explicitly:
insertion, deletion, substitution and transposition (Damerau-Levenshtein handles
transposition). Phonetic matching (Metaphone) catches sound-alike errors that
edit distance misses, and the lexicon supplies dictionary neighbours.
"""

from __future__ import annotations

from spellchecker.types import Candidate


def generate_candidates(word: str, max_edit_distance: int = 2) -> list[Candidate]:
    """Return raw candidates for a word, before context/KG scoring."""
    # TODO: Damerau-Levenshtein neighbours + phonetic matches + dict lookup,
    # each tagged in Candidate.sources and given a lexical_score.
    raise NotImplementedError
