"""Unit tests for candidate-generation primitives (fast, no corpus needed)."""

from __future__ import annotations

from checker.candidates import damerau_levenshtein, phonetic_key


def test_damerau_levenshtein__identical_is_zero():
    assert damerau_levenshtein("doctor", "doctor") == 0


def test_damerau_levenshtein__single_substitution():
    assert damerau_levenshtein("cat", "car") == 1


def test_damerau_levenshtein__transposition_is_one():
    # A single adjacent swap must cost 1 (this is the Damerau part).
    assert damerau_levenshtein("form", "from") == 1
    assert damerau_levenshtein("recieve", "receive") == 1


def test_damerau_levenshtein__insertion_and_deletion():
    assert damerau_levenshtein("hedache", "headache") == 1   # insertion
    assert damerau_levenshtein("letterr", "letter") == 1     # deletion


def test_phonetic_key__sound_alikes_share_key():
    # Words that sound alike should map to the same Double-Metaphone key.
    assert phonetic_key("fisikal") == phonetic_key("physical")
    assert phonetic_key("nite") == phonetic_key("night")
