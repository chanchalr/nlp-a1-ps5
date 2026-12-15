"""Behavioural tests for the end-to-end engine."""

from __future__ import annotations

from checker.engine import SpellChecker


def _suggestions(result):
    return {t.original: t.suggestion for t in result.tokens if t.is_error}


def test_engine_constructs_real_instance():
    # Build the real object (not a mock) and check it exposes the pipeline.
    sc = SpellChecker(enable_kg=False)
    assert sc.enable_kg is False
    assert callable(sc.check)


def test_check__corrects_non_word_errors(checker):
    result = checker.check("The docter gave me medecine.")
    fixes = _suggestions(result)
    assert fixes.get("docter") == "doctor"
    assert fixes.get("medecine") == "medicine"


def test_check__picks_closest_edit_not_a_distant_soundalike(checker):
    # Regression: context must not let "hitachi" beat "headache" for "hedache".
    result = checker.check("I have a bad hedache today.")
    assert _suggestions(result).get("hedache") == "headache"


def test_check__protects_proper_nouns_and_acronyms(checker):
    result = checker.check("Barack Obama visited NASA in Washington.")
    assert result.corrected_text == "Barack Obama visited NASA in Washington."
    assert all(not t.is_error for t in result.tokens)


def test_check__leaves_correct_sentences_unchanged(checker):
    text = "This sentence is perfectly fine."
    result = checker.check(text)
    assert result.corrected_text == text


def test_check__reports_candidates_with_scores(checker):
    result = checker.check("The docter is here.")
    err = next(t for t in result.tokens if t.is_error)
    assert err.candidates
    top = err.candidates[0]
    assert top.text == err.suggestion
    assert 0.0 <= top.final_score <= 2.0   # lexical+context (+kg) combined
