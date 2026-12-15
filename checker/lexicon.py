"""Known-word lexicon (English), backed by pyspellchecker's frequency dictionary.

Used for:
  - non-word detection ("is this a real word?"),
  - a pool of real words near a misspelling (edit-distance candidates),
  - word frequency, which feeds the lexical score so common corrections rank
    above rare ones.
"""

from __future__ import annotations

from spellchecker import SpellChecker as _PySpell


class Lexicon:
    def __init__(self) -> None:
        self._spell = _PySpell(distance=2)
        self._freq = self._spell.word_frequency

    def is_known(self, word: str) -> bool:
        return word.lower() in self._freq

    def frequency(self, word: str) -> int:
        return self._freq[word.lower()]

    def total(self) -> int:
        return self._freq.total_words

    def iter_words(self):
        """Iterate every known word (used to build the phonetic index)."""
        return iter(self._freq.dictionary.keys())

    def prob(self, word: str) -> float:
        """Relative corpus frequency of a word (0..1)."""
        total = self.total()
        return (self.frequency(word) / total) if total else 0.0

    def edit_candidates(self, word: str) -> set[str]:
        """Real words within pyspellchecker's edit distance of `word`."""
        # candidates() returns known words reachable by edits; falls back to the
        # word itself when nothing is near.
        found = self._spell.candidates(word)
        return set(found) if found else {word}
