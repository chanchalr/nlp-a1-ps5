"""Known-word lexicon (English).

Backs non-word error detection ("is this token a real word?") and seeds the
dictionary-based candidate generator. A word frequency table also feeds the
lexical score so common words rank above rare ones.
"""

from __future__ import annotations


class Lexicon:
    def __init__(self) -> None:
        # TODO: load word list + frequencies (symspellpy / a bundled frequency dict).
        ...

    def is_known(self, word: str) -> bool:  # noqa: D401 - stub
        raise NotImplementedError

    def frequency(self, word: str) -> int:
        raise NotImplementedError
