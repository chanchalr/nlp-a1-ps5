"""Language plug-in contract.

Adding or swapping a second language = add one LanguageConfig and register it.
No engine or KG code changes. The config carries only what the pipeline needs to
treat a language's terms correctly; the heavy correction logic stays in English.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from collections.abc import Callable


@dataclass(frozen=True)
class LanguageConfig:
    code: str                         # ISO-ish code used as the alias key in the KG, e.g. "ml", "hi"
    name: str                         # human name, e.g. "Malayalam"
    unicode_range: tuple[int, int]    # script block, used for quick language ID of a token
    stopwords: frozenset[str] = frozenset()
    # Optional romanized <-> native transliteration, if we wire one in.
    transliterate: Callable[[str], str] | None = None
    # Optional masked-LM for this language (e.g. MuRIL); None = rely on KG aliases only.
    context_model: str | None = None
    notes: str = ""

    def contains_script(self, token: str) -> bool:
        """True if any char of the token falls in this language's Unicode block."""
        lo, hi = self.unicode_range
        return any(lo <= ord(ch) <= hi for ch in token)
