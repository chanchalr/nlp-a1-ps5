"""Hindi language config (registered and ready; not active by default).

Shows the swap story: to use Hindi instead of (or alongside) Malayalam, set
ACTIVE_LANGUAGES = ["hi"] (or ["ml", "hi"]) in config.py and add Hindi aliases
to the KG. No engine changes.
"""

from __future__ import annotations

from languages.base import LanguageConfig

# Devanagari Unicode block: U+0900 - U+097F.
HINDI = LanguageConfig(
    code="hi",
    name="Hindi",
    unicode_range=(0x0900, 0x097F),
    stopwords=frozenset(),
    transliterate=None,
    context_model=None,
    notes="Better Indic tooling; simpler morphology than Malayalam.",
)
