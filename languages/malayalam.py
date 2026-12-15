"""Malayalam language config (Task B default second language)."""

from __future__ import annotations

from languages.base import LanguageConfig

# Malayalam Unicode block: U+0D00 - U+0D7F.
MALAYALAM = LanguageConfig(
    code="ml",
    name="Malayalam",
    unicode_range=(0x0D00, 0x0D7F),
    # TODO: fill a small stopword set if needed for language ID / filtering.
    stopwords=frozenset(),
    transliterate=None,          # optional: wire indic-transliteration later
    context_model=None,          # KG aliases carry the multilingual weight; MuRIL optional
    notes="Agglutinative; keep the language at the entity/alias level, not word-level correction.",
)
