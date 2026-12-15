"""Language registry: the one place that knows which languages exist and which
are active for a given run.

    from languages.registry import get_active_languages, get_language

Active set comes from config.ACTIVE_LANGUAGES, so swapping Malayalam for Hindi
(or running both) is a one-line change in config.py.
"""

from __future__ import annotations

from languages.base import LanguageConfig
from languages.malayalam import MALAYALAM
from languages.hindi import HINDI

# Every language the project knows how to handle, keyed by code.
_REGISTRY: dict[str, LanguageConfig] = {
    MALAYALAM.code: MALAYALAM,
    HINDI.code: HINDI,
}


def get_language(code: str) -> LanguageConfig:
    if code not in _REGISTRY:
        raise KeyError(f"Unknown language code {code!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[code]


def get_active_languages() -> list[LanguageConfig]:
    # Imported here to avoid a config <-> registry import cycle.
    from config import ACTIVE_LANGUAGES

    return [get_language(code) for code in ACTIVE_LANGUAGES]


def detect_language(token: str) -> LanguageConfig | None:
    """Best-effort: which active non-English language does this token belong to?"""
    for lang in get_active_languages():
        if lang.contains_script(token):
            return lang
    return None
