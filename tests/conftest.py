"""Shared fixtures. The engine loads a corpus and builds a phonetic index, so we
build one SpellChecker per test session and reuse it.
"""

from __future__ import annotations

import pytest

from checker.engine import SpellChecker


@pytest.fixture(scope="session")
def checker() -> SpellChecker:
    return SpellChecker(enable_kg=False)
