"""Project configuration.

The second-language swap lives here. To change languages, edit ACTIVE_LANGUAGES:
    ["ml"]         -> Malayalam only (default)
    ["hi"]         -> Hindi only
    ["ml", "hi"]   -> both
Any code must be registered in languages/registry.py.
"""

from __future__ import annotations

import os

# --- Multilingual (Task B) ---------------------------------------------------
ACTIVE_LANGUAGES: list[str] = ["ml"]

# --- Models / resources ------------------------------------------------------
CONTEXT_MODEL = "distilbert-base-uncased"
SPACY_MODEL = "en_core_web_sm"
KG_PATH = os.path.join(os.path.dirname(__file__), "kg", "data", "healthcare_kg.json")

# --- Flask -------------------------------------------------------------------
HOST = "127.0.0.1"
PORT = 5000
DEBUG = True
