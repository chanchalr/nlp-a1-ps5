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

# --- Engine resources --------------------------------------------------------
# Pure-Python stack (no torch/spaCy): n-gram context model over an NLTK corpus.
CONTEXT_CORPUS = "brown"          # NLTK corpus used to build the n-gram model
MAX_EDIT_DISTANCE = 2             # candidate generation radius
KG_PATH = os.path.join(os.path.dirname(__file__), "kg", "data", "healthcare_kg.json")

# --- Flask -------------------------------------------------------------------
HOST = "127.0.0.1"
PORT = 5000
DEBUG = True
