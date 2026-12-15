"""Pre-download/cache models so the app runs in the virtual lab (offline-friendly).

Run once after installing requirements:
    python scripts/download_models.py
"""

from __future__ import annotations


def main() -> None:
    # TODO: fetch the distilbert masked-LM and the spaCy en_core_web_sm model.
    raise NotImplementedError


if __name__ == "__main__":
    main()
