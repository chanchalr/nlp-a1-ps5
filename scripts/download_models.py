"""Download the NLTK data the app needs, so it runs offline in the virtual lab.

Run once after installing requirements:
    python scripts/download_models.py
"""

from __future__ import annotations

import nltk

# punkt / punkt_tab: sentence + word tokenization.
# averaged_perceptron_tagger(_eng): POS tagging for proper-noun protection.
# brown: general-English corpus for the n-gram context model.
_RESOURCES = [
    "punkt",
    "punkt_tab",
    "averaged_perceptron_tagger",
    "averaged_perceptron_tagger_eng",
    "brown",
]


def main() -> None:
    for res in _RESOURCES:
        print(f"downloading {res} ...")
        nltk.download(res, quiet=True)
    print("done.")


if __name__ == "__main__":
    main()
