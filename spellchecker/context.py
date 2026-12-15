"""Contextual scoring via a masked language model.

Two jobs:
  1. Real-word error detection -- a token can be a valid word but wrong for its
     context (e.g. "their" vs "there"). We mask the token and ask the model how
     surprised it is by the original vs the candidates.
  2. Context score for ranking -- how well each candidate fits the sentence.

Default model: distilbert-base-uncased (small, runs on CPU in the lab).
"""

from __future__ import annotations


class ContextModel:
    def __init__(self, model_name: str = "distilbert-base-uncased") -> None:
        # TODO: lazy-load the masked-LM; cache it for the lab (see scripts/download_models.py).
        self.model_name = model_name

    def context_score(self, sentence: str, index: int, candidate: str) -> float:
        """Probability-like score for `candidate` at token `index` in `sentence`."""
        raise NotImplementedError
