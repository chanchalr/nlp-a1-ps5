"""Candidate ranking and the correct-or-retain decision.

final_score = w_lex * lexical_score
            + w_ctx * context_score
            + w_kg  * kg_score        # 0 unless the Task B enhancer is on

The weights are the "ranking parameters" the assignment asks us to justify, and
a confidence threshold decides whether we correct at all -- below it we retain
the original word (the "insufficient evidence" requirement).
"""

from __future__ import annotations

from spellchecker.types import Candidate

# Starting weights; tuned on the evaluation set and reported in the write-up.
W_LEX = 0.4
W_CTX = 0.6
W_KG = 0.5
CORRECTION_THRESHOLD = 0.0  # TODO: calibrate on the dev set.


def score_candidates(candidates: list[Candidate], use_kg: bool = False) -> list[Candidate]:
    """Fill final_score and return candidates sorted best-first."""
    raise NotImplementedError


def should_correct(original: str, best: Candidate) -> bool:
    """Retain the original unless the best candidate clears the threshold."""
    raise NotImplementedError
