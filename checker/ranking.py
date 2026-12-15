"""Candidate ranking and the correct-or-retain decision.

The engine fills each candidate's lexical_score (candidates.py), context_score
(context.py, a log-prob) and kg_score (Task B). Ranking then:

  1. normalises context log-probs to 0..1 across the candidate set (min-max), so
     they combine sensibly with the already-0..1 lexical and KG scores;
  2. computes final_score = w_lex*lex + w_ctx*ctx_norm (+ w_kg*kg);
  3. sorts best-first.

Decision thresholds live here too: a non-word is corrected only if the best
candidate clears a floor; otherwise the original is retained ("insufficient
evidence"). The weights and thresholds are the ranking parameters the assignment
asks us to justify.
"""

from __future__ import annotations

import math

from checker.types import Candidate

# Combination weights. Lexical dominates: for spelling, the closest real word is
# usually right, and context only breaks ties between near-equal candidates
# (e.g. "recieved" -> received vs relieved). Real-word error *detection* uses the
# raw context gap separately (see engine), so it is unaffected by these weights.
W_LEX = 0.8
W_CTX = 0.2
W_KG = 0.5   # added on top when the Task B enhancer is on

# Decision thresholds (tuned on the dev set).
# A non-word is definitely wrong, so we pick the lexically closest real word and
# only retain it when even the best candidate is a poor match.
NONWORD_MIN_LEXICAL = 0.40
# A real word is only "wrong" if a near candidate fits the context far better.
# Measured as a raw bigram log-prob gap (nats): 3.0 ~ the candidate is ~20x more
# likely in context. Kept deliberately high to avoid false corrections.
REALWORD_CTX_DELTA = 3.0

# Ultra-common function words are never treated as real-word errors (guards
# against "a"->"au", "my"->"may" noise from a weak context model).
FUNCTION_WORDS = frozenset(
    "a an the and or but if then of to in on at by for with from into over "
    "is am are was were be been being do does did have has had i you he she "
    "it we they me him her us them my your his its our their this that these "
    "those as so no not up out off than too very can will just".split()
)


def score_candidates(candidates: list[Candidate], use_kg: bool = False) -> list[Candidate]:
    """Fill final_score and return candidates best-first.

    Context log-probs are normalised with a z-score + sigmoid rather than min-max.
    Min-max pins the best/worst candidate to 1/0 regardless of how small the real
    gap is, which lets a meaningless context edge override a clear lexical winner.
    The sigmoid gives ~0.5 to every candidate when contexts are similar (so
    lexical decides) and only pulls away when one genuinely fits better.
    """
    if not candidates:
        return []

    ctx_values = [c.context_score for c in candidates]
    mean = sum(ctx_values) / len(ctx_values)
    var = sum((x - mean) ** 2 for x in ctx_values) / len(ctx_values)
    std = math.sqrt(var) or 1.0

    for c in candidates:
        z = (c.context_score - mean) / std
        ctx_norm = 1.0 / (1.0 + math.exp(-z))
        c.final_score = W_LEX * c.lexical_score + W_CTX * ctx_norm
        if use_kg:
            c.final_score += W_KG * c.kg_score

    candidates.sort(key=lambda c: c.final_score, reverse=True)
    return candidates
