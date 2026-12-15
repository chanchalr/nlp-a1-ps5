"""Spell-checking orchestrator -- the single entry point for the API and evals.

Pipeline per token:

    tokenize (with char offsets)
      -> protect (POS / abbreviation / vocab / non-ASCII)  -> leave alone
      -> detect error:
           non-word  (not in lexicon)            -> always a spelling error
           real-word (in lexicon, but context
                      strongly prefers a near word) -> contextual error
      -> generate candidates (edit + phonetic)
      -> score each candidate's context fit
      -> rank (lexical + context [+ KG])
      -> decide: correct to the best candidate, or retain the original

The KG enhancer (Task B) is injected optionally and only changes ranking, so
Strategy 1 vs Strategy 2 is the single `enable_kg` flag.
"""

from __future__ import annotations

import re

import nltk

import config
from checker.candidates import damerau_levenshtein, generate_candidates
from checker.context import ContextModel
from checker.lexicon import Lexicon
from checker.protect import Protector
from checker.ranking import (
    FUNCTION_WORDS,
    NONWORD_MIN_LEXICAL,
    REALWORD_CTX_DELTA,
    score_candidates,
)
from checker.types import Candidate, CheckResult, TokenResult

# A token is a run of letters/apostrophes (a word) or any single non-space char.
_TOKEN_RE = re.compile(r"[A-Za-z']+|[^\sA-Za-z']")
_WORD_RE = re.compile(r"[A-Za-z']+")


class SpellChecker:
    def __init__(self, enable_kg: bool = False, protected_vocab: set[str] | None = None) -> None:
        self.enable_kg = enable_kg
        self.lexicon = Lexicon()
        self.context = ContextModel(corpus=config.CONTEXT_CORPUS)
        self.protector = Protector(protected_vocab=protected_vocab)
        self.kg_enhancer = None
        if enable_kg:
            # Imported lazily so Task A runs without the KG present.
            from kg.enhancer import KGEnhancer
            from kg.graph import HealthcareKG

            self.kg_enhancer = KGEnhancer(HealthcareKG.load(config.KG_PATH))

    # -- helpers --------------------------------------------------------------

    def _is_word(self, tok: str) -> bool:
        return bool(_WORD_RE.fullmatch(tok)) and any(c.isalpha() for c in tok)

    def _fill_context(self, prev_w: str | None, next_w: str | None, cands: list[Candidate]) -> None:
        for c in cands:
            c.context_score = self.context.context_score(prev_w, c.text, next_w)

    def _match_case(self, original: str, suggestion: str) -> str:
        if original.istitle():
            return suggestion.capitalize()
        if original.isupper():
            return suggestion.upper()
        return suggestion

    # -- main -----------------------------------------------------------------

    def check(self, text: str) -> CheckResult:
        spans = [(m.group(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]
        tokens = [t for t, _, _ in spans]
        word_positions = [i for i, t in enumerate(tokens) if self._is_word(t)]
        protected = self.protector.protected_mask(tokens)

        def neighbour(pos: int, step: int) -> str | None:
            i = pos + step
            while 0 <= i < len(tokens):
                if self._is_word(tokens[i]):
                    return tokens[i].lower()
                i += step
            return None

        results: list[TokenResult] = []
        suggestions: dict[int, str] = {}  # token index -> replacement text

        for pos in word_positions:
            tok, start, end = spans[pos]
            tr = TokenResult(original=tok, start=start, end=end, suggestion=tok)

            if protected[pos]:
                tr.protected = True
                results.append(tr)
                continue

            prev_w, next_w = neighbour(pos, -1), neighbour(pos, 1)
            known = self.lexicon.is_known(tok)
            cands = generate_candidates(tok, self.lexicon, config.MAX_EDIT_DISTANCE)
            self._fill_context(prev_w, next_w, cands)
            if self.kg_enhancer is not None:
                self.kg_enhancer.enhance(sentence=text, candidates=cands)
            score_candidates(cands, use_kg=self.enable_kg)
            tr.candidates = cands

            alternatives = [c for c in cands if c.text.lower() != tok.lower()]

            if not known:
                # Non-word: definitely wrong. Pick the lexically closest real word;
                # context only breaks ties between near-equal candidates (so it
                # helps "recieved"->received vs relieved, but can't let a distant
                # sound-alike beat an obvious edit fix).
                tr.is_error = True
                tr.error_type = "non_word"
                # alternatives are sorted by the (lexical-dominant) final score, so
                # the top one is the closest real word with context as a tie-break.
                if alternatives and alternatives[0].lexical_score >= NONWORD_MIN_LEXICAL:
                    tr.suggestion = self._match_case(tok, alternatives[0].text)
            else:
                # Real-word check: only an error if a near word fits the context far
                # better (raw log-prob gap). Function words are never flagged.
                best = alternatives[0] if alternatives else None
                original = next((c for c in cands if c.text.lower() == tok.lower()), None)
                if (
                    best is not None
                    and original is not None
                    and tok.lower() not in FUNCTION_WORDS
                    and len(tok) >= 3
                    and (best.context_score - original.context_score) >= REALWORD_CTX_DELTA
                    and damerau_levenshtein(tok, best.text) <= config.MAX_EDIT_DISTANCE
                ):
                    tr.is_error = True
                    tr.error_type = "real_word"
                    tr.suggestion = self._match_case(tok, best.text)

            # Show the chosen correction first in the candidate list.
            if tr.suggestion.lower() != tok.lower():
                tr.candidates.sort(
                    key=lambda c: (c.text.lower() != tr.suggestion.lower(), -c.final_score)
                )

            if tr.suggestion != tok:
                suggestions[pos] = tr.suggestion
            results.append(tr)

        # Rebuild the corrected text, keeping punctuation/whitespace intact.
        out: list[str] = []
        last = 0
        for pos, (tok, start, end) in enumerate(spans):
            if pos in suggestions:
                out.append(text[last:start])
                out.append(suggestions[pos])
                last = end
        out.append(text[last:])
        corrected = "".join(out)

        return CheckResult(original_text=text, corrected_text=corrected, tokens=results)
