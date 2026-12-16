# Code flow — the spell checker

How a piece of input text becomes corrected text, tracing the actual call path
through the `checker/` package. This is the *implemented* pipeline (Task A, with
the Task B knowledge-graph boost as an optional step), not the proposed B2
architecture — for that see `report/technical_report.md` §6.

## Entry points

Everything enters through `SpellChecker.check(text) -> CheckResult`
(`checker/engine.py`):

- **Web API** — `app.py` holds one process-wide `SpellChecker(enable_kg=False)`.
  `POST /api/check` with `{"text": "..."}` calls `check()`, prints the original
  and corrected text to the terminal, and returns the `CheckResult` as JSON.
- **Evaluations** — `evaluation/run_task_a_eval.py` and `run_task_b_eval.py`
  construct their own `SpellChecker` (the Task B runner flips `enable_kg=True`)
  and call the same `check()`.

The only difference between Strategy 1 and Strategy 2 is the `enable_kg` flag; it
adds one scoring term and changes nothing else in the flow.

## What is built once

`SpellChecker.__init__` loads the heavy resources a single time so each request
is cheap:

| Attribute | Type | Role |
| --- | --- | --- |
| `self.lexicon` | `Lexicon` (`checker/lexicon.py`) | pyspellchecker frequency dictionary — "is this a word?", edit candidates, word frequency |
| `self.context` | `ContextModel` (`checker/context.py`) | bigram language model over the NLTK Brown corpus |
| `self.protector` | `Protector` (`checker/protect.py`) | decides which tokens must never be changed |
| `self.kg_enhancer` | `KGEnhancer` or `None` (`kg/enhancer.py`) | only constructed when `enable_kg=True` (imported lazily, so Task A runs without the KG) |

## The pipeline, step by step

### 1. Tokenize with offsets

`check()` splits the text with `_TOKEN_RE` (`[A-Za-z']+` for words, or any single
non-space character for punctuation), keeping each token's `(text, start, end)`
char span. Offsets are what let the corrected text be rebuilt with punctuation and
whitespace untouched. `word_positions` is the subset of indices that are actual
words (`_is_word`).

### 2. Protect tokens that must not change

`Protector.protected_mask(tokens)` tags the whole token list once with NLTK's
POS tagger and returns a per-token boolean. A token is protected (reported but
never auto-corrected) when any of these hold:

- it is a proper noun (POS tag `NNP`/`NNPS`);
- it looks like an abbreviation/acronym (`USA`, `mRNA`, `iOS`);
- it is in the caller-supplied `protected_vocab` (domain terms, product names);
- it contains non-ASCII characters (a multilingual token — e.g. Malayalam `പനി`).

The sentence-initial token is not treated as a proper noun on capitalisation
alone, since every sentence starts with a capital.

### 3. Per word token

For each word position the engine builds a `TokenResult` and, unless the token is
protected, runs the core loop. The previous and next *word* neighbours (skipping
punctuation) are found by `neighbour()` and drive context scoring.

#### 3a. Generate candidates — `generate_candidates` (`checker/candidates.py`)

The candidate pool is the union of:

- **edit-distance** neighbours from `Lexicon.edit_candidates` (pyspellchecker's
  known words reachable by edits);
- **phonetic** neighbours — words sharing the token's Double Metaphone key
  (`metaphone.doublemetaphone`), via a lexicon-wide phonetic index built once and
  cached;
- the **original token itself** (so "keep the word" is always an option).

Candidates further than `MAX_EDIT_DISTANCE` (2) that are also not phonetic matches
are dropped. Each surviving candidate gets a `lexical_score` in `[0, 1]`:

```
lexical = 0.7 · edit_similarity + 0.2 · phonetic_match + 0.1 · frequency_prior
```

where `edit_similarity = 1 − dist/maxlen`, `phonetic_match` is 1 if the candidate
shares the sound key, and `frequency_prior` is the (squashed) corpus frequency —
so common corrections outrank obscure ones. Damerau-Levenshtein is used (not plain
Levenshtein) because it models **transposition** alongside insertion, deletion and
substitution — the four edit operations the brief names.

#### 3b. Score context — `ContextModel.context_score` (`checker/context.py`)

For each candidate, `_fill_context` sets a `context_score` = the average bigram
log-probability of the candidate given its neighbours: `log P(cand | prev)` and
`log P(next | cand)`, with add-1 (Laplace) smoothing over the Brown corpus. With
no neighbours it falls back to unigram prevalence. Higher = fits the sentence
better. Scores are only ever compared relative to each other.

#### 3c. KG boost (Strategy 2 only) — `KGEnhancer.enhance` (`kg/enhancer.py`)

If the enhancer is present, it sets each candidate's `kg_score` in `[0, 1]`:

- `0.0` — the candidate is not a domain entity;
- `0.5` (`KG_ALIAS_SCORE`) — the candidate resolves to a KG entity by id or by any
  (multilingual) alias;
- `1.0` — alias **plus** relationship evidence: a KG neighbour of that entity also
  appears elsewhere in the sentence (e.g. a drug near a disease it `treats`).

This is the step that lets the graph *influence* ranking rather than just be
queried, and it is what the perturbation experiment probes.

#### 3d. Rank — `score_candidates` (`checker/ranking.py`)

Context log-probs are normalised across the candidate set with a **z-score +
sigmoid** (not min-max): when all candidates fit the context similarly, every
`ctx_norm` sits near 0.5 so lexical similarity decides; the context term only pulls
away when one candidate genuinely fits better. Then:

```
final = 0.8 · lexical + 0.2 · ctx_norm            (Strategy 1)
final = 0.8 · lexical + 0.2 · ctx_norm + 0.5 · kg  (Strategy 2)
```

Candidates are sorted best-first. Lexical dominates because for spelling the
closest real word is usually right; context is a tie-breaker.

#### 3e. Decide — correct or retain

The decision uses the ranked candidates plus thresholds from `ranking.py`:

- **Non-word** (`Lexicon.is_known` is false): definitely an error
  (`error_type = "non_word"`). Correct to the top alternative **only if** its
  `lexical_score ≥ NONWORD_MIN_LEXICAL` (0.40); otherwise retain the original
  (insufficient evidence).
- **Real word** (known): only an error (`error_type = "real_word"`) when **all**
  hold — the best alternative's `context_score` beats the original's by at least
  `REALWORD_CTX_DELTA` (3.0 nats, ~20× more likely in context), the token is not a
  `FUNCTION_WORD`, it is at least 3 characters, and the alternative is within
  `MAX_EDIT_DISTANCE`. These guards keep the false-correction rate at 0.0.

The chosen correction has its case matched to the original (`_match_case`:
Title/UPPER/lower) and is moved to the front of the token's candidate list for
display.

### 4. Reassemble

`check()` walks the original spans and splices each accepted `suggestion` back in
at its char offsets, copying the untouched stretches (including all punctuation and
whitespace) verbatim. The result is a `CheckResult(original_text, corrected_text,
tokens)`.

## Flow at a glance

```mermaid
flowchart TD
    IN[check text] --> TOK[Tokenize with offsets]
    TOK --> PROT[Protect proper nouns / abbrev / non-ASCII / domain]
    PROT -->|protected| KEEP[Report, never change]
    PROT -->|word token| GEN[Generate candidates<br/>edit + phonetic + original]
    GEN --> CTX[Context score<br/>Brown bigram log-prob]
    CTX --> KG[KG boost<br/>Strategy 2 only]
    KG --> RANK[Rank<br/>0.8 lexical + 0.2 context + 0.5 kg]
    RANK --> DEC{Known word?}
    DEC -->|non-word| NW[Correct if lexical >= 0.40,<br/>else retain]
    DEC -->|real word| RW[Correct only if context gap >= 3.0<br/>and guards pass, else retain]
    NW --> OUT[Splice back at offsets]
    RW --> OUT
    KEEP --> OUT
    OUT --> RES[CheckResult]
```

## Data shapes (`checker/types.py`)

- **`Candidate`** — `text`, `lexical_score`, `context_score`, `kg_score`,
  `final_score`, and `sources` (e.g. `["edit_distance", "phonetic", "kg_alias"]`)
  for inspection.
- **`TokenResult`** — `original`, char `start`/`end`, `is_error`, `error_type`,
  `protected`, the ranked `candidates`, and the chosen `suggestion`.
- **`CheckResult`** — `original_text`, `corrected_text`, and the list of
  `TokenResult`. The API returns this via `dataclasses.asdict`, so the frontend
  gets every candidate and its scores.

## Two worked examples

- **Non-word, `recieved`.** Not in the lexicon → non-word error. Candidates
  include `received` (edit distance 2, transposition of `ie`) and `relieved`.
  Lexical similarity ranks `received` highest; context is only a tie-break. It
  clears the 0.40 floor, so the token is corrected to `received`.
- **Real word, `their` → `there`.** `their` is a valid word, so it is corrected
  only if `there` fits the context by a ≥3.0 log-prob margin and passes the guards.
  On weak local context the engine abstains and keeps `their` — the deliberate
  conservative behaviour behind the 0.0 false-correction rate.
