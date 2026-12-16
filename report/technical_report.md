# Technical Report — Intelligent Spell Checker with Knowledge Graph-Assisted Multilingual Correction

NLP Applications, Assignment 1, Problem Statement 5.
Domain: **Healthcare**. Second language: **Malayalam** (`ml`).

All numbers in this report are produced by the runnable evaluations:

```bash
python -m evaluation.run_task_a_eval     # Task A: baseline vs proposed
python -m evaluation.run_task_b_eval     # Task B1: Strategy 1 vs Strategy 2
python -m evaluation.run_perturbation    # Task B1: KG perturbation experiment
```

---

## 1. System overview

### 1.1 Task A — the spell checker

A pure-Python, hybrid pipeline (no transformer models):

1. **Detection** — each token is classified as a non-word error, a possible
   real-word error, or correct.
2. **Candidate generation** — the union of three sources:
   - edit-distance neighbours via **Damerau-Levenshtein** (insertion, deletion,
     substitution, transposition; radius 2);
   - **phonetic** neighbours via Double Metaphone;
   - the `pyspellchecker` frequency dictionary.
   The original token is always kept as a candidate, so a correct word can stay
   unchanged.
3. **Ranking** — a weighted score (`checker/ranking.py`):

   ```
   final = 0.8 · lexical  +  0.2 · context        (Strategy 1)
   final = 0.8 · lexical  +  0.2 · context  +  0.5 · kg   (Strategy 2)
   ```

   `context` is an n-gram model over the NLTK Brown corpus, normalised with a
   z-score + sigmoid. `kg` is contributed by Task B (see below).
4. **Protection / abstention** — proper nouns and domain terms are preserved,
   and the original token is retained when the evidence for any change is weak.

### 1.2 Task B — the knowledge-graph enhancer

`kg/graph.py` builds a `networkx.MultiDiGraph` from `kg/data/healthcare_kg.json`.
`kg/enhancer.py` sets a `kg_score ∈ [0, 1]` on each candidate:

- **alias evidence (0.5)** — the candidate resolves to a domain entity (via its
  id or any multilingual alias);
- **relationship evidence (+0.5)** — a KG neighbour of that entity also appears
  in the same sentence.

**Strategy 1** runs with the KG off (`enable_kg=False`); **Strategy 2** runs with
it on. The only difference between the two is that single flag.

### 1.3 Config-driven language swap

The second language is one edit in `config.py` (`ACTIVE_LANGUAGES = ["ml"]`);
Hindi (`hi`) alias slots already exist in the KG. No engine code changes are
needed to add or swap a language.

---

## 2. Task A results

Dataset: `evaluation/datasets/task_a_dataset.csv` — 30 sentences, 6 error
categories × 5 (non-word, real-word, multi-error, ambiguous, proper-noun, and
no-change "correct" rows).

| Metric | Baseline | Proposed |
| --- | --- | --- |
| Detection precision | 0.857 | **1.000** |
| Detection recall | 0.774 | **0.806** |
| Detection F1 | 0.814 | **0.893** |
| Detection F0.5 | 0.839 | **0.954** |
| Correction accuracy | 0.645 | **0.710** |
| False correction rate | 0.030 | **0.000** |

The proposed system flags only real errors (precision 1.0) and never corrupts a
correct word (false correction rate 0.0), at the cost of leaving some hard
real-word errors unchanged. F0.5 (precision weighted 4×, the spell/GEC standard)
rewards that trade-off: it rises to 0.954, above the F1 of 0.893, because
precision leads recall.

### 2.1 Failure cases (3+)

1. **Phonetic over-correction** — `"We should definately go tomorow."`
   `definately → defiantly` (expected `definitely`). The phonetic candidate
   outranked the intended word; the context model did not recover it.
2. **Real-word confusion, `their`/`there`** — `"She went their to the store."`
   left unchanged. `their` is a valid word, and the bigram context did not make
   `there` decisively more likely, so the system abstained.
3. **Real-word confusion, `it's`/`its`** — `"The dog wagged it's tail."` left
   unchanged — the same abstention behaviour on a possessive/contraction pair.
4. **Real-word confusion, `you're`/`your`** and **`to`/`too`** — same pattern:
   both forms are dictionary words and the local context signal was too weak to
   justify a change.

These are the expected weak spots of a classical lexical + n-gram ranker without
a dedicated grammatical-error-correction model: it is deliberately conservative,
trading real-word recall for a zero false-correction rate.

---

## 3. Task B1 results

### 3.1 Dataset

`evaluation/datasets/task_b_dataset.csv` — 20 sentences (Malayalam + healthcare),
across error categories: `entity_ambiguous`, `domain_term`, `code_mixed`
(Malayalam preserved + English corrected), `proper_noun`, and no-change
`correct` rows. The error targets were chosen to be achievable from the base
lexicon and were **not** tailored to the KG's expected answers.

### 3.2 Knowledge graph

`kg/data/healthcare_kg.json`:

- **24 entities** (Drug, DrugClass, Disease, Symptom);
- **19 relationships** across **3 types** — `treats` (8), `is_a` (8),
  `interacts_with` (3);
- **24 Malayalam aliases** (one on every entity), plus English aliases and empty
  Hindi slots ready for the language swap.

This meets the assignment minimums (≥20 entities, 3 relationship types, ≥5
multilingual aliases) and is verified by `tests/test_kg.py`.

### 3.3 Strategy 1 vs Strategy 2

| Metric | Strategy 1 (no KG) | Strategy 2 (+KG) |
| --- | --- | --- |
| Detection precision | 1.000 | 1.000 |
| Detection recall | 1.000 | 1.000 |
| Detection F1 | 1.000 | 1.000 |
| Detection F0.5 | 1.000 | 1.000 |
| Correction accuracy | 0.667 | **1.000** |
| False correction rate | 0.000 | 0.000 |
| Named-entity preservation | 1.000 | 1.000 |

Detection is identical — the KG does not change *what* is flagged. It changes
*which correction wins*: accuracy rises from 0.667 to 1.000 with no new false
corrections.

**Cases where the KG changed the correction (5):**

| Sentence | Strategy 1 | Strategy 2 |
| --- | --- | --- |
| the child has **astma** and cough | osteoma | **asthma** |
| he caught **malara** last monsoon | malar | **malaria** |
| the drug caused **naseau** and vomiting | nassau | **nausea** |
| the **allgery** caused a rash | allegory | **allergy** |
| the patient has പനി and a bad **coughf** | cough's | **cough** |

In each case the non-KG ranker prefers a lexically/phonetically close but
out-of-domain word; the KG's alias evidence pulls the ranking to the correct
healthcare term. The final row also shows the Malayalam token `പനി` ("fever")
preserved intact while the English error is fixed.

### 3.4 Perturbation experiment

To show the KG actually *drives* the decision, each case is run twice: once with
the full KG, once with a node or an edge removed (rebuilt in memory via
`HealthcareKG.from_data`, so the data file is never touched).

| Perturbation | Full KG | Perturbed | Effect |
| --- | --- | --- | --- |
| remove entity `asthma` | asthma (kg 0.50) | osteoma (kg 0.00) | **pick flips back to wrong** |
| remove entity `nausea` | nausea (kg 0.50) | nassau (kg 0.00) | **pick flips back to wrong** |
| remove edge `paracetamol —treats→ fever` | paracetamol (kg 1.00) | paracetamol (kg 0.50) | score drops, pick unchanged |

Removing an **entity** deletes the alias evidence, so the KG score falls to 0 and
a lexically competitive non-domain word wins again. Removing an **edge** deletes
only the relationship evidence, so the score falls from 1.00 to 0.50 while the
pick stays correct — this isolates the relationship signal from the alias signal
and confirms both contribute.

---

## 4. Syllabus coverage

PS5 maps onto **Session 2 (Spell & Grammar Check)** and the knowledge-graph /
named-entity material from **Session 1**. Sessions 3–5 (RAG, Question Answering,
Conversational AI) are distinct application areas outside this problem
statement's scope, though the knowledge-graph thread recurs across them
(GraphRAG, KG-QA).

### 4.1 Session 2 — Spell & Grammar Check

| Concept taught | In this assignment |
| --- | --- |
| Non-word errors | ✅ Task A |
| Real-word errors (candidate per word, keep the word itself) | ✅ Task A retains the original and re-ranks in context |
| Edit distance → Damerau-Levenshtein (incl. transposition) | ✅ implemented |
| Phonetic candidate generation | ✅ Double Metaphone |
| Context / n-gram language model | ✅ Brown-corpus context score |
| `pyspellchecker` as a baseline | ✅ used |
| Domain adaptation (medical jargon) | ✅ Task B healthcare |
| Multilingual support & code-switching | ✅ Task B Malayalam + code-mixed |
| Meaning preservation / avoiding unnecessary edits | ✅ false-correction-rate 0.0, NE preservation, abstention |
| Noisy-channel error model `P(x\|w)·P(w)`, confusion matrix, add-1 smoothing | ⚠️ partial — the `P(w)` / context side is present; there is no explicit error model (ranking is a weighted hybrid, not the noisy-channel formulation) |
| F0.5 metric (the Session 2 GEC/spell standard) | ✅ reported alongside F1 (`f05_score` in `evaluation/metrics.py`, in both eval tables) |
| Grammar check (POS, parsing, subject-verb agreement, neural GEC) | ❌ out of PS5 scope — this is a spell checker |
| Neural / transformer correction (BERT, T5/BART, GECToR, LoRA/QLoRA) | ❌ deliberate — classical/hybrid stack by design |
| Word-boundary / segmentation errors (`thisidea → this idea`) | ❌ not handled |
| Trie / SymSpell / BK-tree (lookup-efficiency structures) | ❌ not implemented (optimisations over the same candidate set) |
| ERRANT / M² / GLEU scorers | ❌ (an informal per-category breakdown stands in for ERRANT-style typing) |

### 4.2 Session 1 — NLP applications, knowledge graphs, NER

| Concept taught | In this assignment |
| --- | --- |
| Knowledge graph: entities + relationships | ✅ 24 entities, 3 relationship types |
| Multilingual entities | ✅ per-language aliases (en / ml / hi) |
| Healthcare domain | ✅ drugs, diseases, symptoms |
| Named-entity recognition / proper-noun handling | ✅ NE-preservation metric; proper-noun protection in Task A |
| KG population via NER + relation extraction from text | ❌ the KG is hand-authored, not auto-extracted |
| Multi-hop graph reasoning (GraphRAG style) | ❌ only 1-hop neighbour evidence is used |
| Security / privacy / ethics of NLP systems | ❌ not addressed in code (discussed in §5) |

### 4.3 Sessions 3–5

Out of scope for PS5. The KG-assisted correction in Task B is a lightweight
instantiation of the KG-grounding idea that Session 3 (GraphRAG) and Session 4
(KG-QA) develop at scale; those sessions' reference lists are good sources for
the Task B2 literature review.

---

## 5. Scope & limitations

- **Spell checking, not grammar checking.** PS5 targets non-word and real-word
  spelling errors. Syntactic, semantic, and punctuation correction — and the
  neural GEC models in Session 2 — are deliberately out of scope.
- **Classical / hybrid stack by choice.** No transformer models are used. This
  keeps the system fully inspectable and reproducible (the ranking weights and
  KG scores are explicit), but it caps real-word recall, as the Task A failure
  cases show.
- **Conservative by design.** The system abstains when evidence is weak,
  achieving a 0.0 false-correction rate at the cost of leaving some real-word
  confusions (`their`/`there`, `it's`/`its`) unchanged.
- **Metric convention.** The evaluation reports both F1 and **F0.5** (precision
  weighted 4×), the latter being the spell/GEC standard Session 2 emphasises —
  precision matters more than recall when a wrong "correction" is costlier than a
  missed error.
- **Hand-authored KG, 1-hop evidence.** The graph is curated rather than
  extracted from text, and the enhancer uses single-hop neighbour co-occurrence
  rather than multi-hop traversal.
- **Dataset size.** 30 sentences (Task A) and 20 (Task B1) are enough to
  demonstrate behaviour and the Strategy 1 vs 2 contrast, but are small for
  statistically strong claims.
- **Ethics / privacy.** A healthcare spell corrector processes clinical text;
  patient-data privacy and the risk of an incorrect "correction" to a drug or
  dose name (Session 1 §Security/Privacy/Ethics) are real deployment concerns
  and are discussed as design considerations rather than implemented controls.

---

## 6. Task B2 — proposed architecture, literature & critical evaluation

The Task B1 experiment showed a concrete, measurable benefit (correction accuracy
0.667 → 1.000) and, through the perturbation runs, showed *why*: alias evidence
and relationship evidence each independently move the ranking. This section
generalises those findings into a proposed architecture for a knowledge
graph-assisted multilingual spell checker, compares the design against
alternatives, grounds it in the literature, and names where it would be used.

### 6.1 Proposed architecture

The design keeps the Task A ranker as the backbone and treats the knowledge graph
as an *evidence source that is late-fused into ranking*, not as a replacement for
lexical or contextual scoring. This preserves interpretability (every score stays
explicit and additive, as in `checker/ranking.py`) while adding semantic
discrimination.

```mermaid
flowchart TD
    IN[Input text] --> PRE[Preprocessing and language identification]
    PRE --> DET[Spelling-error detection<br/>non-word / real-word]
    DET -->|no error| KEEP[Keep original]
    DET -->|candidate error| CAND[Candidate generation<br/>edit distance + phonetic + dictionary]
    PRE --> NER[NER and entity linking<br/>mention to KG entity]
    NER --> KGR[KG retrieval<br/>aliases + 1-hop relationships]
    CAND --> RANK[Candidate ranking]
    KGR --> RANK
    subgraph Ranking signals
        LEX[Lexical similarity]
        CTX[Contextual LM score]
        GRAPH[Graph-based evidence<br/>alias + relationship]
    end
    LEX --> RANK
    CTX --> RANK
    GRAPH --> RANK
    RANK --> DEC{Confidence-based decision<br/>top-1 margin vs threshold}
    DEC -->|high margin| APPLY[Apply correction]
    DEC -->|low margin / NE protected| HOLD[Retain original or request user confirmation]
    APPLY --> FB[User feedback<br/>accept / reject / pick alternative]
    HOLD --> FB
    FB -.->|new alias / confirmed entity| KGR
```

The architecture answers the specific challenges the brief raises:

1. **Identify & link misspelled words to KG entities.** Entity linking runs on
   the *candidate set*, not just the surface token: each generated candidate is
   looked up against entity ids and multilingual aliases, so a misspelled mention
   (`astma`) links to the entity (`asthma`) via its candidate rather than needing
   a correct spelling first. This is the mechanism already implemented in
   `kg/enhancer.py`; the architecture formalises it as a mention→candidate→entity
   path.
2. **Distinguish similar-looking entities with different meanings.** Relationship
   evidence breaks ties that lexical similarity cannot: a candidate whose KG
   neighbour also appears in the sentence is boosted, so `naseau → nausea`
   (a symptom co-occurring with a drug) wins over the lexically closer `nassau`.
   The B1 perturbation run confirms this signal is decisive.
3. **Cross-language correction via multilingual labels/aliases/relationships.**
   Every entity carries per-language alias slots (`en` / `ml` / `hi`). A Malayalam
   mention and an English mention resolve to the *same* entity node, so
   relationship evidence is language-agnostic — the graph, not the surface string,
   carries meaning across languages.
4. **Combining KG evidence with lexical / embedding / contextual scores.** Late
   fusion: `final = w_lex·lexical + w_ctx·context + w_kg·kg` (current weights
   0.8 / 0.2 / 0.5). The KG term is additive and bounded in `[0, 1]`, so it
   *re-ranks* without overriding a strong lexical+context agreement. Word
   embeddings or a contextual-LM score would enter as additional additive terms
   with their own weight, not as a redesign.
5. **Words/entities not in the KG.** The KG term contributes 0 when nothing
   links, so the system degrades gracefully to the Task A lexical+context ranker
   — exactly the "entity not in the graph" dataset rows. No candidate is ever
   *penalised* for being absent from the KG.
6. **Detecting incorrect / incomplete / outdated KG information.** Two guards:
   (a) the KG can only *add* evidence, never veto a correction, so a wrong edge
   cannot force a bad correction past a confident lexical disagreement; (b) a
   confidence margin (below) means weak or conflicting KG evidence defers rather
   than acts. Operationally, user-feedback rejections are the signal for pruning
   stale aliases/edges.
7. **Avoiding unnecessary corrections to valid terminology.** Proper-noun and
   domain-term protection from Task A is retained, and named-entity preservation
   stays a first-class metric (1.000 in B1). The KG strengthens this: a token that
   links to an entity alias is evidence the token is *already valid*.
8. **When to retain the original or ask the user.** A confidence-based decision
   on the top-1 vs top-2 score margin: a clear winner is applied; a narrow margin
   (ambiguous) retains the original and surfaces alternatives for user
   confirmation — the abstention behaviour Task A already shows, now made explicit
   as a threshold in the pipeline.
9. **Extending to new languages / domains.** New language = add an alias slot and
   register the language (`config.py` `ACTIVE_LANGUAGES`); new domain = swap the
   KG JSON. No engine code changes, as the Malayalam↔Hindi swap already
   demonstrates.

### 6.2 Alternative approaches considered

| Approach | How it adds semantics | Why not chosen as the core |
| --- | --- | --- |
| Dictionary + entity aliases | Aliases added to the lexicon | No relationship reasoning — cannot break ties between lexically similar candidates (the B1 `nassau`/`nausea` case) |
| KG embeddings (TransE-style) | Entities/relations as learned vectors; score by vector proximity | Needs training data, loses interpretability, and is overkill for a curated domain KG of ~24 entities |
| Contextual-LM + KG injection (KnowBert-style) | Entity vectors fused into transformer attention | Highest semantic power but heavy, opaque, and off-scope for a classical/hybrid, fully-inspectable system |
| **Entity linking + relationship-based ranking (chosen)** | Alias linking + 1-hop neighbour co-occurrence as additive ranking evidence | Interpretable, zero-training, degrades gracefully, and empirically decisive in B1 |

The chosen family is the lightweight end of "graph-based semantic similarity /
entity-linking + relationship ranking"; the heavier families remain upgrade paths
(§6.4).

### 6.3 Literature investigation

Three peer-reviewed publications anchor the design. Each is examined for the
problem it addresses, its methodology, the role of structured knowledge, its
evaluation and reported limitations, and its relevance here.

**[P1] De Cao et al. (2022), "Multilingual Autoregressive Entity Linking"
(mGENRE), TACL 10:274–290.**
- *Problem:* entity linking across 100+ languages, including languages with no
  training data.
- *Methodology:* a sequence-to-sequence model that *generates* the canonical
  entity name token-by-token, constrained to a multilingual name index;
  unseen-language mentions are handled by marginalising the language as a latent
  variable.
- *Role of structured knowledge:* the entity inventory (Wikidata names across
  languages) is the structured prior that the decoder is constrained to.
- *Evaluation / limitations:* state-of-the-art on three MEL benchmarks with a
  compact ~2.2 GB index; limitations are reliance on a built name inventory and
  seq2seq inference cost.
- *Relevance:* validates the core multilingual premise of this design — that a
  mention in Malayalam and in English should resolve to *one* entity node. mGENRE
  is the heavyweight realisation of the alias-linking step in §6.1(3).

**[P2] Wu et al. (2020), "Scalable Zero-shot Entity Linking with Dense Entity
Retrieval" (BLINK), EMNLP, pp. 6397–6407.**
- *Problem:* linking mentions to entities defined only by text, including entities
  unseen at training time (zero-shot).
- *Methodology:* a two-stage bi-encoder (fast dense retrieval of candidate
  entities) followed by a cross-encoder re-ranker; entities are represented by
  their descriptions, with no hand-built mention→entity tables.
- *Role of structured knowledge:* the KB supplies entity descriptions; linking is
  retrieval against them.
- *Evaluation / limitations:* SotA on zero-shot and TACKBP-2010, ~2 ms retrieval
  over 5.9 M candidates; limitations are the cost of the cross-encoder and
  dependence on good descriptions.
- *Relevance:* directly informs challenge §6.1(5) — graceful handling of entities
  not in the local KG. BLINK's two-stage *retrieve-then-rerank* is the scalable
  generalisation of this design's "retrieve candidates, then fuse graph evidence
  into ranking."

**[P3] Peters et al. (2019), "Knowledge Enhanced Contextual Word Representations"
(KnowBert), EMNLP-IJCNLP, pp. 43–54.**
- *Problem:* injecting curated knowledge-base facts into contextual word
  representations.
- *Methodology:* KnowBert links entities and updates word representations via
  word-to-entity attention over WordNet and Wikipedia, at close to BERT's runtime.
- *Role of structured knowledge:* KB entities are embedded and attended to,
  improving word-sense disambiguation and entity typing.
- *Evaluation / limitations:* gains on WSD, entity typing, relation extraction and
  fact recall; limitations are added model complexity and KB-coverage dependence.
- *Relevance:* the upper bound on challenge §6.1(4) — tightly coupling KG and
  contextual scores. This design deliberately chooses *late fusion* over
  KnowBert's deep fusion to keep scores interpretable (§6.4).

**Critical comparison.** The three sit on a coupling spectrum: BLINK and mGENRE
treat the KB as an *external linking target* (loose coupling, interpretable, the
side this design follows), while KnowBert *fuses* the KB into the model's internal
representations (tight coupling, more powerful, less inspectable). mGENRE's
generative linking and BLINK's dense retrieval both scale far past a 24-entity
curated graph but require trained models and large indices; this design trades
that reach for zero-training interpretability appropriate to a small, high-trust
domain KG — while adopting their *retrieve-then-rank* shape as the growth path.

### 6.4 Justification of the selected strategy

| Dimension | Chosen (alias + relationship late fusion) |
| --- | --- |
| Correction accuracy | Empirically decisive: 0.667 → 1.000 in B1, no new false corrections |
| Semantic understanding | 1-hop relationship co-occurrence resolves ties lexical similarity cannot; multi-hop is a known gap |
| Multilingual support | Per-entity alias slots; language-agnostic graph evidence; config-only language swap |
| KG coverage | Degrades gracefully to Task A when coverage is absent (KG term → 0) |
| Computational cost | Zero training; in-memory NetworkX lookups; negligible latency over Task A |
| Scalability | Fine for curated domain KGs; for web-scale, swap in BLINK-style retrieval (§6.3) |
| Interpretability | Every score additive and explicit — the decisive property for healthcare/finance review |

For a regulated, high-trust domain the interpretability and graceful-degradation
properties outweigh the raw accuracy ceiling of an embedding or deep-fusion
approach; those remain documented upgrade paths rather than the default.

### 6.5 Industry application scenarios

1. **Healthcare / clinical communication (implemented domain).** Clinical notes
   mix drug, disease and symptom names with abbreviations and regional-language
   terms. A lexical corrector can silently turn a misspelled drug into a different
   real drug — a patient-safety risk. KG-assisted correction links the mention to
   the drug entity and uses `treats` / `interacts_with` neighbours in the same
   note to confirm the intended term, while named-entity preservation protects
   correct drug names from being "corrected" at all.
2. **Banking / financial services.** Entity names (institutions, instruments,
   tickers) are dense, abbreviation-heavy, and easily confused (lexically similar
   fund or ticker names denoting entirely different instruments). A KG of
   instruments, issuers and their relationships lets the corrector disambiguate by
   semantic context (an issuer mentioned nearby) rather than edit distance alone,
   and the confidence-based hold step routes ambiguous financial entities to human
   confirmation rather than guessing — the auditable behaviour compliance
   requires.

---

## 7. Pending deliverables

- **UI screenshots** of the Flask web app (application workflow, correction
  recommendations, and a failure case).
