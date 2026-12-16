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

## 6. Pending deliverables

- **Task B2 design** — architecture, 3 scholarly papers, workflow diagram, 2
  industry scenarios. (Session 4's KG-QA / GraphRAG reference list is a starting
  point for the papers.)
- **Workflow diagram** of the end-to-end pipeline.
- **UI screenshots** of the Flask web app.
