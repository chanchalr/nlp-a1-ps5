# Intelligent Spell Checker with Knowledge Graph-Assisted Multilingual Correction

NLP Applications – Assignment 1, Problem Statement 5.

- **Task A** – web-based intelligent spell checker (Flask + HTML/JS) that detects
  non-word and real-word errors, generates candidates (edit distance + phonetic +
  dictionary), ranks them by lexical + contextual relevance, protects proper
  nouns / domain terms, and retains the original when evidence is weak.
- **Task B** – a domain knowledge graph (healthcare) that boosts correction for
  multilingual terms and named entities. Default second language: **Malayalam**.

## Project layout

| Path | What it holds |
| --- | --- |
| `app.py` | Flask entry point (`/`, `/api/check`) |
| `config.py` | App config + **`ACTIVE_LANGUAGES`** (swap the second language here) |
| `spellchecker/` | Task A engine: candidates, context, ranking, protection |
| `languages/` | Pluggable language configs + registry |
| `kg/` | Task B knowledge graph + ranking enhancer |
| `frontend/` | HTML/JS/CSS UI |
| `evaluation/` | Datasets, metrics, baseline-vs-proposed and Strategy 1-vs-2 runners |
| `scripts/` | Model download/cache for the virtual lab |
| `report/` | Technical report, workflow diagram, screenshots |

## Changing the second language

Edit `ACTIVE_LANGUAGES` in `config.py`:

```python
ACTIVE_LANGUAGES = ["ml"]        # Malayalam (default)
ACTIVE_LANGUAGES = ["hi"]        # Hindi
ACTIVE_LANGUAGES = ["ml", "hi"]  # both
```

A language must be registered in `languages/registry.py` and have alias entries
in `kg/data/healthcare_kg.json`. No engine code changes are needed.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python scripts/download_models.py   # cache models for offline/lab use
```

## Run

```bash
python app.py
# open http://127.0.0.1:5000
```

## Evaluate

```bash
python evaluation/run_task_a_eval.py     # baseline vs proposed (Task A4)
python evaluation/run_task_b_eval.py     # Strategy 1 vs 2 (Task B1)
python evaluation/run_perturbation.py    # KG perturbation experiment (Task B1)
```
