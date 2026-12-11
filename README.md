# Drift-Aware Gold-Set Adaptation for RAG Evaluation

Master's thesis project (2026). Standard RAG evaluation relies on a static gold set of
queries; when the production traffic distribution drifts away from the set the system
was tuned on, metrics stop reflecting real performance. This repository implements a
pipeline that **detects drift between a reference gold set and live query traces, then
adapts (re-selects / augments) the gold set** so evaluation stays representative.

## Repository layout

```
.
├── src/
│   ├── data_processing/   # dataset download, preprocessing, embeddings
│   │   ├── tracing_data_processing/   # Chatbot Arena tracing-data download
│   │   ├── gold_set_processing/       # sampling, English filtering, subcategory splits
│   │   └── generate_embeddings/       # TF-IDF and OpenAI embedding generation
│   ├── drift/             # drift measurement and gold-set selection
│   │   ├── measure_drift.py · mmd.py · coverage.py · find_gaps.py
│   │   ├── adversarial_validation.py  # drift/leakage smoke checks
│   │   ├── sample_candidates.py · greedy_select.py · draft_gold.py
│   │   └── judge_drafts.py · repair_drafts.py · build_reviewed_gold.py
│   ├── augmentation/      # gold-set augmentation experiments
│   │   ├── common_clusters.py · gaps.py · selection.py
│   │   ├── synthetic_gap_experiment.py · compare_index_fix.py
│   │   └── summarize_splits.py · report.py
│   ├── eval/              # RAG evaluation harness
│   └── report/            # figure generation for reports/thesis
├── notebooks/
│   ├── analysis/          # drift report
│   ├── exploration/       # CRAG / Chatbot Arena dataset investigation
│   └── visualization/     # UMAP plots, embedding comparisons
├── tests/                 # unit tests for drift & augmentation modules
├── report/                # experiment summaries and figures (see report/README.md)
├── docs/                  # pipeline docs, reviews, presentation
├── data/                  # raw / interim / processed (not committed; see data/README.md)
├── thesis/                # master's thesis sources, exports and notes (see thesis/README.md)
├── pyproject.toml
└── requirements.txt
```

## Setup

Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Copy `.env.example` to `.env` and fill in the API keys required for your stage.
Never commit `.env` or API keys.

> `requirements.txt` may contain platform-specific pins; prefer `pip install -e ".[test]"` for a cross-platform dev setup.

## Data

Raw and generated/intermediate data are **not committed** — see
[`data/README.md`](data/README.md) for provenance and expected layout
(CRAG and Chatbot Arena JSON under `data/raw/`, embeddings and reports under
`data/processed/`). Machine-specific paths are kept in
`src/data_processing/constants.py`.

Every experiment report records: dataset/version, preprocessing, embedding model,
parameters, seed, and date.

## Usage

**1. Tracing data**

```bash
python -m src.data_processing.tracing_data_processing.download_chatbot_arena_dataset
```

**2. Preprocess and build the gold set**

```bash
python -m src.data_processing.gold_set_processing.sample_chatbot_arena
python -m src.data_processing.gold_set_processing.filter_english_only
python -m src.data_processing.gold_set_processing.split_open_subcategories
python -m src.data_processing.gold_set_processing.predict_chatbot_arena_subclass
```

**3. Generate embeddings** (OpenAI API or TF-IDF)

```bash
python -m src.data_processing.generate_embeddings.generate_open_ai_embeddings
python -m src.data_processing.generate_embeddings.generate_tfidf_embeddings
```

**4. Drift measurement and gold-set adaptation**

```bash
python -m src.drift.measure_drift
python -m src.drift.find_gaps --k 60 --top 25
python -m src.drift.sample_candidates --budget 500
python -m src.drift.draft_gold --no-llm
python -m src.drift.adversarial_validation
```

Supporting modules: `src/drift/mmd.py`, `coverage.py`, `greedy_select.py`,
`compare_selection.py`. Annotation UI in `src/drift/annotation_ui/`;
RAG evaluation in `src/eval/`.

**5. Augmentation experiments**

```bash
python -m src.augmentation.run            # main experiment runner
python -m src.augmentation.summarize_splits
```

## Analysis & notebooks

- [`notebooks/analysis/drift_report.ipynb`](notebooks/analysis/drift_report.ipynb)
- [`notebooks/exploration/`](notebooks/exploration/)
- [`notebooks/visualization/`](notebooks/visualization/)

Experiment summaries live in [`report/`](report/README.md); pipeline description and
reviews in [`docs/`](docs/).

## Tests

```bash
python -m pytest tests/
```

## Thesis

Thesis sources, exported PDFs/DOCX, build pipeline and working notes are organized
under [`thesis/`](thesis/README.md).

## Interpreting results

A high adversarial-validation AUC (e.g. historical 0.997 CRAG vs Chatbot traces;
0.955 within-CRAG splits; 0.986 for the 434-query post-hoc set) indicates the two
query populations are distinguishable — i.e. the gold set is drifting from production
traffic. Treat drift metrics, uncertainty estimates and adapted-gold-set results as
**protocol-specific diagnostics**, not absolute quality claims; all comparisons use a
leakage-controlled protocol (see `src/drift/adversarial_validation.py` and the
experiment notes in `report/`).
