# Text-sample representativeness and drift analysis

Master's thesis project: **Методи аналізу репрезентативності текстових вибірок у багатовимірних векторних просторах** (*Methods for analyzing the representativeness of text samples in high-dimensional vector spaces*).

This repository studies how representative a curated text sample is of a target query distribution. The current prototype uses CRAG as a curated QA/gold set and Chatbot Arena queries as a tracing-data proxy. It compares lexical and semantic embedding spaces, measures drift and coverage, identifies underrepresented regions, and explores candidate-selection methods for adapting an evaluation set.

## Repository structure

```text
.
├── data/
│   ├── raw/                     # original datasets; not committed
│   ├── interim/                 # intermediate transformations; not committed
│   ├── processed/               # embeddings and generated reports; not committed
│   └── README.md                # data provenance and handling notes
├── docs/                        # thesis notes, pipeline specification, presentation
├── notebooks/
│   ├── analysis/                # drift reports and analysis notebooks
│   ├── exploration/             # dataset investigation
│   └── visualization/           # UMAP and embedding visualizations
├── src/
│   ├── data_processing/         # acquisition, preprocessing, embedding scripts
│   ├── drift/                   # drift, coverage, gap, and selection methods
│   └── eval/                    # RAG evaluation code
├── tests/                       # checks for analysis methods
├── requirements.txt
└── README.md
```

`src/` contains executable Python scripts and reusable method code. Research notebooks live under `notebooks/` and are exploratory/reporting artifacts, not application modules. The scripts retain their current paths so existing commands and notebook references remain usable.

## Setup

Use Python 3.10 or newer. Install the project and the optional dependency groups needed for your work:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[processing,notebooks,annotation,test]"
```

`requirements.txt` is retained as a historical environment export; it includes platform-specific package URLs and is not the recommended cross-platform install method. The optional groups can be installed separately—for example, `python -m pip install -e ".[test]"` for the base analysis dependencies plus tests.

Copy `.env.example` to `.env` and add only the credentials required for the stages you intend to run. Never commit `.env` or API keys.

## Data and reproducibility

Raw data and generated/intermediate files are intentionally excluded from Git. See [`data/README.md`](data/README.md) for expected inputs, provenance, and regeneration guidance. The CRAG data dump may need to be obtained separately. Generated JSON and embeddings are written under `data/processed/` by existing scripts; several scripts currently use machine-specific paths in `src/data_processing/constants.py` or local defaults, so review those paths before running on a different machine.

Keep experiment metadata with any reported result: source dataset/version, preprocessing, embedding model, method parameters, random seed, and date. Do not treat exploratory UMAP plots as quantitative evidence on their own.

## Current workflow

Run commands from the repository root. These paths reflect the scripts that currently exist; some stages require input data from the previous stage.

```bash
# Acquire Chatbot Arena data
python src/data_processing/tracing_data_processing/download_chatbot_arena_dataset.py

# Preprocess queries and labels
python src/data_processing/gold_set_processing/sample_chatbot_arena.py
python src/data_processing/gold_set_processing/filter_english_only.py
python src/data_processing/gold_set_processing/split_open_subcategories.py
python src/data_processing/gold_set_processing/predict_chatbot_arena_subclass.py

# Generate embeddings (the OpenAI embedding stage needs its configured API credentials)
python src/data_processing/generate_embeddings/generate_tfidf_embeddings.py
python src/data_processing/generate_embeddings/generate_open_ai_embeddings.py

# Drift analysis and candidate selection
python src/drift/measure_drift.py
python src/drift/find_gaps.py --k 60 --top 25
python src/drift/sample_candidates.py --budget 500
python src/drift/draft_gold.py --no-llm
python src/drift/adversarial_validation.py
```

Additional research methods are in `src/drift/mmd.py`, `coverage.py`, `greedy_select.py`, and `compare_selection.py`. The annotation UI is under `src/drift/annotation_ui/`; RAG evaluation code is under `src/eval/`. These optional components may have their own dependencies and input/configuration requirements.

Useful notebooks:

- [`notebooks/analysis/drift_report.ipynb`](notebooks/analysis/drift_report.ipynb)
- [`notebooks/exploration/`](notebooks/exploration/)
- [`notebooks/visualization/`](notebooks/visualization/)

## Tests

The repository currently includes a drift-method smoke-check script in `tests/` (not a pytest assertion suite yet). Run it from the repository root after installing the project:

```bash
python tests/test_drift_modules.py
```

## Research interpretation

Adversarial validation trains a classifier to distinguish gold-set embeddings from tracing-data embeddings. An AUC near 0.5 indicates that the samples are difficult to distinguish with that classifier and representation; it does not by itself prove representativeness or benchmark quality. Interpret it with coverage, drift metrics, uncertainty estimates, and a leakage-controlled evaluation protocol.

Historical adversarial-validation results reported AUC 0.997 for CRAG vs. Chatbot Arena and 0.955 for CRAG plus 434 adapted drafts, but the latter included draft source queries in tracing. A post-hoc comparison that excludes exact source queries reports AUC 0.986. These values are protocol-specific, do not establish answer quality, and should be cited with the leakage caveat and input snapshot.
