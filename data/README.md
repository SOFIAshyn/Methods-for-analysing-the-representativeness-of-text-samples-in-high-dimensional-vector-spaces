# Data directory

This directory holds research inputs and generated outputs. Git ignores the contents of `raw/`, `interim/`, and `processed/` by default; this keeps large, licensed, private, or reproducible artifacts out of source history.

## Directory roles

- `raw/`: source snapshots, kept unchanged where possible.
- `interim/`: cleaned, filtered, or transformed data between pipeline stages.
- `processed/`: analysis-ready tables, embeddings, reports, and selection outputs.

Create the three directories locally as needed. Do not commit data unless its license, privacy status, size, and thesis reproducibility requirements have been checked. Prefer documenting a stable public source, version/date, checksum, acquisition steps, and preprocessing configuration here over committing a large copy.

## Current inputs and outputs

The current prototype expects CRAG QA data and Chatbot Arena query data. Existing scripts produce query JSON, TF-IDF/OpenAI embeddings, drift and coverage reports, gap clusters, candidate selections, and draft/adapted gold-set files under `processed/`. The exact filenames are referenced in the scripts and in [`../docs/drift_aware_gold_set_pipeline.md`](../docs/drift_aware_gold_set_pipeline.md).

Before running a pipeline stage, check its input paths and configuration. Some older scripts still use absolute paths tied to the original development machine; update those locally or in a reviewed code change before expecting the pipeline to run elsewhere. Never put API keys in data files or notebooks.
