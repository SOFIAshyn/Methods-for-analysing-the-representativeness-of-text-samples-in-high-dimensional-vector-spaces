# Annotation UI

Stage 8 of the drift-aware gold set pipeline.

## Setup

```bash
python3 -m pip install --user streamlit
```

## Run

```bash
streamlit run src/drift/annotation_ui/app.py
```

## Inputs / outputs

| Path | Role |
|------|------|
| `data/processed/adapted_gold_drafts.json` | Input — produced by `src/drift/draft_gold.py` |
| `data/processed/adapted_gold_validated.json` | Output — one decision per `id`; last write wins |

Each decision carries: `verdict`, the five quality-gate flags, the (possibly edited) fields, and the annotator id.

## LLM-as-judge triage and separate benchmark version

Run a no-cost dry-run first. It reports a rough conservative estimate and
makes no API requests:

```bash
python src/drift/judge_drafts.py
```

To judge a small pilot, explicitly set a spend cap. The estimate is not a hard
provider billing cap; the script refuses before starting if its estimate is
above the supplied cap, resumes saved items, and checkpoints after each call:

```bash
python src/drift/judge_drafts.py --run --limit 10 --max-cost-usd 2.00
```

For the full eligible draft set, inspect the estimate first, then set your own
cap (the estimate for the current 433 unique IDs is printed by the dry-run):

```bash
python src/drift/judge_drafts.py --run --max-cost-usd <your-approved-cap>
```

The judge's `approve` is provisional: it cannot verify answer facts or source
support because it does not open URLs. The saved file is distinct from human
annotations. To build a separate provisional CRAG + LLM-approved-drafts set:

```bash
python src/drift/build_reviewed_gold.py --allow-llm-approvals
```

The builder includes only `approve` decisions with all five gates checked and
judge confidence >= 4, and requires the approved query to match its cached
embedding. It writes `gold_crag_reviewed_v1.json` plus a manifest. Existing
CRAG, drafts, annotations, and outputs are never overwritten; if that output
already exists, choose new `--output` and `--manifest` paths. The original
CRAG remains unchanged. Treat this version as provisional, not human-validated.

## Inter-annotator agreement

Run two annotators against the same drafts (each in a separate validated file via a CLI flag), then compute Cohen's κ offline — see the `## 8` section of `docs/drift_aware_gold_set_pipeline.md`.
