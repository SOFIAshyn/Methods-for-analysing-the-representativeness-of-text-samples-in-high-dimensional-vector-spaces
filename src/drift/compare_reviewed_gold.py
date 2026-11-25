"""Exploratory comparison: CRAG vs CRAG + LLM-approved additions.

Because approved candidates were sampled from the Chatbot Arena tracing data,
this script removes their source queries from the target before scoring. The
remaining target is not a pristine independent test: upstream gap discovery and
candidate selection used this tracing snapshot. Results must be reported as a
post-hoc, non-overlap exploratory comparison, not an independent confirmation.

Run from repository root:
    python src/drift/compare_reviewed_gold.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
DEFAULTS = {
    "crag": PROCESSED / "crag_domain_open_ai_embeddings_subclass.json",
    "reviewed": PROCESSED / "gold_crag_reviewed_v1.json",
    "manifest": PROCESSED / "gold_crag_reviewed_v1_manifest.json",
    "drafts": PROCESSED / "adapted_gold_drafts.json",
    "decisions": PROCESSED / "adapted_gold_llm_judged.json",
    "tracing": PROCESSED / "chatbot_arena_open_ai_embeddings_sample3000_subclass_en.json",
    "output": PROCESSED / "reviewed_gold_exploratory_comparison_v1.json",
}
EMB_COL = "open_ai_embeddings"
SEED = 42
EPSILONS = [0.6, 0.8, 1.0, 1.1, 1.2, 1.3, 1.4]


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _norm_text(value: str) -> str:
    return " ".join(value.casefold().split())


def _vectors(rows: list[dict], label: str) -> np.ndarray:
    if not rows:
        raise ValueError(f"Empty dataset: {label}")
    vectors = np.asarray([row[EMB_COL] for row in rows], dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all():
        raise ValueError(f"Invalid embedding matrix: {label}")
    if len({v.shape[0] for v in vectors}) != 1:
        raise ValueError(f"Inconsistent embedding dimension: {label}")
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms <= 1e-12):
        raise ValueError(f"Zero vector found: {label}")
    return vectors / norms[:, None]


def _unique_tracing(rows: list[dict]) -> tuple[list[dict], int]:
    unique: dict[str, dict] = {}
    for row in rows:
        query = row.get("query")
        if not isinstance(query, str) or not query.strip():
            continue
        unique.setdefault(_norm_text(query), row)
    return list(unique.values()), len(rows) - len(unique)


def _mmd2_biased(A: np.ndarray, B: np.ndarray, sigma: float) -> float:
    def kernel(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        sq = np.maximum(2.0 - 2.0 * (X @ Y.T), 0.0)
        return np.exp(-sq / (2.0 * sigma * sigma))
    return float(kernel(A, A).mean() + kernel(B, B).mean() - 2.0 * kernel(A, B).mean())


def _median_sigma(*arrays: np.ndarray, seed: int = SEED, max_samples: int = 1200) -> float:
    pool = np.vstack(arrays)
    rng = np.random.default_rng(seed)
    if len(pool) > max_samples:
        pool = pool[rng.choice(len(pool), size=max_samples, replace=False)]
    sq = np.maximum(2.0 - 2.0 * (pool @ pool.T), 0.0)
    upper = sq[np.triu_indices(len(pool), k=1)]
    median = float(np.median(upper))
    return max(float(np.sqrt(median / 2.0)), 1e-6)


def _coverage(A: np.ndarray, target: np.ndarray) -> dict:
    nearest_sq = np.maximum(2.0 - 2.0 * (target @ A.T), 0.0).min(axis=1)
    nearest = np.sqrt(nearest_sq)
    return {
        "mean_nearest_distance": float(nearest.mean()),
        "p95_nearest_distance": float(np.quantile(nearest, 0.95)),
        "coverage": {str(eps): float(np.mean(nearest <= eps)) for eps in EPSILONS},
    }


def _adversarial_auc(gold: np.ndarray, tracing: np.ndarray) -> dict:
    X = np.vstack([gold, tracing]).astype(np.float32)
    y = np.asarray([0] * len(gold) + [1] * len(tracing), dtype=np.int8)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    model = LogisticRegression(max_iter=2000, class_weight="balanced")
    scores = cross_val_score(model, X, y, cv=cv, scoring="roc_auc", n_jobs=1)
    return {
        "fold_auc": [float(x) for x in scores],
        "mean_auc": float(scores.mean()),
        "std_auc": float(scores.std(ddof=1)),
    }


def compare(
    crag_rows: list[dict], reviewed_rows: list[dict], tracing_rows: list[dict],
    manifest: dict, drafts: list[dict], decisions: list[dict],
) -> dict:
    if not manifest.get("provisional_llm_judge_approvals"):
        raise ValueError("Manifest does not mark this set as provisional LLM-judge output")
    approved_ids = manifest.get("approved_ids", [])
    if len(approved_ids) != manifest.get("n_approved_drafts"):
        raise ValueError("Manifest approved IDs/count are inconsistent")
    approved_judgments = {
        row.get("id"): row for row in decisions if row.get("verdict") == "approve"
    }
    draft_by_id = {row.get("id"): row for row in drafts}
    if not set(approved_ids) <= set(approved_judgments) or not set(approved_ids) <= set(draft_by_id):
        raise ValueError("Approved IDs do not match the saved judge decisions/draft file")
    if len(reviewed_rows) != len(crag_rows) + len(approved_ids):
        raise ValueError("Reviewed gold row count does not match CRAG + manifest additions")

    excluded_source_queries = {
        _norm_text(draft_by_id[item_id].get("query_original", ""))
        for item_id in approved_ids
        if draft_by_id[item_id].get("query_original")
    }
    tracing_unique, duplicate_count = _unique_tracing(tracing_rows)
    overlap_queries = {_norm_text(row["query"]) for row in tracing_unique} & excluded_source_queries
    target_rows = [row for row in tracing_unique if _norm_text(row["query"]) not in excluded_source_queries]
    if len(target_rows) < 100:
        raise ValueError(f"Post-exclusion tracing target is too small: n={len(target_rows)}")

    G = _vectors(crag_rows, "CRAG")
    A = _vectors(reviewed_rows, "reviewed CRAG")
    T = _vectors(target_rows, "non-overlap tracing target")
    if G.shape[1] != A.shape[1] or G.shape[1] != T.shape[1]:
        raise ValueError("Embedding dimensions differ across evaluated sets")
    if len(A) <= len(G):
        raise ValueError("Reviewed set must contain additions beyond CRAG")
    S = A[len(G):]
    sigma = _median_sigma(G, A, T)

    base_auc = _adversarial_auc(G, T)
    adapted_auc = _adversarial_auc(A, T)
    target_meta = {
        "input_tracing_rows": len(tracing_rows),
        "deduplicated_tracing_rows": len(tracing_unique),
        "duplicate_text_rows_removed": duplicate_count,
        "approved_source_queries_found_and_removed": len(overlap_queries),
        "post_exclusion_target_n": len(target_rows),
        "candidates_with_original_query_missing": len(approved_ids) - len(excluded_source_queries),
        "independent_holdout": False,
    }
    return {
        "schema_version": 1,
        "status": "exploratory_posthoc_nonoverlap_not_independent_test",
        "caveat": (
            "Approved source queries are excluded from scoring, but gap discovery and candidate selection "
            "used this same tracing snapshot. This post-hoc comparison is not an independent holdout test. "
            "LLM approvals do not establish factual correctness or source support."
        ),
        "counts": {
            "crag": len(G), "approved_additions": len(S), "reviewed_gold": len(A),
            "tracing_target": len(T),
        },
        "target_exclusion": target_meta,
        "embedding": {"column": EMB_COL, "dimension": int(G.shape[1]), "normalization": "L2"},
        "metrics": {
            "sigma_median_heuristic": sigma,
            "crag_vs_tracing": {
                "adversarial_logreg_5fold_auc": base_auc,
                "mmd2_biased": _mmd2_biased(G, T, sigma),
                **_coverage(G, T),
            },
            "reviewed_gold_vs_tracing": {
                "adversarial_logreg_5fold_auc": adapted_auc,
                "mmd2_biased": _mmd2_biased(A, T, sigma),
                **_coverage(A, T),
            },
            "approved_additions_vs_tracing": {
                "adversarial_logreg_5fold_auc": _adversarial_auc(S, T),
                "mmd2_biased": _mmd2_biased(S, T, sigma),
                **_coverage(S, T),
            },
        },
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for name, path in DEFAULTS.items():
        parser.add_argument(f"--{name}", type=Path, default=path)
    args = parser.parse_args()
    paths = {name: getattr(args, name) for name in DEFAULTS}
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output}")
    for name, path in paths.items():
        if name != "output" and not path.is_file():
            raise SystemExit(f"Required input not found: {path}")

    result = compare(
        _read_json(args.crag), _read_json(args.reviewed), _read_json(args.tracing),
        _read_json(args.manifest), _read_json(args.drafts), _read_json(args.decisions),
    )
    result["input_sha256"] = {name: _sha256(path) for name, path in paths.items() if name != "output"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "status": result["status"], "counts": result["counts"],
        "target_exclusion": result["target_exclusion"],
        "crag_auc": result["metrics"]["crag_vs_tracing"]["adversarial_logreg_5fold_auc"],
        "reviewed_auc": result["metrics"]["reviewed_gold_vs_tracing"]["adversarial_logreg_5fold_auc"],
        "output": str(args.output),
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
