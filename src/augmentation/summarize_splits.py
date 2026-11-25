"""Aggregate augmentation runs across fixed candidate/control split seeds.

Creates a JSON summary of between-split variability; this is not a population
confidence interval because only four deterministic splits are used.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUTS = [
    ROOT / "report/augmentation_class_gap_corrected_v3/results.json",
    ROOT / "report/augmentation_class_gap_split44_v1/results.json",
    ROOT / "report/augmentation_class_gap_split45_v1/results.json",
    ROOT / "report/augmentation_class_gap_split46_v1/results.json",
]
DEFAULT_OUTPUT = ROOT / "report/augmentation_class_gap_split_summary_v1.json"
METHODS = ["combined_J", "mmd_only", "coverage_only", "random_pool", "random_eligible"]


def summarize(paths: list[Path]) -> dict:
    runs = [(path, json.loads(path.read_text(encoding="utf-8"))) for path in paths]
    ref = runs[0][1]
    fixed_meta_keys = ["n_crag", "n_analysis", "requested_n_embed", "control_n",
                       "candidate_n_after_dedup", "embedding_model", "gap_rule_version"]
    for path, data in runs[1:]:
        for key in fixed_meta_keys:
            if data["meta"].get(key) != ref["meta"].get(key):
                raise ValueError(f"Inconsistent metadata {key!r} in {path}")
    budgets = sorted(set.intersection(*[
        {row["actual_budget"] for row in data["budgets"]} for _, data in runs
    ]))
    summary = {
        "schema_version": 1,
        "method": "descriptive summary over fixed random split seeds",
        "n_splits": len(runs),
        "split_seeds": [data["meta"].get("split_seed") or
                         json.loads((ROOT / data["meta"]["split_registry"]).read_text(encoding="utf-8")).get("dedup_control_candidate_seed")
                         for _, data in runs],
        "source_files": [str(path.relative_to(ROOT)) for path, _ in runs],
        "caveat": "Between-split SD/range over four fixed seeds is descriptive, not a population confidence interval. Within-run random baselines use 30 Monte Carlo draws.",
        "meta": {key: ref["meta"].get(key) for key in fixed_meta_keys},
        "budgets": [],
    }
    for budget in budgets:
        per_method = {}
        for method in METHODS + ["CRAG_only"]:
            mmd_values, coverage_values = [], []
            paired_mmd, paired_coverage = [], []
            for _, data in runs:
                group = next(row for row in data["budgets"] if row["actual_budget"] == budget)
                result = group["baseline"] if method == "CRAG_only" else group["strategies"][method]
                mmd = result["mmd2_biased"]
                mmd_values.append(float(mmd["mean"]) if isinstance(mmd, dict) else float(mmd))
                curve = result["coverage_curve"]
                index = curve["eps"].index(1.2)
                coverage_values.append(float(curve["fraction_mean"][index]
                                             if "fraction_mean" in curve else curve["fraction"][index]))
                if method in {"combined_J", "mmd_only", "coverage_only"}:
                    delta = group["paired_vs_random_pool"][method]
                    # The selected methods are compared against both random
                    # baselines; summarize the original full-pool random too.
                    delta = delta["random_pool"]
                    paired_mmd.append(delta["mmd2_biased"]["mean_delta_method_minus_random"])
                    paired_coverage.append(delta["coverage_eps_1_2"]["mean_delta_method_minus_random"])
            per_method[method] = {
                "mmd2_mean_across_splits": float(np.mean(mmd_values)),
                "mmd2_sd_across_splits": float(np.std(mmd_values, ddof=1)) if len(mmd_values) > 1 else 0.0,
                "mmd2_min": float(np.min(mmd_values)), "mmd2_max": float(np.max(mmd_values)),
                "coverage_1_2_mean_across_splits": float(np.mean(coverage_values)),
                "coverage_1_2_sd_across_splits": float(np.std(coverage_values, ddof=1)) if len(coverage_values) > 1 else 0.0,
                "coverage_1_2_min": float(np.min(coverage_values)), "coverage_1_2_max": float(np.max(coverage_values)),
            }
            if paired_mmd:
                per_method[method]["paired_mmd_delta_mean_across_splits"] = float(np.mean(paired_mmd))
                per_method[method]["paired_mmd_delta_min"] = float(np.min(paired_mmd))
                per_method[method]["paired_mmd_delta_max"] = float(np.max(paired_mmd))
                per_method[method]["paired_coverage_delta_mean_across_splits"] = float(np.mean(paired_coverage))
                per_method[method]["paired_coverage_delta_min"] = float(np.min(paired_coverage))
                per_method[method]["paired_coverage_delta_max"] = float(np.max(paired_coverage))
        summary["budgets"].append({"budget": budget, "methods": per_method})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, nargs="+", default=DEFAULT_INPUTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output}")
    result = summarize(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved {args.output} across {result['n_splits']} splits")
    for group in result["budgets"]:
        b = group["budget"]
        print(f"b={b}: " + ", ".join(
            f"{method} C@1.2={stats['coverage_1_2_mean_across_splits']:.3f}"
            f"±{stats['coverage_1_2_sd_across_splits']:.3f}"
            for method, stats in group["methods"].items()
        ))


if __name__ == "__main__":
    main()
