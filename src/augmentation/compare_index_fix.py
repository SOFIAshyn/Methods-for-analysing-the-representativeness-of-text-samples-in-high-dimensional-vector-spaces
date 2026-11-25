"""Compare archived pre-fix metrics with the corrected evaluation run.

Requires identical split IDs and deterministic selection IDs. Random-pool
metrics are expected to remain unchanged because they use the full candidate
pool in both runs. This is a diagnostic comparison, not a new sampling run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OLD = ROOT / "report" / "augmentation" / "results.json"
DEFAULT_NEW = ROOT / "report" / "augmentation_index_fixed_legacy_gap_v3" / "results.json"
DEFAULT_OUT = ROOT / "report" / "augmentation_index_fix_comparison_v1.json"
METHODS = ["combined_J", "mmd_only", "coverage_only", "random_pool", "random_eligible"]


def _metric(result: dict, metric: str, eps: float = 1.2) -> float:
    if metric == "mmd2_biased":
        value = result[metric]
        return float(value["mean"] if isinstance(value, dict) else value)
    curve = result["coverage_curve"]
    idx = curve["eps"].index(eps)
    values = curve["fraction_mean"] if "fraction_mean" in curve else curve["fraction"]
    return float(values[idx])


def compare(old: dict, new: dict) -> dict:
    old_meta, new_meta = old["meta"], new["meta"]
    same_control = old_meta["control_ids"] == new_meta["control_ids"]
    same_candidates = old_meta["candidate_ids"] == new_meta["candidate_ids"]
    if not same_control or not same_candidates:
        raise ValueError("Cannot isolate evaluator fix: control or eligible candidate IDs differ")
    if old_meta.get("underrepresented_classes") != new_meta.get("underrepresented_classes"):
        raise ValueError("Cannot isolate evaluator fix: legacy gap rule selected different classes")

    rows = []
    old_by_budget = {row["actual_budget"]: row for row in old["budgets"]}
    new_by_budget = {row["actual_budget"]: row for row in new["budgets"]}
    for budget in sorted(set(old_by_budget) & set(new_by_budget)):
        a, b = old_by_budget[budget], new_by_budget[budget]
        for method in METHODS:
            old_result, new_result = a["strategies"][method], b["strategies"][method]
            if method in {"combined_J", "mmd_only", "coverage_only"}:
                ids_match = a["selected"][method]["text_ids"] == b["selected"][method]["text_ids"]
            elif method == "random_pool":
                ids_match = None  # Original artifact saved aggregate draws, not IDs.
            else:
                ids_match = None
            rows.append({
                "budget": budget,
                "method": method,
                "selected_ids_match": ids_match,
                "old_mmd2": _metric(old_result, "mmd2_biased"),
                "corrected_mmd2": _metric(new_result, "mmd2_biased"),
                "delta_mmd2_corrected_minus_old": _metric(new_result, "mmd2_biased") - _metric(old_result, "mmd2_biased"),
                "old_coverage_eps_1_2": _metric(old_result, "coverage_eps_1_2"),
                "corrected_coverage_eps_1_2": _metric(new_result, "coverage_eps_1_2"),
                "delta_coverage_corrected_minus_old": _metric(new_result, "coverage_eps_1_2") - _metric(old_result, "coverage_eps_1_2"),
            })
    return {
        "schema_version": 1,
        "status": "paired_artifact_comparison_same_split_and_candidate_selection",
        "old_results": str(DEFAULT_OLD.relative_to(ROOT)),
        "corrected_results": str(DEFAULT_NEW.relative_to(ROOT)),
        "same_control_ids": same_control,
        "same_eligible_candidate_ids": same_candidates,
        "same_underrepresented_classes": old_meta["underrepresented_classes"],
        "caveat": "This compares archived metrics to corrected metrics on the same saved split. Random baselines are summarized Monte Carlo distributions; their sampled IDs were not archived, so no paired-draw delta is available for those baselines.",
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--old", type=Path, default=DEFAULT_OLD)
    parser.add_argument("--new", type=Path, default=DEFAULT_NEW)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output}")
    result = compare(json.loads(args.old.read_text()), json.loads(args.new.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved index-fix comparison to {args.output}")
    for row in result["rows"]:
        if row["budget"] == 400:
            print(row["method"], "old/new MMD", round(row["old_mmd2"], 5),
                  round(row["corrected_mmd2"], 5), "old/new C@1.2",
                  round(row["old_coverage_eps_1_2"], 4), round(row["corrected_coverage_eps_1_2"], 4))


if __name__ == "__main__":
    main()
