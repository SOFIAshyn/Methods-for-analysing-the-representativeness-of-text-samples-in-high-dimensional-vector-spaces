"""Synthetic known-gap benchmark for candidate selection.

Uses no project data or API calls. Three known semantic regions define the
true target proportions. A shifted candidate pool is used for selection and a
separate target sample for evaluation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from augmentation.evaluation import evaluate_variant
from augmentation.mmd import l2_normalize, median_heuristic
from augmentation.selection import greedy_select_external, select_random_quota

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "report" / "augmentation_synthetic_gap_v1.json"


def _sample_mixture(rng, centers, counts, noise=0.12):
    vectors, labels = [], []
    for label, (center, count) in enumerate(zip(centers, counts)):
        vectors.append(rng.normal(loc=center, scale=noise, size=(count, len(center))))
        labels.extend([str(label)] * count)
    return l2_normalize(np.vstack(vectors)), labels


def run(seed: int = 42, n_repeats: int = 30, budgets=(10, 20, 50)) -> dict:
    dimension = 24
    centers = np.zeros((3, dimension), dtype=np.float64)
    centers[0, :4] = 3.5
    centers[1, 4:8] = 3.5
    centers[2, 8:12] = 3.5
    rng = np.random.default_rng(seed)

    # Deliberately shifted pool: most target mass is in regions under-covered
    # by CRAG, but candidates for those regions are relatively scarce.
    G, _ = _sample_mixture(rng, centers, [600, 30, 30], noise=0.10)
    U_dev, _ = _sample_mixture(rng, centers, [250, 250, 250], noise=0.22)
    T_test, _ = _sample_mixture(rng, centers, [250, 250, 250], noise=0.22)
    P, labels = _sample_mixture(rng, centers, [900, 100, 30], noise=0.22)

    target_shares = {"0": 1 / 3, "1": 1 / 3, "2": 1 / 3}
    available = {c: labels.count(c) for c in target_shares}
    max_budget = min(max(budgets), len(P))
    raw = {c: max_budget * share for c, share in target_shares.items()}
    quota = {c: int(raw[c]) for c in target_shares}
    for c in sorted(target_shares, key=lambda k: (-(raw[k] - quota[k]), k))[:max_budget - sum(quota.values())]:
        quota[c] += 1
    quota = {c: min(value, available[c]) for c, value in quota.items()}
    while sum(quota.values()) < max_budget:
        room = [c for c in target_shares if quota[c] < available[c]]
        if not room:
            break
        c = max(room, key=lambda k: (target_shares[k] - quota[k] / max_budget, k))
        quota[c] += 1

    sigma = median_heuristic(G, U_dev)
    # Substantive thresholds for the compact synthetic clusters; epsilon 1.2
    # would saturate coverage and hide differences between strategies.
    epsilons = [0.10, 0.15, 0.20, 0.30, 0.50]
    greedy = {
        method: greedy_select_external(
            G, U_dev, P, labels, quota, max_budget,
            lam=(0.0 if method == "mmd_only" else 1e6 if method == "coverage_only" else 1.0),
            sigma=sigma,
        )
        for method in ("combined_J", "mmd_only", "coverage_only")
    }
    out = {
        "schema_version": 1,
        "experiment": "synthetic_known_gap_shifted_candidate_pool",
        "seed": seed,
        "n_repeats": n_repeats,
        "dimension": dimension,
        "counts": {"gold": len(G), "development_target": len(U_dev),
                   "heldout_target": len(T_test), "candidate_pool": len(P)},
        "true_target_class_shares": target_shares,
        "gold_class_counts": {"0": 600, "1": 30, "2": 30},
        "candidate_pool_class_counts": available,
        "candidate_pool_shares": {c: n / len(P) for c, n in available.items()},
        "sigma": float(sigma),
        "epsilons": epsilons,
        "budgets": [],
    }
    for budget in budgets:
        if budget > max_budget:
            continue
        strategies = {}
        selected_by_method = {}
        for name, result in greedy.items():
            ids = result["indices"][:budget]
            selected_by_method[name] = ids
            strategies[name] = evaluate_variant(G, P[np.asarray(ids, dtype=int)], T_test,
                                                 sigma, epsilons)
        random_runs = {"random_target_quota": [], "random_pool_quota": []}
        for repeat in range(n_repeats):
            for method in random_runs:
                quotas = quota if method == "random_target_quota" else available
                draw = select_random_quota(labels, quotas, budget, "random_eligible",
                                           seed=seed + 1009 * repeat + 9176 * budget + (method == "random_pool_quota"))
                ids = draw["indices"]
                random_runs[method].append(evaluate_variant(
                    G, P[np.asarray(ids, dtype=int)], T_test, sigma, epsilons,
                ))
        for method, rows in random_runs.items():
            ci = epsilons.index(0.15)
            strategies[method] = {
                "mmd2_biased_mean": float(np.mean([row["mmd2_biased"] for row in rows])),
                "mmd2_biased_sd": float(np.std([row["mmd2_biased"] for row in rows], ddof=1)),
                "coverage_eps_0_15_mean": float(np.mean([row["coverage_curve"]["fraction"][ci] for row in rows])),
                "coverage_eps_0_15_sd": float(np.std([row["coverage_curve"]["fraction"][ci] for row in rows], ddof=1)),
            }
        paired = {}
        ci = epsilons.index(0.15)
        for name, ids in selected_by_method.items():
            selected = strategies[name]
            for baseline in ("random_pool_quota", "random_target_quota"):
                random_rows = random_runs[baseline]
                dm = np.asarray([selected["mmd2_biased"] - row["mmd2_biased"] for row in random_rows])
                dc = np.asarray([selected["coverage_curve"]["fraction"][ci] - row["coverage_curve"]["fraction"][ci]
                                 for row in random_rows])
                paired[f"{name}_vs_{baseline}"] = {
                    "mmd_delta_mean_method_minus_random": float(dm.mean()),
                    "mmd_delta_p025": float(np.quantile(dm, .025)),
                    "mmd_delta_p975": float(np.quantile(dm, .975)),
                    "coverage_eps_0_15_delta_mean_method_minus_random": float(dc.mean()),
                    "coverage_eps_0_15_delta_p025": float(np.quantile(dc, .025)),
                    "coverage_eps_0_15_delta_p975": float(np.quantile(dc, .975)),
                }
        out["budgets"].append({"budget": budget, "strategies": strategies,
                               "paired_vs_random": paired})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--budgets", type=int, nargs="+", default=[10, 20, 50])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite existing output: {args.output}")
    result = run(args.seed, args.repeats, tuple(args.budgets))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved synthetic known-gap report: {args.output}")
    for group in result["budgets"]:
        print("budget", group["budget"])
        for name, value in group["strategies"].items():
            mmd = value.get("mmd2_biased", value.get("mmd2_biased_mean"))
            coverage = (value["coverage_curve"]["fraction"][result["epsilons"].index(0.15)]
                        if "coverage_curve" in value else value["coverage_eps_0_15_mean"])
            print(f"  {name}: MMD²={mmd:.5f}; Cε(0.15)={coverage:.3f}")


if __name__ == "__main__":
    main()
