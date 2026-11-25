"""End-to-end, holdout-isolated reserve-based CRAG augmentation experiment."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from drift.mmd import l2_normalize, median_heuristic
from augmentation.data import (DEFAULT_INTERIM, EMB_COL, SEED, load_crag, load_reserve,
                               reserve_sample, deduplicate_embedded_pool)
from augmentation.embedding import MODEL, embed_records, validate_cache_compatibility
from augmentation.evaluation import evaluate_all, HoldoutEvaluator
from augmentation.gaps import (allocate_quotas, crag_loo_distance_threshold,
                               crag_class_loo_distance_thresholds, detect_underrepresented)
from augmentation.selection import select_by_strategy

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "report" / "augmentation_corrected_v1"
CACHE = DEFAULT_INTERIM / "reserve_embeddings.npz"


def _load_json(path: Path):
    return json.loads(path.read_text())


def _write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def run(args):
    global OUT
    OUT = Path(args.output_dir)
    if OUT.exists() and any(OUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty experiment output directory: {OUT}")
    interim = Path(args.interim)
    # 1. Candidate universe: unique raw first-user texts, excluding the prior
    # analytical sample and CRAG. Stratify by the raw source language field,
    # then apply the exact same English text rule used in the earlier pipeline.
    reserve, registry = load_reserve(interim)
    if args.n_embed > len(reserve):
        print(f"Requested n_embed={args.n_embed} but eligible reserve={len(reserve)}; cap to reserve.")
    sampled = reserve_sample(reserve, args.n_embed, args.seed)
    embed_registry_path = interim / "embedding_reserve_registry.json"
    if not embed_registry_path.exists():
        raise RuntimeError(f"Run src/augmentation/embed_reserve.py first; missing {embed_registry_path}")
    embed_registry = _load_json(embed_registry_path)
    if embed_registry.get("embedding_model") != MODEL or set(embed_registry.get("sample_text_ids", [])) != {r["text_id"] for r in sampled}:
        raise RuntimeError("Current reserve sample/embedding model differs from the saved embedding cache registry.")
    if len(sampled) <= args.control:
        raise RuntimeError(f"Sampled reserve ({len(sampled)}) must exceed control size ({args.control})")
    embedded_input = sampled
    print(f"eligible unique reserve={len(reserve)} | sampled for embeddings={len(embedded_input)}")
    registry.update({"n_embed_requested": args.n_embed, "n_embed_actual": len(embedded_input),
                     "sampled_text_ids": [r["text_id"] for r in embedded_input],
                     "sampled_records": [{"text_id": r["text_id"], "question_ids": r["question_ids"],
                                          "raw_language": r["raw_language"]} for r in embedded_input]})

    # 2. Verify the saved compatibility check, then load the already-computed
    # cache. This path makes no API requests and fails if IDs/model/dimensions differ.
    crag_rows = _load_json(ROOT / "data/processed/crag_domain_open_ai_embeddings_subclass.json")
    analysis_rows = _load_json(ROOT / "data/processed/chatbot_arena_open_ai_embeddings_sample3000_subclass_en.json")
    cache_status = validate_cache_compatibility(
        CACHE, embedded_input, check_path=interim / "embedding_model_check.json")
    embedded = embed_records(embedded_input, CACHE, model=MODEL, cache_verified=True)
    # 3. Fit the gap rule from G+U only; this rule is frozen before reserve
    # labels and never uses any new-reserve/control information.
    G_raw, _, _ = load_crag()
    U_raw = np.vstack([np.asarray(r[EMB_COL], dtype=np.float32) for r in analysis_rows])
    G = l2_normalize(G_raw); U = l2_normalize(U_raw)
    crag_texts_norm = {" ".join(r["query"].casefold().split()) for r in crag_rows}
    crag_labeled = [{"class": str(row.get("class", "open")), EMB_COL: row[EMB_COL]} for row in crag_rows]
    analysis_labeled = [{**row, EMB_COL: row[EMB_COL]} for row in analysis_rows]
    loo_thresholds, loo_stats = crag_class_loo_distance_thresholds(crag_labeled)
    global_loo_threshold, global_loo_stats = crag_loo_distance_threshold(crag_labeled)
    if args.gap_threshold_mode == "global":
        gap_thresholds = global_loo_threshold
        gap_threshold_metadata = {"mode": "global_legacy", "global_threshold": global_loo_stats}
    else:
        gap_thresholds = loo_thresholds
        gap_threshold_metadata = {"mode": "class_specific", "thresholds": loo_stats}
    # Keep the old comparison's same-class distance calculation while swapping
    # only its global threshold, so the controlled ablation isolates thresholding.
    geometry_scope = "same_class"
    gaps = detect_underrepresented(crag_labeled, analysis_labeled, gap_thresholds,
                                   geometry_scope=geometry_scope)
    if args.gap_threshold_mode == "global":
        # Controlled ablation: preserve the legacy global LOO reference AND
        # legacy all-CRAG neighbor geometry; change neither during index-only fix.
        global_crag_vectors = l2_normalize(np.asarray(
            [row[EMB_COL] for row in crag_labeled], dtype=np.float32))
        n_crag = len(crag_labeled)
        class_to_distances = {}
        for cls in sorted({row["class"] for row in analysis_labeled} - {"uncertain"}):
            user_vectors = l2_normalize(np.asarray(
                [row[EMB_COL] for row in analysis_labeled if row["class"] == cls], dtype=np.float32))
            if len(user_vectors):
                nearest = np.sqrt(np.maximum(2.0 - 2.0 * (user_vectors @ global_crag_vectors.T).max(axis=1), 0.0))
                class_to_distances[cls] = float(nearest.mean())
        for row in gaps["class_results"]:
            if row["class"] in class_to_distances:
                row["mean_analysis_nn_dist"] = class_to_distances[row["class"]]
                row["geometry_scope"] = "all_crag"
                threshold = global_loo_threshold
                row["crag_loo_p90_threshold"] = threshold
                if row.get("status") == "evaluated":
                    geometry_pass = row["mean_analysis_nn_dist"] > threshold
                    row["geometry_rule_pass"] = bool(geometry_pass)
                    row["underrepresented"] = bool(row.get("share_rule_pass") and geometry_pass)
                    row["reason"] = "both_rules_pass" if row["underrepresented"] else "one_or_more_rules_failed"
        gaps["underrepresented_classes"] = [row["class"] for row in gaps["class_results"]
                                               if row.get("underrepresented") is True]
        shares = {row["class"]: max(row.get("share_excess", 0.0), 0.0)
                  for row in gaps["class_results"] if row["class"] in gaps["underrepresented_classes"]}
        total = sum(shares.values())
        gaps["quota_shares"] = {cls: value / total for cls, value in shares.items()} if total else {}
    _write_json(OUT / "tables" / "gap_detection.json", {
        "selected_gap_thresholds": gap_threshold_metadata,
        "global_crag_loo_reference_only": global_loo_stats,
        "class_specific_crag_loo_reference": loo_stats,
        **gaps,
    })

    # 4. Near-dedup the sampled reserve against CRAG and internally before
    # splitting C/P. No analytical U or control geometry sets the duplicate rule.
    embedded_vectors = l2_normalize(np.asarray([r["open_ai_embeddings"] for r in embedded], dtype=np.float32))
    keep_rows, keep_vecs, excluded_near = deduplicate_embedded_pool(
        embedded, embedded_vectors, G, cosine_threshold=args.near_dup_cosine)
    if len(keep_rows) <= args.control:
        raise RuntimeError(f"Only {len(keep_rows)} records after CRAG/reserve dedup, not enough for control={args.control}")
    # Fixed-seed split AFTER de-duplication. The control is never used for
    # classification thresholds, gap detection, quota selection, or tuning.
    split_seed = args.split_seed if args.split_seed is not None else args.seed + 1
    rng = np.random.default_rng(split_seed)
    order = rng.permutation(len(keep_rows))
    keep_rows = [keep_rows[int(i)] for i in order]
    keep_vecs = keep_vecs[order]
    control, candidates = keep_rows[:args.control], keep_rows[args.control:]
    Cx, Px = keep_vecs[:args.control], keep_vecs[args.control:]
    print(f"after G/U dedup: {len(keep_rows)} | control={len(control)} | candidate pool={len(candidates)}")
    registry["dedup_control_candidate_seed"] = split_seed
    registry["excluded_near_duplicates_to_G_or_U"] = excluded_near
    registry["post_global_dedup_n"] = len(keep_rows)
    registry["excluded_before_split_count"] = len(excluded_near)
    registry["control_text_ids"] = [r["text_id"] for r in control]
    registry["candidate_text_ids"] = [r["text_id"] for r in candidates]
    registry["post_split_records"] = [{"text_id": r["text_id"], "question_ids": r["question_ids"],
                                       "role": "control" if i < args.control else "candidate"}
                                      for i, r in enumerate(keep_rows)]
    _write_json(OUT / "provenance" / "split_registry.json", registry)

    # 5. Fit on CRAG only. Labels for C are report-only; C does not influence
    # gap detection, quotas, selection, or parameter choice.
    try:
        from .data import fit_crag_classifier, classify_records
    except ImportError:
        from augmentation.data import fit_crag_classifier, classify_records
    clf, clf_meta = fit_crag_classifier(args.seed)
    control_labeled = classify_records(clf, control, clf_meta["confidence_threshold"])
    candidate_labeled = classify_records(clf, candidates, clf_meta["confidence_threshold"])
    candidate_labeled = [{**r, EMB_COL: Px[i].tolist()} for i, r in enumerate(candidate_labeled)]
    P_all = Px
    all_candidate_ids = [row["text_id"] for row in candidate_labeled]
    if len(set(all_candidate_ids)) != len(all_candidate_ids):
        raise RuntimeError("Duplicate text_id in full candidate pool")
    rows_all = candidate_labeled
    classes_all = [r["class"] for r in rows_all]
    available_all = dict(Counter(classes_all))

    # 6. Targeted candidate pool is restricted to predeclared underrepresented classes.
    if "uncertain" in gaps["underrepresented_classes"]:
        raise RuntimeError("Uncertain is not a thematic class and cannot be a gap quota.")
    eligible_mask = [r["class"] in gaps["underrepresented_classes"] for r in candidate_labeled]
    eligible_rows = [r for r, keep in zip(candidate_labeled, eligible_mask) if keep]
    eligible_vecs = Px[np.asarray(eligible_mask, dtype=bool)]
    eligible_candidate_ids = [row["text_id"] for row in eligible_rows]
    if len(set(eligible_candidate_ids)) != len(eligible_candidate_ids):
        raise RuntimeError("Duplicate text_id in eligible candidate pool")
    if len(eligible_rows) == 0:
        raise RuntimeError("No candidates remain in the detected underrepresented classes.")

    available = dict(Counter(r["class"] for r in eligible_rows))
    max_budget = min(max(args.budgets), sum(available.values()), len(eligible_rows))
    if max_budget < min(args.budgets):
        print(f"Eligible class pool limits maximum budget to {max_budget}.")
    quota = allocate_quotas(gaps, max_budget, available)
    eligible_keep = [i for i, row in enumerate(eligible_rows)
                     if quota.get(row["class"], 0) > 0]
    P_rows = [eligible_rows[i] for i in eligible_keep]
    P = eligible_vecs[eligible_keep]
    classes = [r["class"] for r in P_rows]
    eligible_candidate_ids = [r["text_id"] for r in P_rows]
    if len(P) != len(eligible_candidate_ids):
        raise RuntimeError("Eligible vector/ID pool length mismatch after quota filtering")
    available = dict(Counter(classes))
    quota = allocate_quotas(gaps, max_budget, available)
    if len(P_rows) < max(args.budgets):
        print(f"After class quotas the pool has {len(P_rows)} candidates; budgets will be capped.")
    sigma = median_heuristic(G, U)
    class_reference_eps = [entry["value"] for entry in loo_stats["classes"].values()
                           if entry.get("status") == "evaluated"]
    if args.gap_threshold_mode == "class_specific":
        epsilons = sorted(set([0.6, 0.8, 1.0, 1.1, 1.2, 1.3, 1.4,
                               global_loo_threshold,
                               *[float(value) for value in class_reference_eps]]))
    else:
        epsilons = sorted(set([0.6, 0.8, 1.0, 1.1, 1.2, 1.3, 1.4,
                               global_loo_threshold]))

    # 6. Strategies use P only; random baselines repeat 30 times. Budgets are
    # prefixes for deterministic greedy methods.
    strategy_names = ["combined_J", "mmd_only", "coverage_only", "random_pool", "random_eligible"]
    saturated_budget_excluded = [budget for budget in args.budgets if budget >= len(P)]
    configured_budgets = [budget for budget in args.budgets if budget < len(P)]
    if args.include_saturation_budget and len(P) not in configured_budgets:
        configured_budgets.append(len(P))
    configured_budgets = sorted(set(configured_budgets))
    if not configured_budgets:
        raise ValueError("Every configured budget saturates the eligible pool; choose at least one smaller budget")
    results = {"meta": {
        "seed": args.seed, "split_seed": split_seed,
        "n_crag": int(len(G)), "n_analysis": int(len(U)),
        "selection_pool_indexing_fix": "strategy-local indices evaluated against matching candidate pool IDs",
        "gap_rule_version": args.gap_threshold_mode,
        "gap_geometry_scope": geometry_scope,
        "gap_geometry_legacy_mode": args.gap_threshold_mode == "global",
        "gap_threshold_metadata": gap_threshold_metadata,
        "requested_n_embed": args.n_embed, "actual_n_embed": len(embedded),
        "control_n": len(control), "candidate_n_after_dedup": len(candidates),
        "candidate_n_eligible_classes": len(P), "eligible_class_counts": available,
        "underrepresented_classes": gaps["underrepresented_classes"],
        "insufficient_data_classes": [row["class"] for row in gaps["class_results"]
                                      if row.get("status") == "insufficient_data"],
        "gap_class_results": gaps["class_results"],
        "class_quotas_max_budget": quota, "budgets": configured_budgets,
        "random_runs": args.random_runs, "near_duplicate_cosine_threshold": args.near_dup_cosine,
        "eligible_pool_size": int(len(P)),
        "saturated_budget_excluded": ([] if args.include_saturation_budget else saturated_budget_excluded),
        "saturation_budget_is_not_strategy_comparison": bool(args.include_saturation_budget),
        "embedding_model": MODEL, "embedding_cache_validation": cache_status,
        "classifier": clf_meta, "embedding_sigma": sigma, "epsilons": epsilons,
        "global_crag_loo_p90_reference": global_loo_threshold,
        "class_crag_loo_p90_thresholds": loo_thresholds,
        "control_ids": [r["text_id"] for r in control],
        "candidate_ids": [r["text_id"] for r in P_rows],
        "candidate_classes": classes,
        "candidate_class_confidence": [r["class_confidence"] for r in P_rows],
        "control_class_counts": dict(Counter(r["class"] for r in control_labeled)),
        "excluded_before_split_count": len(excluded_near),
        "excluded_before_split_by_reason": dict(Counter(r["reason"] for r in excluded_near)),
        "split_registry": str((OUT / "provenance" / "split_registry.json").resolve().relative_to(ROOT.resolve())),
    }, "budgets": []}
    # Persist aggregate split/gap metadata before selection, for resumability.
    _write_json(OUT / "results.json", results)

    # Deterministic strategies are prefix-consistent; randomized baselines are
    # repeated independently per budget and reported as mean/std/95% interval.
    max_budget = max(configured_budgets)
    eligible_quota = allocate_quotas(gaps, max_budget, available)
    strategy_full = {
        name: select_by_strategy(G, U, P, classes, eligible_quota,
                                 max_budget, name, sigma)
        for name in ["combined_J", "mmd_only", "coverage_only"]
    }
    eligible_eval = HoldoutEvaluator(
        G, P, Cx, sigma, epsilons, candidate_ids=eligible_candidate_ids,
    )
    full_pool_eval = HoldoutEvaluator(
        G, P_all, Cx, sigma, epsilons, candidate_ids=all_candidate_ids,
    )
    for budget in configured_budgets:
        b = min(budget, max_budget)
        selected_variants = {"CRAG_only": np.empty((0, G.shape[1]), dtype=np.float32)}
        chosen_meta = {}
        for name, full in strategy_full.items():
            ids = full["indices"][:b]
            selected_ids = [eligible_candidate_ids[i] for i in ids]
            selected_variants[name] = P[np.asarray(ids, dtype=int)]
            chosen_meta[name] = {"candidate_indices": ids,
                                 "text_ids": selected_ids,
                                 "classes": [classes[i] for i in ids],
                                 "index_pool": "eligible_candidates"}
        deterministic_eval = {"CRAG_only": full_pool_eval.evaluate_indices([])}
        for name, meta in chosen_meta.items():
            deterministic_eval[name] = eligible_eval.evaluate_indices(
                meta["candidate_indices"], selected_ids=meta["text_ids"])
            if deterministic_eval[name]["selected_ids"] != meta["text_ids"]:
                raise RuntimeError(f"Evaluator selected IDs mismatch for {name}")
        baseline = deterministic_eval.pop("CRAG_only")
        # Add augmentation = 0 as an explicit point to all metric curves/tables.
        deterministic_eval["CRAG_only"] = baseline

        random_results = {"random_pool": [], "random_eligible": []}
        for rep in range(args.random_runs):
            for name in random_results:
                # Independent reproducible repeat per strategy/budget/run.
                run_seed = args.seed + rep * 1009 + b * 9176 + (0 if name == "random_eligible" else 1)
                if name == "random_pool":
                    selection = select_by_strategy(G, U, P_all, classes_all,
                        available_all, b, name, sigma, seed=run_seed)
                    pool_vectors = P_all
                    pool_ids = all_candidate_ids
                    evaluator = full_pool_eval
                else:
                    selection = select_by_strategy(G, U, P, classes,
                        eligible_quota, b, name, sigma, seed=run_seed)
                    pool_vectors = P
                    pool_ids = eligible_candidate_ids
                    evaluator = eligible_eval
                ids = selection["indices"]
                selected_ids = [pool_ids[i] for i in ids]
                metrics = evaluator.evaluate_indices(ids, selected_ids=selected_ids)
                if metrics["selected_ids"] != selected_ids:
                    raise RuntimeError(f"Random evaluator selected IDs mismatch for {name}")
                random_results[name].append(metrics)
        for name, runs in random_results.items():
            summary = {}
            for metric in ["mmd2_biased", "mean_nearest_dist", "mean_nearest_squared_dist", "p95_nearest_dist"]:
                vals = np.asarray([r[metric] for r in runs], dtype=float)
                summary[metric] = {"mean": float(vals.mean()), "std": float(vals.std()),
                                   "p025": float(np.quantile(vals, .025)), "p975": float(np.quantile(vals, .975))}
            fractions = np.asarray([r["coverage_curve"]["fraction"] for r in runs])
            summary["coverage_curve"] = {"eps": epsilons,
                "fraction_mean": fractions.mean(axis=0).tolist(),
                "fraction_std": fractions.std(axis=0).tolist()}
            deterministic_eval[name] = summary
        # Paired Monte-Carlo contrasts against random draws at the same
        # budget/control. Negative delta improves distance/MMD; positive delta
        # improves coverage. This is a draw-variability interval, not a CI over
        # independent candidate/control splits.
        paired_vs_random = {}
        eps_idx = epsilons.index(1.2)
        for name in ["combined_J", "mmd_only", "coverage_only"]:
            selected_metrics = deterministic_eval[name]
            paired_vs_random[name] = {}
            for baseline_name in ["random_eligible", "random_pool"]:
                random_runs_for_pool = random_results[baseline_name]
                baseline_result = {}
                for metric, getter in [
                    ("mmd2_biased", lambda row: row["mmd2_biased"]),
                    ("coverage_eps_1_2", lambda row: row["coverage_curve"]["fraction"][eps_idx]),
                ]:
                    deltas = np.asarray([getter(selected_metrics) - getter(row)
                                         for row in random_runs_for_pool], dtype=float)
                    baseline_result[metric] = {
                        "mean_delta_method_minus_random": float(deltas.mean()),
                        "p025": float(np.quantile(deltas, 0.025)),
                        "p975": float(np.quantile(deltas, 0.975)),
                        "n_random_draws": int(len(deltas)),
                        "interpretation": "Monte Carlo interval across random draws; not a CI across independent dataset splits",
                    }
                paired_vs_random[name][baseline_name] = baseline_result
        results["budgets"].append({"requested_budget": budget, "actual_budget": b,
                                   "baseline": baseline, "strategies": deterministic_eval,
                                   "paired_vs_random_pool": paired_vs_random,
                                   "selected": chosen_meta})
        def fmt_metric(value):
            if isinstance(value, dict):
                return f"{value['mean']:.5f}±{value['std']:.5f}"
            return f"{value:.5f}"
        print(f"budget {budget} actual {b}: " + ", ".join(
            f"{k} mmd2={fmt_metric(v['mmd2_biased'])}"
            for k, v in deterministic_eval.items() if "mmd2_biased" in v))

    # Per-class estimates are reporting-only and computed after selections are frozen.
    try:
        from .evaluation import evaluate_by_class
    except ImportError:
        from augmentation.evaluation import evaluate_by_class
    for group in results["budgets"]:
        b = group["actual_budget"]
        selected_for_classes = {"CRAG_only": ([], np.empty((0, G.shape[1]), dtype=np.float32))}
        for name, meta in group["selected"].items():
            ids = meta["candidate_indices"]
            selected_for_classes[name] = ([P_rows[i] for i in ids], P[np.asarray(ids, dtype=int)])
        group["by_class"] = evaluate_by_class(
            crag_rows, G, control_labeled, Cx, selected_for_classes,
            sigma, epsilons, min_class_n=30,
        )
    # Persist only identifiers and aggregated metrics; omit raw query text/vectors.
    OUT.mkdir(parents=True, exist_ok=True)
    _write_json(OUT / "results.json", results)
    _write_json(OUT / "provenance" / "classification_meta.json", clf_meta)
    print(f"wrote {OUT / 'results.json'}")
    return results


def _write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-embed", type=int, default=4000)
    parser.add_argument("--control", type=int, default=1000)
    parser.add_argument("--budgets", type=int, nargs="+", default=[100, 200, 400, 800, 1500])
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--near-dup-cosine", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=SEED,
                        help="Fixed reserve-sample and CRAG classifier seed.")
    parser.add_argument("--split-seed", type=int, default=None,
                        help="Override only the post-dedup control/candidate split seed.")
    parser.add_argument("--interim", default=str(DEFAULT_INTERIM))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT,
                        help="New versioned output directory; must not overwrite prior experiment results.")
    parser.add_argument("--gap-threshold-mode", choices=["global", "class_specific"],
                        default="class_specific",
                        help="Use global legacy CRAG LOO threshold for controlled ablation, or same-class thresholds.")
    parser.add_argument("--include-saturation-budget", action="store_true",
                        help="Include the full eligible pool as a labeled saturation analysis, not as a strategy contest.")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
