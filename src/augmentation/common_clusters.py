"""Reserve-based augmentation using shared CRAG+LMSYS geometric clusters.

Clusters are fit only on CRAG G + prior development sample U. New-reserve
control C is held out from gap discovery, selection, parameter tuning, and
training; it is used only for final evaluation.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans

from drift.mmd import l2_normalize, median_heuristic, mmd2_biased, sqdist_unit
from augmentation.data import (DEFAULT_INTERIM, EMB_COL, SEED, load_crag, load_reserve,
                               reserve_sample, deduplicate_embedded_pool)
from augmentation.embedding import MODEL, embed_records, validate_cache_compatibility
from augmentation.evaluation import HoldoutEvaluator, evaluate_by_class, evaluate_variant
from augmentation.gaps import allocate_quotas
from augmentation.selection import (greedy_kcenter_select, greedy_select_external,
                                    refine_selection_swaps, select_by_strategy)
from augmentation.common_cluster_report import evaluate_zero_gold_cluster

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "report" / "augmentation_common_clusters_v2"
CACHE = DEFAULT_INTERIM / "reserve_embeddings.npz"
N_CLUSTERS = 60
MIN_U_CLUSTER = 30
SHARE_RATIO = 1.5
MIN_SHARE_EXCESS = .01


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def assign_centroids(X: np.ndarray, centers: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Assign each row to the nearest frozen Euclidean KMeans centroid."""
    center_norm = (centers * centers).sum(axis=1)
    labels = np.empty(len(X), dtype=np.int32)
    for start in range(0, len(X), chunk):
        block = X[start:start + chunk]
        d2 = ((block * block).sum(axis=1, keepdims=True)
              + center_norm[None, :] - 2.0 * (block @ centers.T))
        labels[start:start + len(block)] = d2.argmin(axis=1)
    return labels


def detect_cluster_gaps(g_labels: np.ndarray, u_labels: np.ndarray, n_clusters: int,
                        min_u: int = MIN_U_CLUSTER, share_ratio: float = SHARE_RATIO,
                        min_share_excess: float = MIN_SHARE_EXCESS) -> dict:
    """Predeclared support + prevalence-excess cluster-gap rule."""
    ng = np.bincount(g_labels, minlength=n_clusters)
    nu = np.bincount(u_labels, minlength=n_clusters)
    pg = ng / max(int(ng.sum()), 1)
    pu = nu / max(int(nu.sum()), 1)
    rows, selected, weights = [], [], {}
    for c in range(n_clusters):
        excess = float(pu[c] - pg[c])
        ratio = float(pu[c] / pg[c]) if pg[c] > 0 else None
        enough = int(nu[c]) >= min_u
        share_pass = (excess >= min_share_excess
                      and ((ratio is not None and ratio >= share_ratio) or pg[c] == 0))
        is_gap = bool(enough and share_pass)
        status = "gap" if is_gap else ("insufficient_data" if not enough else "not_gap")
        rows.append({"cluster_id": c, "n_crag": int(ng[c]), "n_analysis": int(nu[c]),
                     "share_crag": float(pg[c]), "share_analysis": float(pu[c]),
                     "share_excess": excess, "share_ratio": ratio,
                     "min_support_pass": bool(enough), "share_rule_pass": bool(share_pass),
                     "underrepresented": is_gap, "status": status})
        if is_gap:
            selected.append(c)
            weights[str(c)] = excess
    total = sum(weights.values())
    quotas = {c: w / total for c, w in weights.items()} if total else {}
    return {"rule": {"min_analysis_cluster_n": min_u,
                      "share_ratio_min": share_ratio,
                      "share_excess_min": min_share_excess,
                      "cluster_fit": "KMeans(G + U), cosine-compatible normalized embeddings",
                      "control_used_for_fit_or_gap_rule": False,
                      "empty_gold_gaps_retained": True},
            "n_clusters": n_clusters, "n_crag": len(g_labels), "n_analysis": len(u_labels),
            "underrepresented_classes": selected, "underrepresented_clusters": selected,
            "quota_shares": quotas, "clusters": rows}


def _nearest_scheduled(classes: list[str], quota: dict[str, int]) -> dict[str, int]:
    available = Counter(classes)
    return {str(c): min(int(q), int(available.get(str(c), 0))) for c, q in quota.items()}


def run(args) -> dict:
    out = Path(args.output_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out}")
    interim = Path(args.interim)
    reserve, registry = load_reserve(interim)
    sampled = reserve_sample(reserve, args.n_embed, args.seed)
    embed_registry_path = interim / "embedding_reserve_registry.json"
    if not embed_registry_path.exists():
        raise RuntimeError(f"Run embedding-only stage first: missing {embed_registry_path}")
    embed_registry = json.loads(embed_registry_path.read_text(encoding="utf-8"))
    sample_ids = {r["text_id"] for r in sampled}
    if embed_registry.get("embedding_model") != MODEL or set(embed_registry.get("sample_text_ids", [])) != sample_ids:
        raise RuntimeError("Embedding registry differs from the configured reserve sample/model")
    cache_status = validate_cache_compatibility(
        CACHE, sampled, interim / "embedding_model_check.json")
    embedded = embed_records(sampled, CACHE, model=MODEL, cache_verified=True)

    crag_rows = json.loads((ROOT / "data/processed/crag_domain_open_ai_embeddings_subclass.json").read_text())
    analysis_rows = json.loads((ROOT / "data/processed/chatbot_arena_open_ai_embeddings_sample3000_subclass_en.json").read_text())
    G, _, _ = load_crag()
    G = l2_normalize(G)
    U = l2_normalize(np.asarray([r[EMB_COL] for r in analysis_rows], dtype=np.float32))

    # Common clusters are fit only on G+U; control C is never used here.
    clusterer = KMeans(n_clusters=N_CLUSTERS, n_init=10, random_state=args.seed)
    joint = np.vstack([G, U])
    labels = clusterer.fit_predict(joint)
    g_labels, u_labels = labels[:len(G)], labels[len(G):]
    gaps = detect_cluster_gaps(g_labels, u_labels, N_CLUSTERS,
                               args.min_cluster_n, args.share_ratio, args.min_share_excess)

    reserve_X = l2_normalize(np.asarray([r[EMB_COL] for r in embedded], dtype=np.float32))
    kept_rows, kept_X, excluded = deduplicate_embedded_pool(
        embedded, reserve_X, G, cosine_threshold=args.near_dup_cosine)
    if len(kept_rows) <= args.control:
        raise RuntimeError(f"Only {len(kept_rows)} records after dedup; need control={args.control}")
    split_seed = args.split_seed if args.split_seed is not None else args.seed + 1
    rng = np.random.default_rng(split_seed)
    order = rng.permutation(len(kept_rows))
    kept_rows = [kept_rows[int(i)] for i in order]
    kept_X = kept_X[order]
    control, candidates = kept_rows[:args.control], kept_rows[args.control:]
    C, P_all = kept_X[:args.control], kept_X[args.control:]

    # Assign new records to frozen development centroids.
    c_labels = assign_centroids(C, clusterer.cluster_centers_)
    p_labels = assign_centroids(P_all, clusterer.cluster_centers_)





    gap_clusters = list(gaps["underrepresented_clusters"])
    gap_set = set(gap_clusters)
    candidate_local_ids = np.flatnonzero(np.isin(p_labels, list(gap_set)))
    # Optional RAG-suitability filter: drop gap-pool candidates whose LLM-judge
    # verdict is unsuitable (or merely borderline with --suitability-strict
    # off... strict keeps only 'suitable'). Un-judged candidates are kept and
    # counted, so the filter never silently empties the pool.
    if args.suitability_filter != "off":
        judge_path = Path(args.suitability_judged)
        verdicts = json.loads(judge_path.read_text(encoding="utf-8")).get("judgments", {})
        allowed = {"suitable"} if args.suitability_filter == "strict" else {"suitable", "borderline"}
        keep_mask = []
        n_dropped = n_unjudged = 0
        for i in candidate_local_ids:
            verdict = verdicts.get(all_ids_map[int(i)], {}).get("verdict") if (all_ids_map := {n: r for n, r in enumerate((r.get("text_id") for r in candidates))}) else None
            if verdict is None:
                n_unjudged += 1
                keep_mask.append(True)
            else:
                keep_mask.append(verdict in allowed)
                n_dropped += verdict not in allowed
        candidate_local_ids = candidate_local_ids[np.asarray(keep_mask, dtype=bool)]
        print(f"suitability_filter={args.suitability_filter}: dropped {n_dropped}, "
              f"unjudged kept {n_unjudged}, pool now {len(candidate_local_ids)}")
    P = P_all[candidate_local_ids]
    classes = [str(int(p_labels[i])) for i in candidate_local_ids]
    available = dict(Counter(classes))
    if not available:
        raise RuntimeError("No candidates map to detected gap clusters")
    full_pool_classes = [str(int(label)) for label in p_labels]
    non_gap_candidate_ids = np.flatnonzero(~np.isin(p_labels, list(gap_set)))
    P_non_gap = P_all[non_gap_candidate_ids]
    non_gap_local_index = {int(global_i): local_i for local_i, global_i in enumerate(non_gap_candidate_ids)}

    max_budget = min(max(args.budgets), len(P))
    quota = allocate_quotas(gaps, max_budget, available)
    gaps["candidate_counts_by_gap_cluster"] = {str(k): int(v) for k, v in available.items()}
    gaps["quota_by_gap_cluster"] = {str(k): int(v) for k, v in quota.items()}
    sigma = median_heuristic(G, U)
    eps = [.6, .8, 1.0, 1.1, 1.2, 1.3, 1.4]
    all_ids = [r["text_id"] for r in candidates]
    gap_ids = [all_ids[int(i)] for i in candidate_local_ids]
    non_gap_ids = [all_ids[int(i)] for i in non_gap_candidate_ids]
    eval_all = HoldoutEvaluator(G, P_all, C, sigma, eps, candidate_ids=all_ids)
    eval_gap = HoldoutEvaluator(G, P, C, sigma, eps, candidate_ids=gap_ids)
    eval_non_gap = (HoldoutEvaluator(G, P_non_gap, C, sigma, eps, candidate_ids=non_gap_ids)
                    if len(P_non_gap) else None)

    # Set floor only for gap clusters with at least one candidate. When the
    # budget cannot cover one pick per gap cluster, seed mandatory picks by
    # descending prevalence excess until the budget is exhausted, so
    # sum(min_counts) never exceeds the budget.
    per_cluster_floor = min(args.min_additions_per_gap_cluster,
                            max(1, max_budget // max(len(gap_clusters), 1)))
    mandatory = []
    remaining = max_budget
    ordered_clusters = sorted(gap_clusters,
                              key=lambda c: gaps["clusters"][c]["share_excess"], reverse=True)
    for cluster in ordered_clusters:
        if remaining <= 0:
            break
        idx = [i for i, cls in enumerate(classes) if int(cls) == cluster]
        take = min(per_cluster_floor, len(idx), remaining)
        mandatory.extend(idx[:take])
        remaining -= take
    mandatory = list(dict.fromkeys(mandatory))[:max_budget]
    mandatory_counts = Counter(str(classes[i]) for i in mandatory)
    floor_by_cluster = {str(c): min(per_cluster_floor, available.get(str(c), 0),
                                    mandatory_counts.get(str(c), 0))
                        for c in gap_clusters if available.get(str(c), 0)}

    # Tune the normalized weight only on U, then freeze it before final C scoring.
    alpha_grid = [0.0, .25, .5, .75, 1.0]
    lambda_validation = []
    base_mmd = mmd2_biased(G, U, sigma)
    base_q = float(sqdist_unit(U, G).min(axis=1).mean() / 2.0)
    for alpha in alpha_grid:
        picked = greedy_select_external(G, U, P, classes, quota, max_budget,
                                        sigma=sigma, objective_mode="normalized", alpha=alpha)
        dev = evaluate_variant(G, P[np.asarray(picked["indices"], dtype=int)], U, sigma, eps)
        mmd_gain = (base_mmd - dev["mmd2_biased"]) / max(abs(base_mmd), 1e-12)
        q_value = dev["mean_nearest_squared_dist"] / 2.0
        q_gain = (base_q - q_value) / max(abs(base_q), 1e-12)
        lambda_validation.append({"alpha": alpha, "mmd2_on_U": dev["mmd2_biased"],
                                  "coverage_on_U": q_value, "relative_mmd_gain": float(mmd_gain),
                                  "relative_coverage_gain": float(q_gain),
                                  "pareto_knee_score": float(min(mmd_gain, q_gain))})
    selected_alpha = float(max(lambda_validation, key=lambda row: row["pareto_knee_score"])["alpha"])

    # Progress is logged per strategy so long background runs can be tracked
    # from outside (results are still written once, at the end).
    import time as _time

    _T0 = _time.time()

    checkpoint_dir = Path(args.output_dir) / "strategy_checkpoints"

    def _run_logged(name: str, fn, *args, **kwargs):
        result = fn(*args, **kwargs)
        print(f"[{_time.strftime('%H:%M:%S')}] strategy done: {name} "
              f"(elapsed {_time.time() - _T0:.0f}s)", flush=True)
        # Persist each finished selection so a crash or stop keeps completed work.
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        write_json(checkpoint_dir / f"{name}.json", {
            "strategy": name, "budget": int(max_budget),
            "indices": [int(i) for i in result.get("indices", [])],
            "class_counts": {str(k): int(v) for k, v in result.get("class_counts", {}).items()},
            "n_swaps": int(result.get("n_swaps", 0)),
            "elapsed_seconds": round(_time.time() - _T0, 1),
        })
        return result

    strategies = {
        "raw_gap_quota_combined_J": _run_logged("raw_gap_quota_combined_J", greedy_select_external,
            G, U, P, classes, quota, max_budget,
            lam=1.0, sigma=sigma, objective_mode="raw"),
        "raw_gap_quota_mmd_only": _run_logged("raw_gap_quota_mmd_only", greedy_select_external, G, U, P, classes, quota, max_budget,
            lam=0.0, sigma=sigma, objective_mode="raw"),
        "raw_gap_quota_coverage_only": _run_logged("raw_gap_quota_coverage_only", greedy_select_external, G, U, P, classes, quota, max_budget,
            lam=1e6, sigma=sigma, objective_mode="raw"),
        "normalized_gap_quota_alpha_0_50": _run_logged("normalized_gap_quota_alpha_0_50", greedy_select_external, G, U, P, classes, quota, max_budget,
            sigma=sigma, objective_mode="normalized", alpha=.5),
        "normalized_gap_quota_alpha_selected_on_U": _run_logged("normalized_gap_quota_alpha_selected_on_U", greedy_select_external, 
            G, U, P, classes, quota, max_budget, sigma=sigma,
            objective_mode="normalized", alpha=selected_alpha),
        "normalized_gap_floor_global_alpha_0_50": _run_logged("normalized_gap_floor_global_alpha_0_50", greedy_select_external, 
            G, U, P, classes, None, max_budget, sigma=sigma, objective_mode="normalized", alpha=.5,
            initial_indices=mandatory, min_counts=floor_by_cluster, quota_mode="global"),
        "normalized_gap_floor_global_alpha_selected_on_U": _run_logged("normalized_gap_floor_global_alpha_selected_on_U", greedy_select_external, 
            G, U, P, classes, None, max_budget, sigma=sigma, objective_mode="normalized",
            alpha=selected_alpha, initial_indices=mandatory, min_counts=floor_by_cluster,
            quota_mode="global"),
        "raw_gap_floor_global_lambda_1": _run_logged("raw_gap_floor_global_lambda_1", greedy_select_external, 
            G, U, P, classes, None, max_budget, sigma=sigma, objective_mode="raw", lam=1.0,
            initial_indices=mandatory, min_counts=floor_by_cluster, quota_mode="global"),
        "kcenter_gap_pool": _run_logged("kcenter_gap_pool", greedy_kcenter_select, G, U, P, classes, quota, max_budget),
        "normalized_full_pool_alpha_0_50": _run_logged("normalized_full_pool_alpha_0_50", greedy_select_external, 
            G, U, P_all, full_pool_classes, None, max_budget, sigma=sigma,
            objective_mode="normalized", alpha=.5, quota_mode="global"),
    }
    for alpha in alpha_grid:
        strategies[f"normalized_gap_quota_alpha_{alpha:.2f}"] = _run_logged(f"normalized_gap_quota_alpha_{alpha:.2f}", greedy_select_external, 
            G, U, P, classes, quota, max_budget, sigma=sigma,
            objective_mode="normalized", alpha=alpha)
    for lam in [0., .1, 1., 10.]:
        strategies[f"raw_gap_quota_lambda_{lam:g}"] = _run_logged(f"raw_gap_quota_lambda_{lam:g}", greedy_select_external, 
            G, U, P, classes, quota, max_budget, sigma=sigma,
            objective_mode="raw", lam=lam)

    # No-gap-filter ablation on the full new-reserve candidate pool.
    strategies["normalized_full_pool_alpha_0_50_min_gap_floor"] = _run_logged("normalized_full_pool_alpha_0_50_min_gap_floor", greedy_select_external, 
        G, U, P_all, full_pool_classes, None, max_budget, sigma=sigma,
        objective_mode="normalized", alpha=.5,
        initial_indices=[int(candidate_local_ids[i]) for i in mandatory],
        min_counts=floor_by_cluster, quota_mode="global")
    strategies["normalized_full_pool_alpha_0_50_swap"] = _run_logged("normalized_full_pool_alpha_0_50_swap", refine_selection_swaps, 
        G, U, P_all, full_pool_classes, strategies["normalized_full_pool_alpha_0_50"]["indices"],
        sigma=sigma, objective_mode="normalized", alpha=.5, max_iters=args.swap_max_iters)
    strategies["normalized_gap_quota_alpha_0_50_swap"] = _run_logged("normalized_gap_quota_alpha_0_50_swap", refine_selection_swaps, 
        G, U, P, classes, strategies["normalized_gap_quota_alpha_0_50"]["indices"],
        sigma=sigma, objective_mode="normalized", alpha=.5, max_iters=args.swap_max_iters)
    strategies["normalized_gap_floor_global_alpha_selected_on_U_swap"] = _run_logged("normalized_gap_floor_global_alpha_selected_on_U_swap", refine_selection_swaps, 
        G, U, P, classes, strategies["normalized_gap_floor_global_alpha_selected_on_U"]["indices"],
        sigma=sigma, objective_mode="normalized", alpha=selected_alpha,
        min_counts=floor_by_cluster, max_iters=args.swap_max_iters)

    results = {"meta": {
        "experiment": "shared_joint_kmeans_clusters_ablation_v2",
        "n_crag": len(G), "n_analysis": len(U), "n_reserve_sampled": len(sampled),
        "n_control": len(C), "n_candidate_pool": len(P_all), "n_gap_candidates": len(P),
        "candidate_pool_ids": all_ids, "gap_pool_ids": gap_ids,
        "embedding_model": MODEL, "embedding_cache_validation": cache_status,
        "seed": args.seed, "split_seed": split_seed, "n_clusters": N_CLUSTERS,
        "min_cluster_n": args.min_cluster_n,
        "cluster_counts_crag": np.bincount(g_labels, minlength=N_CLUSTERS).tolist(),
        "cluster_counts_analysis": np.bincount(u_labels, minlength=N_CLUSTERS).tolist(),
        "cluster_counts_control": np.bincount(c_labels, minlength=N_CLUSTERS).tolist(),
        "cluster_counts_reserve": np.bincount(p_labels, minlength=N_CLUSTERS).tolist(),
        "share_ratio_min": args.share_ratio, "min_share_excess": args.min_share_excess,
        "near_duplicate_cosine": args.near_dup_cosine, "sigma": sigma, "epsilons": eps,
        "gap_clusters": gap_clusters, "candidate_counts_by_gap_cluster": gaps["candidate_counts_by_gap_cluster"],
        "n_zero_gold_gap_clusters": sum(gaps["clusters"][c]["n_crag"] == 0 for c in gap_clusters),
        "zero_gold_gap_control_counts": {str(c): int(np.sum(c_labels == c)) for c in gap_clusters
                                          if gaps["clusters"][c]["n_crag"] == 0},
        "zero_gold_gap_candidate_counts": {str(c): int(np.sum(p_labels == c)) for c in gap_clusters
                                            if gaps["clusters"][c]["n_crag"] == 0},
        "gap_candidate_pool_fraction": len(P) / max(len(P_all), 1),
        "minimum_additions_per_gap_cluster": per_cluster_floor,
        "alpha_grid_selected_on_U": alpha_grid, "selected_alpha": selected_alpha,
        "alpha_validation_on_U": lambda_validation,
        "raw_lambda_grid": [0., .1, 1., 10.], "swap_max_iters": args.swap_max_iters,
        "split_repeat_scope": "new-reserve candidate/control split only; same reserve snapshot; descriptive sensitivity analysis",
        "centroids_fit_on": "CRAG + prior analytical LMSYS only; control excluded",
        "gap_rule": gaps["rule"],
    }, "gap_report": gaps, "budgets": []}

    for requested in args.budgets:
        if requested >= len(P):
            continue
        b = requested
        scores = {"CRAG_only": eval_all.evaluate_indices([])}
        selected = {}
        for name, run in strategies.items():
            ids = run["indices"][:b]
            if len(ids) < b:
                continue
            if name.startswith("normalized_full_pool"):
                pool_ids = [all_ids[i] for i in ids]
                result = eval_all.evaluate_indices(ids, selected_ids=pool_ids)
                selected[name] = {"candidate_indices": ids, "text_ids": pool_ids,
                                  "index_pool": "full_candidate_pool", "n_swaps": run.get("n_swaps", 0)}
            else:
                pool_ids = [gap_ids[i] for i in ids]
                result = eval_gap.evaluate_indices(ids, selected_ids=pool_ids)
                selected[name] = {"candidate_indices": ids, "text_ids": pool_ids,
                                  "cluster_ids": [classes[i] for i in ids], "index_pool": "gap_pool",
                                  "class_counts": dict(Counter(classes[i] for i in ids)),
                                  "n_swaps": run.get("n_swaps", 0)}
            # Gap-pool indices never point into the non-gap pool, so the flat
            # gap-pool result is the complete evaluation for every strategy here.
            scores[name] = result

        # Explicit random baselines for full pool and gap pool, both 30 draws.
        random_runs = {"random_pool": [], "random_gap_pool": []}
        for rep in range(args.random_runs):
            draw_seed = args.seed + rep * 1009 + b * 9176
            pool_sel = select_by_strategy(G, U, P_all, full_pool_classes,
                {c: full_pool_classes.count(c) for c in set(full_pool_classes)},
                b, "random_pool", sigma, seed=draw_seed)
            gap_sel = select_by_strategy(G, U, P, classes, quota, b,
                "random_eligible", sigma, seed=draw_seed+1)
            random_runs["random_pool"].append(eval_all.evaluate_indices(
                pool_sel["indices"], selected_ids=[all_ids[i] for i in pool_sel["indices"]]))
            random_runs["random_gap_pool"].append(eval_gap.evaluate_indices(
                gap_sel["indices"], selected_ids=[gap_ids[i] for i in gap_sel["indices"]]))
        for name, rows in random_runs.items():
            scores[name] = {
                metric: {"mean": float(np.mean([r[metric] for r in rows])),
                        "std": float(np.std([r[metric] for r in rows], ddof=1)),
                        "p025": float(np.quantile([r[metric] for r in rows], .025)),
                        "p975": float(np.quantile([r[metric] for r in rows], .975))}
                for metric in ("mmd2_biased", "mean_nearest_dist", "mean_nearest_squared_dist", "p95_nearest_dist")
            }
            curve = np.asarray([r["coverage_curve"]["fraction"] for r in rows])
            scores[name]["coverage_curve"] = {"eps": eps, "fraction_mean": curve.mean(axis=0).tolist(),
                                                "fraction_std": curve.std(axis=0, ddof=1).tolist()}
        results["budgets"].append({"requested_budget": requested, "actual_budget": b,
                                   "baseline": scores["CRAG_only"], "strategies": scores,
                                   "selected": selected})

    # Separate cluster-level report. Empty-gold gaps use whole-gold coverage;
    # cluster-specific MMD remains explicitly undefined (null).
    crag_cluster_rows = [{**row, "class": str(int(label))} for row, label in zip(crag_rows, g_labels)]
    control_cluster_rows = [{**row, "class": str(int(label))} for row, label in zip(control, c_labels)]
    for group in results["budgets"]:
        chosen_by = {"CRAG_only": ([], np.empty((0, G.shape[1]), dtype=np.float32))}
        for name, selection in group["selected"].items():
            idx = np.asarray(selection["candidate_indices"], dtype=int)
            if selection["index_pool"] == "full_candidate_pool":
                rows = [{"class": full_pool_classes[i]} for i in idx]
                vectors = P_all[idx]
            else:
                rows = [{"class": classes[i]} for i in idx]
                vectors = P[idx]
            chosen_by[name] = (rows, vectors)
        by_cluster = evaluate_by_class(
            crag_cluster_rows, G, control_cluster_rows, C, chosen_by, sigma, eps,
            min_class_n=args.min_control_per_cluster)
        for cluster in gap_clusters:
            row = gaps["clusters"][cluster]
            cluster_key = str(cluster)
            if row["n_crag"] == 0 and row["n_analysis"] >= args.min_control_per_cluster:
                control_mask = np.asarray(c_labels) == cluster
                control_rows = C[control_mask]
                by_strategy = {}
                for name, selection in group["selected"].items():
                    additions = [P_all[i] for i in selection["candidate_indices"]
                                 if name.startswith("normalized_full_pool")
                                 and int(p_labels[i]) == cluster]
                    if not name.startswith("normalized_full_pool"):
                        gap_idx = selection["candidate_indices"]
                        additions = [P[i] for i in gap_idx if int(classes[i]) == cluster]
                    by_strategy[name] = evaluate_zero_gold_cluster(
                        G, control_rows, np.asarray(additions, dtype=np.float32).reshape((-1, G.shape[1])), eps)
                by_cluster[cluster_key] = {
                    "n_gold": 0, "n_control": int(len(control_rows)),
                    "status": "zero_gold_gap_evaluable_against_full_gold",
                    "strategies": by_strategy,
                }
        group["by_cluster"] = by_cluster

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "provenance").mkdir(exist_ok=True)
    (out / "tables").mkdir(exist_ok=True)
    write_json(out / "tables" / "cluster_assignments.json", {
        "kmeans_seed": args.seed, "split_seed": split_seed, "n_clusters": N_CLUSTERS,
        "crag_counts": np.bincount(g_labels, minlength=N_CLUSTERS).tolist(),
        "analysis_counts": np.bincount(u_labels, minlength=N_CLUSTERS).tolist(),
        "control_counts": np.bincount(c_labels, minlength=N_CLUSTERS).tolist(),
        "reserve_candidate_counts": np.bincount(p_labels, minlength=N_CLUSTERS).tolist(),
        "gap_report": gaps,
    })
    write_json(out / "results.json", results)
    print(f"wrote {out / 'results.json'}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-embed", type=int, default=4000)
    parser.add_argument("--control", type=int, default=1000)
    parser.add_argument("--budgets", type=int, nargs="+", default=[100, 200, 400, 800, 1500])
    parser.add_argument("--random-runs", type=int, default=30)
    parser.add_argument("--near-dup-cosine", type=float, default=.95)
    parser.add_argument("--min-cluster-n", type=int, default=30)
    parser.add_argument("--share-ratio", type=float, default=1.5)
    parser.add_argument("--min-share-excess", type=float, default=.01)
    parser.add_argument("--min-control-per-cluster", type=int, default=30)
    parser.add_argument("--min-additions-per-gap-cluster", type=int, default=2)
    parser.add_argument("--swap-max-iters", type=int, default=10)
    parser.add_argument("--seed", type=int, default=SEED,
                        help="Fixed reserve sample and KMeans seed.")
    parser.add_argument("--split-seed", type=int, default=None,
                        help="Override only the post-dedup control/candidate split seed.")
    parser.add_argument("--suitability-filter", choices=["off", "lenient", "strict"], default="off",
                        help="lenient: drop unsuitable gap-pool candidates; strict: keep only suitable.")
    parser.add_argument("--suitability-judged", type=Path,
                        default=ROOT / "data/processed/selected_queries_rag_judged.json",
                        help="Judge output file with per-query verdicts.")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "report" / "augmentation_common_clusters_v2")
    parser.add_argument("--interim", type=Path, default=DEFAULT_INTERIM)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
