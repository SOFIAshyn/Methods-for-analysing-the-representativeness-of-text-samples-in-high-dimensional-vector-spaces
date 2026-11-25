"""Experiment: compare selection strategies for gold-set enrichment
(slide "ЕКСПЕРИМЕНТИ НА ТЕКСТАХ").

Strategies compared at equal budget b ∈ {50, 100, 200, 400}:

  * random          — uniform draw from T_select;
  * cluster         — cluster-balanced KMeans picks;
  * gap_score       — KMeans clusters ranked by gap signals computed from
                      G + T_select ONLY (no T_test leakage);
  * mmd_only        — greedy minimizing D_MMD only (λ = 0);
  * coverage_only   — greedy minimizing Q only;
  * combined (J)    — greedy minimizing D_MMD + λ·Q (λ = 1).

All strategies receive the same inputs: gold G, selection pool T_select
(group-wise split of tracing). Evaluation happens ONLY on the held-out
T_test (slide "СТАТИСТИЧНА ПЕРЕВІРКА"):

  * MMD^2 (biased) of A = G ∪ S vs T_test;
  * coverage of T_test by A: mean distance, P95, C_ε at the report grid.

CLI:
    .venv/bin/python src/drift/compare_selection.py
    .venv/bin/python src/drift/compare_selection.py --budgets 200

Writes ``data/processed/selection_comparison.json`` and prints a summary.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity

try:
    from .measure_drift import PROCESSED, load_records
    from .mmd import l2_normalize, median_heuristic, mmd2_biased, sqdist_unit
    from .greedy_select import split_select_test, greedy_select
    from .coverage import EPS_GRID
    from .find_gaps import WEIGHTS, rag_relevance
except ImportError:  # run as a plain script
    from measure_drift import PROCESSED, load_records
    from mmd import l2_normalize, median_heuristic, mmd2_biased, sqdist_unit
    from greedy_select import split_select_test, greedy_select
    from coverage import EPS_GRID
    from find_gaps import WEIGHTS, rag_relevance

GOLD_FILE = PROCESSED / "crag_domain_open_ai_embeddings_subclass.json"
TRACING_FILE = PROCESSED / "chatbot_arena_open_ai_embeddings_sample3000_subclass_en.json"
EMB_COL = "open_ai_embeddings"
DEFAULT_OUTPUT = PROCESSED / "selection_comparison.json"

SEED = 42
BUDGETS = [50, 100, 200, 400]
LAM_COMBINED = 1.0
CLUSTER_K = 60
TOP_GAP_CLUSTERS = 25


def select_random(n_t: int, budget: int, rng: np.random.Generator) -> list[int]:
    return rng.choice(n_t, size=budget, replace=False).tolist()


def select_cluster(G: np.ndarray, T_sel: np.ndarray, budget: int) -> list[int]:
    """Round-robin over joint KMeans clusters, closest-to-centroid first."""
    pool = np.vstack([G, T_sel])
    km = KMeans(n_clusters=min(CLUSTER_K, len(pool)), n_init=10, random_state=SEED).fit(pool)
    labels = km.labels_[G.shape[0]:]
    cents = km.cluster_centers_
    by_cluster: dict[int, list[int]] = {}
    for i, c in enumerate(labels):
        by_cluster.setdefault(int(c), []).append(i)
    order = sorted(by_cluster, key=lambda c: -len(by_cluster[c]))
    picked: list[int] = []
    used: set[int] = set()
    while len(picked) < budget:
        progress = False
        for c in order:
            if len(picked) >= budget:
                break
            for i in sorted(by_cluster[c], key=lambda j: float(np.linalg.norm(T_sel[j] - cents[c]))):
                if i not in used:
                    used.add(i)
                    picked.append(i)
                    progress = True
                    break
        if not progress:
            break
    return picked


def rank_gap_clusters(G: np.ndarray, T_sel: np.ndarray, t_queries: list[str]) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Fit clusters and rank gaps using only G and T_select (holdout-safe)."""
    n_g, n_t = len(G), len(T_sel)
    pool = np.vstack([G, T_sel])
    k = min(CLUSTER_K, max(2, len(pool) // 5))
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(pool)
    labels = km.labels_
    cents = km.cluster_centers_
    gold_anchored = np.array([
        bool(np.any((labels == j)[:n_g])) for j in range(k)
    ])
    gold_centroids = cents[gold_anchored]

    rows = []
    log_n_t = np.log1p(n_t)
    for j in range(k):
        mask = labels == j
        n_g_j = int(mask[:n_g].sum())
        t_local = np.flatnonzero(mask[n_g:])
        n_t_j = len(t_local)
        if n_g_j + n_t_j == 0:
            continue
        if gold_anchored[j]:
            others = np.flatnonzero(gold_anchored)
            others = others[others != j]
            sim = float(cosine_similarity(cents[j:j+1], cents[others])[0].max()) if len(others) else 1.0
        elif len(gold_centroids):
            sim = float(cosine_similarity(cents[j:j+1], gold_centroids)[0].max())
        else:
            sim = 0.0
        gold_share = n_g_j / max(n_g_j + n_t_j, 1)
        size_signal = float(np.log1p(n_t_j) / log_n_t) if n_t else 0.0
        rag_score = float(np.mean([rag_relevance(t_queries[i]) for i in t_local])) if n_t_j else 0.0
        gap_score = (WEIGHTS["sim"] * (1.0 - sim)
                     + WEIGHTS["size"] * size_signal
                     - WEIGHTS["gold_share"] * gold_share
                     + WEIGHTS["rag_relevance"] * rag_score)
        rows.append((j, gap_score))
    rows.sort(key=lambda pair: pair[1], reverse=True)
    return [j for j, _ in rows[:TOP_GAP_CLUSTERS]], labels, cents


def select_gap_score(G: np.ndarray, T_sel: np.ndarray, t_queries: list[str],
                     budget: int) -> list[int]:
    """Round-robin picks from highest-gap clusters without holdout leakage."""
    gap_ids, labels, cents = rank_gap_clusters(G, T_sel, t_queries)
    n_g = len(G)
    by_cluster: dict[int, list[int]] = {}
    for i, c in enumerate(labels[n_g:]):
        if int(c) in set(gap_ids):
            by_cluster.setdefault(int(c), []).append(i)
    order = [c for c in gap_ids if c in by_cluster]
    picked: list[int] = []
    used: set[int] = set()
    while len(picked) < budget:
        progress = False
        for c in order:
            if len(picked) >= budget:
                break
            for i in sorted(by_cluster[c], key=lambda j: float(
                    cosine_similarity(cents[c:c+1], T_sel[j:j+1])[0, 0]), reverse=True):
                if i not in used:
                    used.add(i)
                    picked.append(i)
                    progress = True
                    break
        if not progress:
            break
    return picked


def select_greedy(G: np.ndarray, T_sel: np.ndarray, budget: int, lam: float) -> list[int]:
    return greedy_select(G, T_sel, budget, lam)["indices"]


def eval_on_test(G: np.ndarray, S: np.ndarray, T_test: np.ndarray, sigma: float) -> dict:
    A = np.vstack([G, S])
    r = np.sqrt(sqdist_unit(T_test, A).min(axis=1))
    return {
        "mmd2_biased": mmd2_biased(A, T_test, sigma),
        "mean_dist": float(r.mean()),
        "p95_dist": float(np.percentile(r, 95)),
        "coverage_curve": {"eps": list(EPS_GRID),
                           "fraction": [float((r <= e).mean()) for e in EPS_GRID]},
    }


def run_budget(b: int, G: np.ndarray, T_sel: np.ndarray, T_test: np.ndarray,
               t_queries: list[str], lam: float) -> dict:
    rng = np.random.default_rng(SEED)
    sigma = median_heuristic(G, T_test)
    strategies: dict[str, list[int]] = {}

    t0 = time.perf_counter(); strategies["random"] = select_random(T_sel.shape[0], b, rng); t_rand = time.perf_counter() - t0
    t0 = time.perf_counter(); strategies["cluster"] = select_cluster(G, T_sel, b); t_clu = time.perf_counter() - t0
    t0 = time.perf_counter(); strategies["gap_score"] = select_gap_score(G, T_sel, t_queries, b); t_gap = time.perf_counter() - t0
    t0 = time.perf_counter(); strategies["mmd_only"] = select_greedy(G, T_sel, b, 0.0); t_mmd = time.perf_counter() - t0
    t0 = time.perf_counter(); strategies["coverage_only"] = select_greedy(G, T_sel, b, 1e9); t_cov = time.perf_counter() - t0
    t0 = time.perf_counter(); strategies["combined_J"] = select_greedy(G, T_sel, b, lam); t_j = time.perf_counter() - t0
    times = {"random": t_rand, "cluster": t_clu, "gap_score": t_gap,
             "mmd_only": t_mmd, "coverage_only": t_cov, "combined_J": t_j}

    out = {"budget": b, "sigma": sigma, "strategies": {}, "wall_sec": times}
    print(f"\n--- budget b={b} ---")
    header = f"{'strategy':15s} {'mmd2':>8s} {'mean':>7s} {'p95':>7s} {'C(1.1)':>7s} {'C(1.2)':>7s} {'time_s':>7s}"
    print(header); print("-" * len(header))
    base = eval_on_test(G, np.empty((0, G.shape[1]), dtype=np.float32), T_test, sigma)
    out["baseline_G_only"] = base
    i11 = EPS_GRID.index(1.1); i12 = EPS_GRID.index(1.2)
    print(f"{'(G only)':15s} {base['mmd2_biased']:8.4f} {base['mean_dist']:7.3f} {base['p95_dist']:7.3f} {base['coverage_curve']['fraction'][i11]:7.3f} {base['coverage_curve']['fraction'][i12]:7.3f} {'-':>7s}")
    for name, idx in strategies.items():
        metrics = eval_on_test(G, T_sel[idx], T_test, sigma)
        out["strategies"][name] = {"indices_in_tselect": idx, **metrics}
        print(f"{name:15s} {metrics['mmd2_biased']:8.4f} {metrics['mean_dist']:7.3f} {metrics['p95_dist']:7.3f} {metrics['coverage_curve']['fraction'][i11]:7.3f} {metrics['coverage_curve']['fraction'][i12]:7.3f} {times[name]:7.2f}")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budgets", type=int, nargs="+", default=BUDGETS)
    parser.add_argument("--lam", type=float, default=LAM_COMBINED)
    parser.add_argument("--t-frac", type=float, default=0.5)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    G, _ = load_records(GOLD_FILE, EMB_COL)
    tracing = json.loads(TRACING_FILE.read_text())
    Gn = l2_normalize(G)
    select_idx, test_idx = split_select_test(tracing, args.t_frac, rng)
    T_sel = l2_normalize(np.vstack([np.asarray(tracing[i][EMB_COL], dtype=np.float32) for i in select_idx]))
    T_test = l2_normalize(np.vstack([np.asarray(tracing[i][EMB_COL], dtype=np.float32) for i in test_idx]))
    t_queries = [str(tracing[i].get("query", "")) for i in select_idx]
    print(f"G n={len(Gn)} | T_select n={len(T_sel)} | T_test n={len(T_test)}")
    results = [run_budget(b, Gn, T_sel, T_test, t_queries, args.lam) for b in args.budgets]
    Path(args.output).write_text(json.dumps({
        "meta": {"lam": args.lam, "t_frac": args.t_frac, "seed": SEED,
                 "cluster_k": CLUSTER_K, "top_gap_clusters": TOP_GAP_CLUSTERS,
                 "gap_score_train_pool": "G + T_select only (holdout-safe)",
                 "n_gold": len(Gn), "n_select": len(T_sel), "n_test": len(T_test)},
        "results": results,
    }, indent=2, ensure_ascii=False))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
