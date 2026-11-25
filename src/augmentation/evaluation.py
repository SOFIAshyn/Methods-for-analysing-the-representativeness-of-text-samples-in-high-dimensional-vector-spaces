"""Independent evaluation on control C; class labels are reporting-only."""
from __future__ import annotations

import numpy as np

from .mmd import mmd2_biased, sqdist_unit


def evaluate_variant(G: np.ndarray, S: np.ndarray, C: np.ndarray,
                     sigma: float, epsilons: list[float],
                     coverage_scale: float = 2.0) -> dict:
    """Compare A=G∪S against C; no tuning occurs in this module."""
    A = np.vstack([G, S]) if len(S) else G
    dist_sq = sqdist_unit(C, A).min(axis=1)
    return _metrics_from_distance(G, S, C, sigma, epsilons, dist_sq, coverage_scale)


def _metrics_from_distance(G, S, C, sigma, epsilons, dist_sq, coverage_scale=2.0):
    A = np.vstack([G, S]) if len(S) else G
    dist = np.sqrt(np.maximum(dist_sq, 0.0))
    fractions = np.asarray([float(np.mean(dist <= eps)) for eps in epsilons], dtype=np.float64)
    eps_array = np.asarray(epsilons, dtype=np.float64)
    coverage_auc = (float(np.trapezoid(fractions, eps_array) / (eps_array[-1] - eps_array[0]))
                    if len(eps_array) > 1 and eps_array[-1] > eps_array[0] else float(fractions[0]))
    return {
        "n_gold": int(len(G)), "n_added": int(len(S)), "n_control": int(len(C)),
        "mmd2_biased": float(mmd2_biased(A, C, sigma)),
        "coverage_auc_normalized": coverage_auc,
        "mean_nearest_dist": float(dist.mean()),
        "mean_nearest_squared_dist": float(dist_sq.mean()),
        "p50_nearest_dist": float(np.quantile(dist, .50)),
        "p95_nearest_dist": float(np.quantile(dist, .95)),
        "coverage_curve": {"eps": epsilons,
                            "fraction": [float(np.mean(dist <= eps)) for eps in epsilons]},
        "coverage_scale": coverage_scale,
    }


class HoldoutEvaluator:
    """Precompute shared kernels/distances so many selections are cheap to score.

    Candidate/control matrices are finite for this experiment (≤4k × 1k), so
    cache one set of pairwise quantities then evaluate each selected subset via
    sums. It computes the same biased MMD² and nearest-representative distance
    as evaluate_variant.
    """
    def __init__(self, G: np.ndarray, P: np.ndarray, C: np.ndarray,
                 sigma: float, epsilons: list[float], chunk: int = 256,
                 candidate_ids: list[str] | None = None):
        self.G = np.asarray(G, dtype=np.float32)
        self.P = np.asarray(P, dtype=np.float32)
        self.C = np.asarray(C, dtype=np.float32)
        if candidate_ids is not None and len(candidate_ids) != len(self.P):
            raise ValueError("candidate_ids length must match evaluator candidate pool")
        if candidate_ids is not None and len(set(candidate_ids)) != len(candidate_ids):
            raise ValueError("candidate_ids must be unique")
        self.candidate_ids = list(candidate_ids) if candidate_ids is not None else None
        self.sigma = float(sigma)
        self.epsilons = list(epsilons)
        inv = 1.0 / (2.0 * sigma * sigma)
        self.Kgg_sum = float(np.exp(-sqdist_unit(self.G, self.G, chunk=chunk) * inv).sum())
        self.Kcc = np.exp(-sqdist_unit(self.C, self.C, chunk=chunk) * inv).astype(np.float64)
        self.Kcc_mean = float(self.Kcc.mean())
        self.Kgc = np.exp(-sqdist_unit(self.G, self.C, chunk=chunk) * inv).astype(np.float64)
        self.Kpc = np.exp(-sqdist_unit(self.P, self.C, chunk=chunk) * inv).astype(np.float64)
        self.Kgp = np.exp(-sqdist_unit(self.G, self.P, chunk=chunk) * inv).astype(np.float64)
        self.Kpp = np.exp(-sqdist_unit(self.P, self.P, chunk=chunk) * inv).astype(np.float64)
        self.sq_gc = sqdist_unit(self.G, self.C, chunk=chunk).astype(np.float32)
        self.sq_pc = sqdist_unit(self.P, self.C, chunk=chunk).astype(np.float32)
        self.n_control = len(self.C)
        self.n_gold = len(self.G)
        self.base_nearest_sq = self.sq_gc.min(axis=0)

    def evaluate_indices(self, indices: list[int], selected_ids: list[str] | None = None) -> dict:
        idx = np.asarray(indices, dtype=int)
        if idx.ndim != 1:
            raise ValueError("candidate indices must be one-dimensional")
        if np.any(idx < 0) or np.any(idx >= len(self.P)):
            raise IndexError("candidate index is outside this evaluator's pool")
        if len(np.unique(idx)) != len(idx):
            raise ValueError("candidate indices must not contain duplicates")
        if selected_ids is not None:
            if self.candidate_ids is None:
                raise ValueError("cannot validate selected_ids: evaluator has no candidate_ids")
            if len(selected_ids) != len(idx):
                raise ValueError("selected_ids length must match candidate indices")
            expected_ids = [self.candidate_ids[int(i)] for i in idx]
            if list(selected_ids) != expected_ids:
                raise ValueError("selected IDs do not match the evaluator's indexed candidate pool")
        n_s = len(idx)
        n_a = self.n_gold + n_s
        within = self.Kgg_sum
        cross_gc_sum = float(self.Kgc.sum())
        if n_s:
            within += 2.0 * float(self.Kgp[:, idx].sum())
            within += float(self.Kpp[np.ix_(idx, idx)].sum())
            cross_gc_sum += float(self.Kpc[idx].sum())
            nearest_sq = np.minimum(self.base_nearest_sq, self.sq_pc[idx].min(axis=0))
        else:
            nearest_sq = self.base_nearest_sq
        a_aa = within / (n_a * n_a)
        a_at = cross_gc_sum / (n_a * self.n_control)
        mmd2 = a_aa + self.Kcc_mean - 2.0 * a_at
        return _metrics_from_distance(
            self.G, self.P[idx] if n_s else self.P[:0], self.C,
            self.sigma, self.epsilons, nearest_sq,
        ) | {
            "mmd2_biased": float(mmd2),
            "n_selected": int(n_s),
            "selected_ids": ([self.candidate_ids[int(i)] for i in idx]
                             if self.candidate_ids is not None else None),
        }


def evaluate_by_class(crag_rows: list[dict], G: np.ndarray,
                      control_rows: list[dict], C: np.ndarray,
                      selected_by_strategy: dict[str, tuple[list[dict], np.ndarray]],
                      sigma: float, epsilons: list[float], min_class_n: int = 30) -> dict:
    """Per-class descriptive metrics, sliced by predicted labels for C only."""
    classes = sorted(({str(r.get("class", "uncertain")) for r in crag_rows}
                      | {str(r.get("class", "uncertain")) for r in control_rows}
                      | {str(r.get("class", "uncertain"))
                         for rows, _ in selected_by_strategy.values() for r in rows}) - {"uncertain"})
    result = {}
    g_classes = [str(r.get("class", "uncertain")) for r in crag_rows]
    c_classes = [str(r.get("class", "uncertain")) for r in control_rows]
    for cls in classes:
        gi = np.flatnonzero(np.asarray(g_classes) == cls)
        ci = np.flatnonzero(np.asarray(c_classes) == cls)
        if len(ci) < min_class_n:
            result[cls] = {"n_gold": int(len(gi)), "n_control": int(len(ci)),
                           "skipped": f"control n < {min_class_n}"}
            continue
        variants = {}
        Cc = C[ci]
        if len(gi) == 0:
            # A true zero-gold gap: score held-out cluster queries against the
            # entire benchmark before/after additions assigned to this cluster.
            # MMD against an empty within-class gold set is undefined, so do not
            # fabricate a per-cluster MMD value.
            base_dist_sq = sqdist_unit(Cc, G).min(axis=1)
            base_dist = np.sqrt(np.maximum(base_dist_sq, 0.0))
            variants = {}
            for name, (rows, vectors) in selected_by_strategy.items():
                selected_mask = np.asarray(
                    [str(r.get("class", "uncertain")) == cls for r in rows], dtype=bool
                )
                S = vectors[selected_mask] if selected_mask.any() else np.empty((0, G.shape[1]), dtype=np.float32)
                if len(S):
                    combined = np.vstack([G, S])
                    dist_sq = sqdist_unit(Cc, combined).min(axis=1)
                else:
                    dist_sq = base_dist_sq
                dist = np.sqrt(np.maximum(dist_sq, 0.0))
                variants[name] = {
                    "n_added_in_cluster": int(len(S)),
                    "mmd2_within_cluster": None,
                    "coverage_to_full_gold_plus_cluster_additions": {
                        "mean_nearest_dist": float(dist.mean()),
                        "p95_nearest_dist": float(np.quantile(dist, .95)),
                        "coverage_curve": {"eps": epsilons,
                                            "fraction": [float(np.mean(dist <= eps)) for eps in epsilons]},
                    },
                }
            result[cls] = {
                "n_gold": 0, "n_control": int(len(ci)),
                "status": "zero_gold_gap_evaluable_against_full_gold",
                "baseline_full_gold_coverage": {
                    "mean_nearest_dist": float(base_dist.mean()),
                    "p95_nearest_dist": float(np.quantile(base_dist, .95)),
                    "coverage_curve": {"eps": epsilons,
                                        "fraction": [float(np.mean(base_dist <= eps)) for eps in epsilons]},
                },
                "strategies": variants,
            }
            continue
        for name, (rows, vectors) in selected_by_strategy.items():
            si = np.flatnonzero([str(r.get("class", "uncertain")) == cls for r in rows])
            Sc = vectors[si] if len(si) else np.empty((0, G.shape[1]), dtype=np.float32)
            variants[name] = evaluate_variant(G[gi], Sc, Cc, sigma, epsilons)
        result[cls] = {"n_gold": int(len(gi)), "n_control": int(len(ci)),
                       "strategies": variants}
    return result


def evaluate_all(G, C, variants: dict[str, np.ndarray], epsilons: list[float], sigma: float):
    """One frozen sigma and one held-out control set for all variants."""
    return {name: evaluate_variant(G, S, C, sigma, epsilons) for name, S in variants.items()}
