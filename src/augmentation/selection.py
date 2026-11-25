"""Select original LMSYS queries by underrepresented CRAG-trained classes."""
from __future__ import annotations

from collections import Counter

import numpy as np

from .mmd import median_heuristic, mmd2_biased, sqdist_unit


def _kernel(X, Y, sigma):
    return np.exp(-sqdist_unit(X, Y) / (2.0 * sigma * sigma)).astype(np.float64)


def greedy_select_external(G: np.ndarray, U: np.ndarray, P: np.ndarray,
                           candidate_classes: list[str], quota: dict[str, int] | None,
                           budget: int, lam: float = 1.0,
                           sigma: float | None = None, coverage_scale: float = 2.0,
                           objective_mode: str = "raw", alpha: float = 0.5,
                           initial_indices: list[int] | None = None,
                           min_counts: dict[str, int] | None = None,
                           quota_mode: str = "scheduled") -> dict:
    """Greedy minimize MMD²(G∪S,U) + λ·mean_nearest_sq_dist/coverage_scale.

    Inputs are L2-normalized. U is development/target data; P is a disjoint
    candidate pool. The independent control C is intentionally absent.
    """
    if len(P) != len(candidate_classes):
        raise ValueError("candidate_classes and P length mismatch")
    if objective_mode not in {"raw", "normalized"}:
        raise ValueError("objective_mode must be 'raw' or 'normalized'")
    if quota_mode not in {"scheduled", "global"}:
        raise ValueError("quota_mode must be 'scheduled' or 'global'")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if sigma is None:
        sigma = median_heuristic(G, U)
    class_groups = {str(c): np.flatnonzero(np.asarray(candidate_classes) == c).tolist()
                    for c in set(candidate_classes)}
    if quota is None:
        quota = {c: len(ids) for c, ids in class_groups.items()}
    else:
        quota = {str(c): min(int(q), len(class_groups.get(str(c), [])))
                 for c, q in quota.items()}
    if quota_mode == "global" and quota is not None:
        quota = {c: min(int(quota[c]), len(class_groups.get(c, []))) for c in quota}
    elif quota_mode == "scheduled" and quota is not None:
        quota = {c: min(int(quota[c]), len(class_groups.get(c, []))) for c in quota}
    budget = min(int(budget), sum(quota.values()))
    budget = min(int(budget), sum(quota.values()))
    initial = list(map(int, initial_indices or []))
    if len(initial) > budget or len(set(initial)) != len(initial) or any(i < 0 or i >= len(P) for i in initial):
        raise ValueError("initial_indices must be unique valid indices and fit within budget")
    initial_counts = Counter(str(np.asarray(candidate_classes, dtype=object)[i]) for i in initial)
    if any(initial_counts[c] > quota.get(c, 0) for c in initial_counts):
        raise ValueError("initial_indices exceed class quotas")
    if budget <= 0:
        return {"indices": [], "steps": [], "sigma": float(sigma), "budget": 0,
                "objective_mode": objective_mode, "alpha": float(alpha),
                "base_mmd2": float(mmd2_biased(G, U, sigma)),
                "base_coverage": float(sqdist_unit(U, G).min(axis=1).mean()) / coverage_scale}

    min_counts = {str(c): int(v) for c, v in (min_counts or {}).items()}
    if any(min_counts[c] > quota.get(c, 0) for c in min_counts):
        raise ValueError("min_counts cannot exceed per-class availability/quota")
    if sum(min_counts.values()) > budget:
        raise ValueError("sum(min_counts) cannot exceed budget")
    selected = list(initial)
    selected_by_class = Counter(str(np.asarray(candidate_classes, dtype=object)[i]) for i in selected)
    available = {c: set(ids) for c, ids in class_groups.items()}
    for i in selected:
        available[str(np.asarray(candidate_classes, dtype=object)[i])].remove(i)
    quota_total = max(sum(quota.values()), 1)
    if any(min_counts[c] > quota.get(c, 0) for c in min_counts):
        raise ValueError("min_counts cannot exceed per-class availability/quota")
    if sum(min_counts.values()) > budget:
        raise ValueError("sum(min_counts) cannot exceed budget")
    Kgg = _kernel(G, G, sigma)
    Kgu = _kernel(G, U, sigma)
    Kgp = _kernel(G, P, sigma)
    Kpu = _kernel(P, U, sigma)
    Kpp = _kernel(P, P, sigma)
    Kuu_mean = float(_kernel(U, U, sigma).mean())
    sq_pu = sqdist_unit(P, U).astype(np.float64)
    r_sq = sqdist_unit(U, G).min(axis=1)
    base_mmd2 = mmd2_biased(G, U, sigma)
    base_coverage = float(r_sq.mean()) / coverage_scale
    n_g = len(G)
    A_gg_sum = float(Kgg.sum())
    initial_array = np.asarray(initial, dtype=int)
    if len(initial):
        r_sq = np.minimum(r_sq, sq_pu[initial_array].min(axis=0))
        sum_AU = Kgu.sum(axis=0).astype(np.float64) + Kpu[initial_array].sum(axis=0)
        sum_A_candidates = Kgp.sum(axis=0).astype(np.float64) + Kpp[initial_array].sum(axis=0)
        within_A = float(Kgg.sum() + 2.0 * Kgp[:, initial_array].sum()
                         + Kpp[np.ix_(initial_array, initial_array)].sum())
    else:
        sum_AU = Kgu.sum(axis=0).astype(np.float64)
        sum_A_candidates = Kgp.sum(axis=0).astype(np.float64)
        within_A = A_gg_sum
    steps = []

    for step in range(budget - len(selected)):
        if quota_mode == "global":
            active_ids = sorted(i for ids in available.values() for i in ids)
            ids = np.asarray(active_ids, dtype=int)
            if len(ids) == 0:
                break
            n_a = n_g + len(selected)
            cross_A_candidate = sum_A_candidates[ids]
            a_aa = (within_A + 2.0 * cross_A_candidate + 1.0) / ((n_a + 1) ** 2)
            a_at = ((sum_AU[None, :] + Kpu[ids]).mean(axis=1)) / (n_a + 1)
            mmd_values = a_aa + Kuu_mean - 2.0 * a_at
            q_values = np.minimum(r_sq[None, :], sq_pu[ids]).mean(axis=1) / coverage_scale
            if objective_mode == "raw":
                objective = mmd_values + lam * q_values
            else:
                objective = (alpha * mmd_values / max(abs(base_mmd2), 1e-12)
                             + (1.0 - alpha) * q_values / max(abs(base_coverage), 1e-12))
            local = int(np.argmin(objective))
            best = int(ids[local])
            cls = str(candidate_classes[best])
            # Enforce only a lower-bound coverage constraint on protected gap groups.
            for_min = cls in min_counts and selected_by_class[cls] < min_counts[cls]
            if any(selected_by_class[c] < v for c, v in min_counts.items()) and not for_min:
                mandatory = sorted(i for c, ids_c in available.items()
                                   if selected_by_class[c] < min_counts.get(c, 0) for i in ids_c)
                if mandatory:
                    ids = np.asarray(mandatory, dtype=int)
                    cross_A_candidate = sum_A_candidates[ids]
                    a_aa = (within_A + 2.0 * cross_A_candidate + 1.0) / ((n_a + 1) ** 2)
                    a_at = ((sum_AU[None, :] + Kpu[ids]).mean(axis=1)) / (n_a + 1)
                    mmd_values = a_aa + Kuu_mean - 2.0 * a_at
                    q_values = np.minimum(r_sq[None, :], sq_pu[ids]).mean(axis=1) / coverage_scale
                    if objective_mode == "raw":
                        objective = mmd_values + lam * q_values
                    else:
                        objective = (alpha * (mmd_values - base_mmd2) / max(abs(base_mmd2), 1e-12)
                                     + (1.0 - alpha) * (q_values - base_coverage) / max(abs(base_coverage), 1e-12))
                    local = int(np.argmin(objective))
                    best = int(ids[local])
                    cls = str(candidate_classes[best])
            j, mmd, q = float(objective[local]), float(mmd_values[local]), float(q_values[local])
        else:
            eligible_classes = [c for c, ids in available.items() if ids and selected_by_class[c] < quota[c]]
            if not eligible_classes:
                break
            k_next = len(selected) + 1
            cls = max(eligible_classes, key=lambda c: (
                quota[c] * k_next / quota_total - selected_by_class[c], quota[c], c))
            ids = np.asarray(sorted(available[cls]), dtype=int)
            n_a = n_g + len(selected)
            cross_A_candidate = sum_A_candidates[ids]
            a_aa = (within_A + 2.0 * cross_A_candidate + 1.0) / ((n_a + 1) ** 2)
            a_at = ((sum_AU[None, :] + Kpu[ids]).mean(axis=1)) / (n_a + 1)
            mmd_values = a_aa + Kuu_mean - 2.0 * a_at
            q_values = np.minimum(r_sq[None, :], sq_pu[ids]).mean(axis=1) / coverage_scale
            if objective_mode == "raw":
                objective = mmd_values + lam * q_values
            else:
                objective = (alpha * mmd_values / max(abs(base_mmd2), 1e-12)
                             + (1.0 - alpha) * q_values / max(abs(base_coverage), 1e-12))
            local = int(np.argmin(objective))
            best = int(ids[local])
            j, mmd, q = float(objective[local]), float(mmd_values[local]), float(q_values[local])
        selected.append(best)
        available[cls].remove(best)
        selected_by_class[cls] += 1
        r_sq = np.minimum(r_sq, sq_pu[best])
        sum_AU += Kpu[best]
        sum_A_candidates += Kpp[best]
        within_A += 2.0 * float(sum_A_candidates[best] - Kpp[best, best])
        within_A += float(Kpp[best, best])
        steps.append({"step": step + 1, "candidate_index": best, "class": cls,
                      "objective": j, "mmd2_train": mmd, "coverage_train": q})
    return {"indices": selected, "steps": steps, "sigma": float(sigma),
            "budget": len(selected), "class_counts": selected_by_class,
            "lambda": float(lam), "coverage_scale": float(coverage_scale),
            "objective_mode": objective_mode, "alpha": float(alpha),
            "quota_mode": quota_mode, "min_counts": min_counts,
            "base_mmd2": float(base_mmd2), "base_coverage": float(base_coverage)}


def select_random_quota(classes: list[str], quota: dict[str, int], budget: int,
                         strategy: str, seed: int) -> dict:
    """Random baselines: candidate pool or same eligible classes/quotas."""
    rng = np.random.default_rng(seed)
    groups = {c: np.asarray([i for i, label in enumerate(classes) if label == c], dtype=int)
              for c in set(classes)}
    if strategy == "random_pool":
        ids = rng.choice(len(classes), size=min(budget, len(classes)), replace=False).tolist()
    elif strategy == "random_eligible":
        limits = {c: min(int(q), len(groups.get(c, ()))) for c, q in quota.items()}
        total_quota = max(sum(limits.values()), 1)
        budget = min(budget, sum(limits.values()))
        chosen: list[int] = []
        counts = {c: 0 for c in limits}
        for step in range(budget):
            active = [c for c, q in limits.items() if counts[c] < q]
            c = max(active, key=lambda cls: (limits[cls] * (step + 1) / total_quota - counts[cls], limits[cls], cls))
            remaining = np.asarray([i for i in groups[c] if int(i) not in set(chosen)], dtype=int)
            i = int(rng.choice(remaining))
            chosen.append(i)
            counts[c] += 1
        ids = chosen
    else:
        raise ValueError(strategy)
    return {"indices": ids, "budget": len(ids),
            "class_counts": {c: sum(classes[i] == c for i in ids) for c in sorted(set(classes))}}


def greedy_kcenter_select(G: np.ndarray, U: np.ndarray, P: np.ndarray,
                          candidate_classes: list[str], quota: dict[str, int] | None,
                          budget: int, quota_mode: str = "scheduled") -> dict:
    """Standard k-center (Gonzalez) baseline adapted to centers drawn from P.

    Repeatedly finds the worst-covered development query u (largest distance
    to the current representative set G∪S) and adds the eligible candidate
    nearest to u. Uses no control data and no MMD term, so it is a genuine
    geometric baseline independent of the Combined-J objective family.
    """
    if len(P) != len(candidate_classes):
        raise ValueError("candidate_classes and P length mismatch")
    quota_mode in {"scheduled", "global"} or _raise_quota_mode(quota_mode)
    Gn = np.asarray(G, dtype=np.float32)
    Un = np.asarray(U, dtype=np.float32)
    Pn = np.asarray(P, dtype=np.float32)
    labels = np.asarray(candidate_classes, dtype=object)
    class_groups = {str(c): set(np.flatnonzero(labels == c).tolist())
                    for c in set(candidate_classes)}
    if quota is None:
        quota = {c: len(ids) for c, ids in class_groups.items()}
    quota = {str(c): min(int(q), len(class_groups.get(str(c), ()))) for c, q in quota.items()}
    budget = min(int(budget), sum(quota.values()))
    sq_pu_all = sqdist_unit(Pn, Un)
    min_sq = sqdist_unit(Un, Gn).min(axis=1).astype(np.float64)
    selected: list[int] = []
    counts: Counter = Counter()
    available = {c: set(ids) for c, ids in class_groups.items()}
    quota_total = max(sum(quota.values()), 1)
    for step in range(budget):
        if quota_mode == "scheduled":
            eligible = [c for c, ids in available.items()
                        if ids and counts[c] < quota[c]]
        else:
            eligible = [c for c, ids in available.items() if ids]
        if not eligible:
            break
        cls = max(eligible, key=lambda c: (
            quota[c] * (step + 1) / quota_total - counts[c], quota[c], c))
        candidates = sorted(available[cls])
        u_star = int(np.argmax(min_sq))
        local = int(np.argmin(sq_pu_all[candidates, u_star]))
        best = candidates[local]
        selected.append(best)
        available[cls].remove(best)
        counts[cls] += 1
        min_sq = np.minimum(min_sq, sq_pu_all[best].astype(np.float64))
    return {"indices": selected, "budget": len(selected),
            "class_counts": dict(counts), "strategy": "kcenter_gap_pool"}


def _raise_quota_mode(quota_mode: str) -> None:
    raise ValueError("quota_mode must be 'scheduled' or 'global'")


def select_by_strategy(G, U, P, classes, quota, budget, strategy, sigma, seed: int = 42,
                       objective_mode: str = "raw", alpha: float = 0.5,
                       initial_indices: list[int] | None = None,
                       min_counts: dict[str, int] | None = None,
                       quota_mode: str = "scheduled"):
    if strategy in {"random_pool", "random_eligible"}:
        return select_random_quota(classes, quota, budget, strategy, seed)
    if strategy == "combined_J":
        return greedy_select_external(G, U, P, classes, quota, budget, lam=1.0, sigma=sigma,
                                      objective_mode=objective_mode, alpha=alpha,
                                      initial_indices=initial_indices,
                                      min_counts=min_counts, quota_mode=quota_mode)
    if strategy == "mmd_only":
        return greedy_select_external(G, U, P, classes, quota, budget, lam=0.0, sigma=sigma,
                                      objective_mode="raw", initial_indices=initial_indices)
    if strategy == "coverage_only":
        return greedy_select_external(G, U, P, classes, quota, budget, lam=1e6, sigma=sigma,
                                      objective_mode="raw", initial_indices=initial_indices)
    if strategy == "normalized_J":
        return greedy_select_external(G, U, P, classes, quota, budget,
                                      sigma=sigma, objective_mode="normalized", alpha=alpha,
                                      initial_indices=initial_indices)
    raise ValueError(strategy)


def refine_selection_swaps(
    G: np.ndarray, U: np.ndarray, P: np.ndarray,
    candidate_classes: list[str], selected_indices: list[int], *,
    sigma: float, objective_mode: str = "normalized", alpha: float = 0.5,
    lam: float = 1.0, coverage_scale: float = 2.0,
    min_counts: dict[str, int] | None = None,
    max_counts: dict[str, int] | None = None,
    max_iters: int = 10, tolerance: float = 1e-12,
) -> dict:
    """Improve a fixed-size selected set with deterministic one-for-one swaps.

    Uses only development target U and candidate pool P; held-out control data
    is intentionally absent. Class lower/upper bounds can preserve a coverage
    floor for gap groups. Stops at a one-swap local optimum or max_iters.
    """
    if len(P) != len(candidate_classes):
        raise ValueError("candidate_classes and P length mismatch")
    if objective_mode not in {"raw", "normalized"}:
        raise ValueError("objective_mode must be 'raw' or 'normalized'")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    Pn = np.asarray(P, dtype=np.float32)
    G = np.asarray(G, dtype=np.float32)
    U = np.asarray(U, dtype=np.float32)
    selected = list(map(int, selected_indices))
    if len(set(selected)) != len(selected) or any(i < 0 or i >= len(Pn) for i in selected):
        raise ValueError("selected_indices must be unique valid candidate indices")
    if len(selected) > len(Pn):
        raise ValueError("selection exceeds candidate pool")
    labels = np.asarray(candidate_classes, dtype=object)
    min_counts = min_counts or {}
    max_counts = max_counts or {}
    counts = Counter(labels[selected].tolist())
    if any(counts[c] < v for c, v in min_counts.items()):
        raise ValueError("initial selection violates min_counts")
    if any(counts[c] > v for c, v in max_counts.items()):
        raise ValueError("initial selection violates max_counts")
    if objective_mode == "normalized" and (alpha < 0.0 or alpha > 1.0):
        raise ValueError("alpha must be in [0, 1]")

    Kgg = _kernel(G, G, sigma)
    Kgu = _kernel(G, U, sigma)
    Kgp = _kernel(G, Pn, sigma)
    Kpu = _kernel(Pn, U, sigma)
    Kpp = _kernel(Pn, Pn, sigma)
    Kuu_mean = float(_kernel(U, U, sigma).mean())
    sq_pu = sqdist_unit(Pn, U).astype(np.float64)
    base_sq = sqdist_unit(U, G).min(axis=1)
    base_mmd = mmd2_biased(G, U, sigma)
    base_q = float(base_sq.mean()) / coverage_scale
    n_g = len(G)

    def objective_for_indices(idx: list[int]) -> tuple[float, float, float]:
        n_a = n_g + len(idx)
        if idx:
            S = np.asarray(idx, dtype=int)
            within = float(Kgg.sum() + 2.0 * Kgp[:, S].sum() + Kpp[np.ix_(S, S)].sum())
            cross = float(Kgu.sum() + Kpu[S].sum())
            nearest = np.minimum(base_sq, sq_pu[S].min(axis=0))
        else:
            within = float(Kgg.sum())
            cross = float(Kgu.sum())
            nearest = base_sq
        mmd = within / (n_a * n_a) + Kuu_mean - 2.0 * cross / (n_a * len(U))
        q = float(nearest.mean()) / coverage_scale
        if objective_mode == "normalized":
            value = alpha * mmd / max(abs(base_mmd), 1e-12) + (1.0 - alpha) * q / max(abs(base_q), 1e-12)
        else:
            value = mmd + lam * q
        return float(value), float(mmd), float(q)

    initial_value, initial_mmd, initial_q = objective_for_indices(selected)
    trace = [{"iteration": 0, "objective": initial_value,
              "mmd2": initial_mmd, "coverage": initial_q}]
    # Constant pieces reused for every proposal (vectorized swap evaluation).
    # Values equal objective_for_indices(R + [x]) for every candidate x at once.
    Kgg_sum = float(Kgg.sum())
    Kgu_sum = float(Kgu.sum())
    Kgp_colsum = Kgp.sum(axis=0).astype(np.float64)
    Kpu_rowsum = Kpu.sum(axis=1).astype(np.float64)
    Kpp_diag = np.diag(Kpp).astype(np.float64)
    class_names, class_codes = np.unique(labels.astype(str), return_inverse=True)
    n_p, n_u = len(Pn), len(U)
    n_a = n_g + len(selected)
    for iteration in range(1, max_iters + 1):
        current_value = trace[-1]["objective"]
        best = None
        best_value = current_value - tolerance
        selected_mask = np.zeros(n_p, dtype=bool)
        selected_mask[selected] = True
        for remove_idx in selected:
            old_cls = str(labels[remove_idx])
            counts_after_remove = counts.copy()
            counts_after_remove[old_cls] -= 1
            if counts_after_remove[old_cls] < min_counts.get(old_cls, 0):
                continue
            R = np.asarray([i for i in selected if i != remove_idx], dtype=int)
            if len(R):
                within_R = Kgg_sum + 2.0 * float(Kgp[:, R].sum()) + float(Kpp[np.ix_(R, R)].sum())
                cross_R = Kgu_sum + float(Kpu[R].sum())
                nearest_R = np.minimum(base_sq, sq_pu[R].min(axis=0))
                kpp_rx = Kpp[R].sum(axis=0).astype(np.float64)
            else:
                within_R, cross_R, nearest_R = Kgg_sum, Kgu_sum, base_sq
                kpp_rx = np.zeros(n_p, dtype=np.float64)
            within_x = within_R + 2.0 * Kgp_colsum + 2.0 * kpp_rx + Kpp_diag
            cross_x = cross_R + Kpu_rowsum
            mmd_x = within_x / (n_a * n_a) + Kuu_mean - 2.0 * cross_x / (n_a * n_u)
            q_x = np.minimum(nearest_R[None, :], sq_pu).mean(axis=1) / coverage_scale
            if objective_mode == "normalized":
                value_x = (alpha * mmd_x / max(abs(base_mmd), 1e-12)
                           + (1.0 - alpha) * q_x / max(abs(base_q), 1e-12))
            else:
                value_x = mmd_x + lam * q_x
            # Max-count feasibility per class, after removing remove_idx.
            cap = np.asarray([max_counts.get(c, n_p) for c in class_names])
            used = np.asarray([counts_after_remove[c] for c in class_names])
            class_allowed = (used + 1) <= cap
            valid = (~selected_mask) & class_allowed[class_codes]
            if not valid.any():
                continue
            masked = np.where(valid, value_x, np.inf)
            add_idx = int(np.argmin(masked))
            value = float(masked[add_idx])
            if value < best_value - tolerance or (
                abs(value - best_value) <= tolerance and best is not None
                and (remove_idx, add_idx) < (best[0], best[1])
            ):
                proposal = R.tolist() + [add_idx]
                best_value = value
                best = (remove_idx, add_idx, proposal, float(mmd_x[add_idx]), float(q_x[add_idx]))
        if best is None:
            break
        remove_idx, add_idx, selected, mmd, q = best
        selected_set = set(selected)
        counts = Counter(labels[selected].tolist())
        trace.append({"iteration": iteration, "removed_index": remove_idx,
                      "added_index": add_idx, "objective": float(best_value),
                      "mmd2": float(mmd), "coverage": float(q)})
    return {"indices": selected, "budget": len(selected),
            "objective_mode": objective_mode, "alpha": float(alpha),
            "lambda": float(lam), "initial": trace[0], "final": trace[-1],
            "trace": trace, "n_swaps": len(trace) - 1,
            "local_optimum": len(trace) - 1 < max_iters}
