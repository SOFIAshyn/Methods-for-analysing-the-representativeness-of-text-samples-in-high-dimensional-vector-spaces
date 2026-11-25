"""Class underrepresentation and geometric gap rules using G + U only."""
from __future__ import annotations

from collections import Counter

import numpy as np

MIN_CLASS_N = 30
SHARE_RATIO = 1.5
MIN_SHARE_EXCESS = 0.01


def normalize(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def detect_underrepresented(crag: list[dict], analysis: list[dict],
                            crag_loo_p90: float | dict[str, float | None],
                            min_class_n: int = MIN_CLASS_N,
                            geometry_scope: str = "same_class") -> dict:
    """Flag class c iff prevalence and per-class geometry both show a gap.

    Inputs are only G (CRAG) and U (the prior analytical user sample).
    Control/C is intentionally not accepted by this function.
    """
    g_counts = Counter(r.get("class", "uncertain") for r in crag)
    u_counts = Counter(r.get("class", "uncertain") for r in analysis)
    n_g, n_u = len(crag), len(analysis)
    classes = sorted((set(g_counts) | set(u_counts)) - {"uncertain"})
    rows = []
    for cls in classes:
        ng, nu = g_counts[cls], u_counts[cls]
        if ng < min_class_n or nu < min_class_n:
            rows.append({"class": cls, "n_crag": ng, "n_analysis": nu,
                         "share_crag": ng / n_g, "share_analysis": nu / n_u,
                         "share_ratio": None, "mean_analysis_nn_dist": None,
                         "underrepresented": None,
                         "status": "insufficient_data",
                         "reason": "too_few_class_examples"})
            continue
        share_g, share_u = ng / n_g, nu / n_u
        ratio = share_u / max(share_g, 1e-12)
        Gc = normalize(np.asarray([r["open_ai_embeddings"] for r in crag if r.get("class") == cls]))
        Uc = normalize(np.asarray([r["open_ai_embeddings"] for r in analysis if r.get("class") == cls]))
        # Either use the legacy global-neighbor geometry or compare each class
        # with its own class CRAG neighbors; both modes are reported distinctly.
        if geometry_scope not in {"same_class", "all_crag"}:
            raise ValueError("geometry_scope must be 'same_class' or 'all_crag'")
        if geometry_scope == "all_crag":
            reference = normalize(np.asarray([r["open_ai_embeddings"] for r in crag]))
        else:
            reference = Gc
        cos = Uc @ reference.T
        dists = np.sqrt(np.maximum(2.0 - 2.0 * cos.max(axis=1), 0.0))
        mean_dist = float(dists.mean())
        share_gap = share_u - share_g
        threshold = crag_loo_p90.get(cls) if isinstance(crag_loo_p90, dict) else crag_loo_p90
        if threshold is None:
            rows.append({
                "class": cls, "n_crag": ng, "n_analysis": nu,
                "share_crag": share_g, "share_analysis": share_u,
                "share_ratio": ratio, "share_excess": share_gap,
                "mean_analysis_nn_dist": mean_dist,
                "crag_loo_p90_threshold": None,
                "share_rule_pass": bool(ratio >= SHARE_RATIO and share_gap >= MIN_SHARE_EXCESS),
                "geometry_rule_pass": None, "underrepresented": None,
                "status": "insufficient_data",
                "reason": "missing_class_specific_crag_loo_threshold",
                "geometry_scope": geometry_scope,
            })
            continue
        ok_share = ratio >= SHARE_RATIO and share_gap >= MIN_SHARE_EXCESS
        ok_geometry = mean_dist > threshold
        rows.append({
            "class": cls, "n_crag": ng, "n_analysis": nu,
            "share_crag": share_g, "share_analysis": share_u,
            "share_ratio": ratio, "share_excess": share_gap,
            "mean_analysis_nn_dist": mean_dist,
            "crag_loo_p90_threshold": threshold,
            "share_rule_pass": bool(ok_share), "geometry_rule_pass": bool(ok_geometry),
            "underrepresented": bool(ok_share and ok_geometry),
            "status": "evaluated",
            "geometry_scope": geometry_scope,
            "reason": "both_rules_pass" if ok_share and ok_geometry else "one_or_more_rules_failed",
        })
    under = [r["class"] for r in rows if r["underrepresented"]]
    # Category quotas are proportional to positive excess prevalence in U over G.
    weights = {r["class"]: max(r.get("share_excess", 0.0), 0.0)
               for r in rows if r["class"] in under}
    total = sum(weights.values())
    quotas = {c: w / total for c, w in weights.items()} if total else {}
    return {
        "rule": {"share_ratio_min": SHARE_RATIO,
                 "share_excess_min": MIN_SHARE_EXCESS,
                 "min_examples_each_sample": min_class_n,
                 "geometry": f"mean nearest CRAG distance for each U class > corresponding CRAG leave-one-out P90 ({geometry_scope})",
                 "insufficient_data_is_not_no_gap": True},
        "n_crag": n_g, "n_analysis": n_u,
        "underrepresented_classes": under,
        "quota_shares": quotas,
        "class_results": rows,
    }


def crag_class_loo_distance_thresholds(
    crag: list[dict], quantile: float = 0.90, min_class_n: int = MIN_CLASS_N,
) -> tuple[dict[str, float | None], dict]:
    """Compute same-class CRAG leave-one-out P90 thresholds.

    Classes below ``min_class_n`` are retained in the result with a null
    threshold, so downstream reporting can distinguish insufficient data from
    no detected gap.
    """
    classes = sorted({str(row.get("class", "uncertain")) for row in crag} - {"uncertain"})
    thresholds: dict[str, float | None] = {}
    details = {}
    for cls in classes:
        rows = [row for row in crag if str(row.get("class", "uncertain")) == cls]
        if len(rows) < max(min_class_n, 2):
            thresholds[cls] = None
            details[cls] = {"n_crag": len(rows), "status": "insufficient_data", "value": None}
            continue
        X = normalize(np.asarray([row["open_ai_embeddings"] for row in rows], dtype=np.float32))
        distances = np.empty(len(X), dtype=np.float32)
        for start in range(0, len(X), 256):
            sims = X[start:start + 256] @ X.T
            local = np.arange(sims.shape[0])
            global_idx = np.arange(start, min(start + len(local), len(X)))
            sims[local, global_idx] = -np.inf
            distances[start:start + len(local)] = np.sqrt(
                np.maximum(2.0 - 2.0 * sims.max(axis=1), 0.0)
            )
        threshold = float(np.quantile(distances, quantile))
        thresholds[cls] = threshold
        details[cls] = {
            "n_crag": len(rows), "status": "evaluated", "quantile": quantile,
            "value": threshold, "mean": float(distances.mean()),
            "median": float(np.median(distances)),
        }
    return thresholds, {"quantile": quantile, "geometry": "same-class CRAG leave-one-out nearest-neighbor distance",
                        "min_class_n": min_class_n, "classes": details}


def crag_loo_distance_threshold(crag: list[dict], quantile: float = 0.90,
                                chunk: int = 256) -> tuple[float, dict]:
    """P90 within-CRAG nearest-neighbor distance; no user reserve/control data."""
    X = normalize(np.asarray([r["open_ai_embeddings"] for r in crag]))
    distances = np.empty(len(X), dtype=np.float32)
    for start in range(0, len(X), chunk):
        sim = X[start:start + chunk] @ X.T
        global_idx = np.arange(start, min(start + chunk, len(X)))
        sim[np.arange(len(global_idx)), global_idx] = -np.inf
        distances[start:start + len(global_idx)] = np.sqrt(np.maximum(2.0 - 2.0 * sim.max(axis=1), 0.0))
    return float(np.quantile(distances, quantile)), {
        "quantile": quantile, "value": float(np.quantile(distances, quantile)),
        "mean": float(distances.mean()), "median": float(np.median(distances)),
        "n": len(distances),
    }


def allocate_quotas(gap_result: dict, budget: int, available_by_class: dict[str, int]) -> dict[str, int]:
    """Largest-remainder quotas proportional to positive user-vs-gold share excess."""
    weights = gap_result["quota_shares"]
    eligible = {c: share for c, share in weights.items() if available_by_class.get(c, 0) > 0}
    if not eligible:
        return {}
    total = sum(eligible.values())
    raw = {c: budget * w / total for c, w in eligible.items()}
    quota = {c: min(int(raw[c]), available_by_class[c]) for c in eligible}
    # Fill rounding/capacity leftovers iteratively by largest fractional remainder.
    while sum(quota.values()) < min(budget, sum(available_by_class[c] for c in eligible)):
        choices = [c for c in eligible if quota[c] < available_by_class[c]]
        if not choices:
            break
        c = max(choices, key=lambda x: (raw[x] - int(raw[x]), eligible[x], x))
        quota[c] += 1
        raw[c] = max(raw[c] - 1.0, 0.0)
    return quota
