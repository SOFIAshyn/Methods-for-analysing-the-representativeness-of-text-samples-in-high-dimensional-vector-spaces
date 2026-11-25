"""Reporting helpers for shared-cluster gap experiments."""
from __future__ import annotations

import numpy as np

from .mmd import sqdist_unit


def evaluate_zero_gold_cluster(
    G: np.ndarray,
    C_cluster: np.ndarray,
    additions: np.ndarray,
    epsilons: list[float],
) -> dict:
    """Evaluate a control cluster with no original CRAG points.

    Scores geometric coverage against all original gold points and the cluster's
    selected additions. A within-cluster MMD is undefined with zero gold points
    and is intentionally not produced.
    """
    G = np.asarray(G, dtype=np.float32)
    C_cluster = np.asarray(C_cluster, dtype=np.float32)
    additions = np.asarray(additions, dtype=np.float32)
    if C_cluster.ndim != 2 or len(C_cluster) == 0:
        raise ValueError("C_cluster must be a non-empty 2-D array")
    if G.ndim != 2 or additions.ndim != 2 or G.shape[1] != C_cluster.shape[1] or additions.shape[1] != G.shape[1]:
        raise ValueError("gold, control cluster, and additions must be compatible 2-D arrays")
    full = np.vstack([G, additions]) if len(additions) else G
    nearest_sq = sqdist_unit(C_cluster, full).min(axis=1)
    nearest = np.sqrt(np.maximum(nearest_sq, 0.0))
    return {
        "n_gold_cluster": 0,
        "n_control_cluster": int(len(C_cluster)),
        "n_added_cluster": int(len(additions)),
        "mmd2_within_cluster": None,
        "coverage_reference": "all_CRAG_plus_selected_additions",
        "mean_nearest_distance": float(nearest.mean()),
        "p95_nearest_distance": float(np.quantile(nearest, .95)),
        "coverage_curve": {
            "eps": list(epsilons),
            "fraction": [float(np.mean(nearest <= eps)) for eps in epsilons],
        },
    }
