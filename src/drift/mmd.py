"""Kernel Maximum Mean Discrepancy (MMD) between two embedding samples.

Implements (Gretton et al., 2012 — kernel two-sample test):

    k(x, y)   = exp( -||x - y||^2 / (2 sigma^2) )      (RBF kernel)
    MMD^2     = A_G + A_T - 2 A_GT

    A_G, A_T  - mean kernel similarity within G and within T
    A_GT      - mean kernel similarity across the two samples

Two estimators are provided:

  * biased   (non-negative, includes the diagonal terms) — used by the
    greedy selector (``greedy_select.py``);
  * unbiased (excludes the i == j terms) — used for hypothesis testing.

The bandwidth ``sigma`` defaults to the median heuristic: sigma^2 is half
the median squared distance over the pooled (normalized) sample, so the
kernel becomes exp(-||x-y||^2 / median).

A label-permutation test for H0: P_G = P_T (slide 25) is included: pool
both samples, shuffle the split, recompute unbiased MMD^2, and report the
share of permutations whose statistic reaches the observed one.

Vectors are L2-normalized first (slide "Нормування векторів"), so
||x - y||^2 = 2 (1 - cos(x, y)).

CLI:
    python3 src/drift/mmd.py [--n-perm 200] [--output PATH]

writes ``data/processed/mmd_report.json`` over the same datasets as
``measure_drift.py`` (overall + per thematic class).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .measure_drift import DATASETS, MIN_PER_SIDE, PROCESSED, load_records
except ImportError:  # run as a plain script: python3 src/drift/mmd.py
    from measure_drift import DATASETS, MIN_PER_SIDE, PROCESSED, load_records

DEFAULT_OUTPUT = PROCESSED / "mmd_report.json"
MEDIAN_SAMPLES = 2000  # pool subsample size for the median heuristic
SEED = 42


# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------

def l2_normalize(X: np.ndarray) -> np.ndarray:
    """Rows scaled to unit norm (slide "Нормування векторів")."""
    X = np.asarray(X, dtype=np.float32)
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def sqdist_unit(X: np.ndarray, Y: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """Squared Euclidean distances between rows of two unit-norm matrices.

    Uses ||x - y||^2 = 2 - 2 cos(x, y), so the cost is one matmul per chunk
    regardless of the embedding dimension.
    """
    X = np.asarray(X, dtype=np.float32)
    Y = np.asarray(Y, dtype=np.float32)
    out = np.empty((X.shape[0], Y.shape[0]), dtype=np.float32)
    for i in range(0, X.shape[0], chunk):
        g = X[i:i + chunk] @ Y.T
        out[i:i + chunk] = 2.0 - 2.0 * g
    return np.maximum(out, 0.0)


def median_heuristic(G: np.ndarray, T: np.ndarray,
                     max_samples: int = MEDIAN_SAMPLES,
                     rng: np.random.Generator | None = None) -> float:
    """sigma = sqrt(median pairwise squared distance / 2) on the pooled sample."""
    rng = rng or np.random.default_rng(SEED)
    pool = np.vstack([G, T])
    if pool.shape[0] > max_samples:
        idx = rng.choice(pool.shape[0], size=max_samples, replace=False)
        pool = pool[idx]
    sq = sqdist_unit(pool, pool)
    iu = np.triu_indices(pool.shape[0], k=1)
    med = float(np.median(sq[iu]))
    return float(np.sqrt(max(med, 1e-12) / 2.0))


def rbf_gram(X: np.ndarray, Y: np.ndarray, sigma: float, chunk: int = 1024) -> np.ndarray:
    """k(x, y) = exp(-||x - y||^2 / (2 sigma^2)); unit-norm inputs expected."""
    sq = sqdist_unit(X, Y, chunk=chunk)
    return np.exp(-sq / (2.0 * sigma * sigma)).astype(np.float32)


# ---------------------------------------------------------------------------
# MMD estimators
# ---------------------------------------------------------------------------

def mmd2_biased(G: np.ndarray, T: np.ndarray, sigma: float) -> float:
    """Non-negative estimator, includes the diagonal (kernel self-similarity)
    terms — the version on slide 19."""
    Kg = rbf_gram(G, G, sigma)
    Kt = rbf_gram(T, T, sigma)
    Kgt = rbf_gram(G, T, sigma)
    return float(Kg.mean() + Kt.mean() - 2.0 * Kgt.mean())


def mmd2_unbiased(G: np.ndarray, T: np.ndarray, sigma: float) -> float:
    """Unbiased estimator: i == j terms excluded within G and within T."""
    ng, nt = G.shape[0], T.shape[0]
    if ng < 2 or nt < 2:
        return float("nan")
    Kg = rbf_gram(G, G, sigma)
    Kt = rbf_gram(T, T, sigma)
    Kgt = rbf_gram(G, T, sigma)
    ag = (Kg.sum() - np.trace(Kg)) / (ng * (ng - 1))
    at = (Kt.sum() - np.trace(Kt)) / (nt * (nt - 1))
    return float(ag + at - 2.0 * Kgt.mean())


def permutation_test(G: np.ndarray, T: np.ndarray, sigma: float,
                     n_perm: int = 200, seed: int = SEED) -> dict:
    """Label-permutation test of H0: P_G = P_T (slide 25).

    Pools both samples, repeatedly shuffles which rows are 'gold' vs
    'tracing', recomputes the unbiased MMD^2 for each permuted split, and
    reports the share of permutations reaching the observed statistic.
    """
    rng = np.random.default_rng(seed)
    P = np.vstack([G, T])
    n = P.shape[0]
    n_g, n_t = G.shape[0], T.shape[0]
    K = rbf_gram(P, P, sigma)
    observed = mmd2_unbiased(G, T, sigma)

    base = np.zeros(n, dtype=np.float32)
    base[:n_g] = 1.0
    null = np.empty(n_perm, dtype=np.float64)
    hits = 0
    for p in range(n_perm):
        perm = rng.permutation(base)
        ug = perm                                   # 1 on the 'gold' side
        ut = 1.0 - perm                             # 1 on the 'tracing' side
        kug = K @ ug
        kut = K @ ut
        sgg = float(ug @ kug)
        stt = float(ut @ kut)
        sgt = float(ug @ kut)
        ng_i = int(round(float(ug.sum())))
        nt_i = n - ng_i
        stat = ((sgg - ng_i) / max(ng_i * (ng_i - 1), 1)
                + (stt - nt_i) / max(nt_i * (nt_i - 1), 1)
                - 2.0 * sgt / max(ng_i * nt_i, 1))
        null[p] = stat
        if stat >= observed:
            hits += 1
    p_value = (1 + hits) / (1 + n_perm)
    return {
        "observed_mmd2": observed,
        "p_value": float(p_value),
        "n_perm": n_perm,
        "null_mean": float(null.mean()),
        "null_p95": float(np.percentile(null, 95)),
        "sigma": sigma,
    }


# ---------------------------------------------------------------------------
# Convenience wrapper
# ---------------------------------------------------------------------------

def mmd_metrics(G: np.ndarray, T: np.ndarray, sigma: float | None = None) -> dict:
    """Both estimators with an auto (median-heuristic) bandwidth."""
    Gn, Tn = l2_normalize(G), l2_normalize(T)
    if sigma is None:
        sigma = median_heuristic(Gn, Tn)
    return {
        "sigma": sigma,
        "mmd2_biased": mmd2_biased(Gn, Tn, sigma),
        "mmd2_unbiased": mmd2_unbiased(Gn, Tn, sigma),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-perm", type=int, default=200,
                        help="permutations for the H0 test (0 disables it)")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    report: dict = {
        "meta": {"n_perm": args.n_perm, "median_samples": MEDIAN_SAMPLES, "seed": SEED}
    }

    for emb_name, spec in DATASETS.items():
        print(f"\n=== {emb_name} ===")
        G, y_g = load_records(spec["gold"], spec["col"])
        T, y_t = load_records(spec["tracing"], spec["col"])
        print(f"  gold n={len(G)} | tracing n={len(T)}")

        cells: dict[str, dict] = {}
        Gn, Tn = l2_normalize(G), l2_normalize(T)
        sigma_all = median_heuristic(Gn, Tn)

        entry = mmd_metrics(G, T, sigma=sigma_all)
        if args.n_perm > 0:
            entry["permutation"] = permutation_test(Gn, Tn, sigma_all, args.n_perm)
        cells["__all__"] = entry
        print(f"  __all__: mmd2_biased={entry['mmd2_biased']:.5f} "
              f"mmd2_unbiased={entry['mmd2_unbiased']:.5f} sigma={entry['sigma']:.4f}"
              + (f" p={entry['permutation']['p_value']:.4f}" if "permutation" in entry else ""))

        for c in sorted(set(y_g.tolist()) | set(y_t.tolist())):
            gi, ti = (y_g == c), (y_t == c)
            if min(int(gi.sum()), int(ti.sum())) < max(MIN_PER_SIDE, 2):
                continue
            entry = mmd_metrics(G[gi], T[ti])
            if args.n_perm > 0 and min(int(gi.sum()), int(ti.sum())) >= 2:
                entry["permutation"] = permutation_test(
                    l2_normalize(G[gi]), l2_normalize(T[ti]), entry["sigma"], args.n_perm)
            cells[c] = entry
            p_txt = f" p={entry['permutation']['p_value']:.4f}" if "permutation" in entry else ""
            print(f"  {c:28s} mmd2={entry['mmd2_unbiased']:.5f} sigma={entry['sigma']:.4f}{p_txt}")

        report[emb_name] = cells

    Path(args.output).write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
