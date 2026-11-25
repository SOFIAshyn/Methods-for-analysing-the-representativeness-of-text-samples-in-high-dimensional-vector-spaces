"""Local geometric coverage of the target corpus by the gold sample.

Implements slide "ЛОКАЛЬНЕ ПОКРИТТЯ" of the presentation:

    r_G(t)      = min_{g in G} ||t - g||_2          (distance to the nearest
                                                     gold representative)
    C_eps(G; T) = (1/n) sum_i 1{ r_G(t_i) <= eps }  (coverage fraction)

Reported alongside the curve: mean distance, P95 distance, and the full
C_eps curve on a grid of eps values. Methods are comparable at equal
budget b (slide "ЕКСПЕРИМЕНТИ НА ТЕКСТАХ").

Vectors are L2-normalized first, so ||x - y||_2^2 = 2 (1 - cos(x, y)) —
the identity from the slide.

CLI:
    python3 src/drift/coverage.py [--output PATH]

writes ``data/processed/coverage_report.json`` over the same datasets as
``measure_drift.py`` (overall + per thematic class).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .measure_drift import DATASETS, MIN_PER_SIDE, PROCESSED, load_records
    from .mmd import l2_normalize, sqdist_unit
except ImportError:  # run as a plain script
    from measure_drift import DATASETS, MIN_PER_SIDE, PROCESSED, load_records
    from mmd import l2_normalize, sqdist_unit

DEFAULT_OUTPUT = PROCESSED / "coverage_report.json"
EPS_GRID = [0.6, 0.8, 0.9, 1.0, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4]  # unit-norm L2; empirically mean r ≈ 1.2 for OpenAI embeddings
SEED = 42


def nearest_gold_sqdist(T: np.ndarray, G: np.ndarray, chunk: int = 1024) -> np.ndarray:
    """r_G(t)^2 for every row of T against the rows of G (unit-norm inputs)."""
    mins = np.empty(T.shape[0], dtype=np.float32)
    for i in range(0, T.shape[0], chunk):
        sq = sqdist_unit(T[i:i + chunk], G)
        mins[i:i + chunk] = sq.min(axis=1)
    return mins


def coverage_metrics(G: np.ndarray, T: np.ndarray,
                     eps_grid: list[float] | None = None) -> dict:
    """Coverage curve + summary distances for gold sample G vs corpus T."""
    eps_grid = eps_grid or EPS_GRID
    Gn, Tn = l2_normalize(G), l2_normalize(T)
    r_sq = nearest_gold_sqdist(Tn, Gn)
    r = np.sqrt(r_sq)
    return {
        "n_gold": int(G.shape[0]),
        "n_target": int(T.shape[0]),
        "mean_dist": float(r.mean()),
        "median_dist": float(np.median(r)),
        "p95_dist": float(np.percentile(r, 95)),
        "max_dist": float(r.max()),
        "coverage_curve": {
            "eps": list(eps_grid),
            "fraction": [float((r <= e).mean()) for e in eps_grid],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    report: dict = {"meta": {"eps_grid": EPS_GRID, "seed": SEED}}

    for emb_name, spec in DATASETS.items():
        print(f"\n=== {emb_name} ===")
        G, y_g = load_records(spec["gold"], spec["col"])
        T, y_t = load_records(spec["tracing"], spec["col"])
        print(f"  gold n={len(G)} | tracing n={len(T)}")

        cells: dict[str, dict] = {"__all__": coverage_metrics(G, T)}
        a = cells["__all__"]
        print(f"  __all__: mean={a['mean_dist']:.3f} p95={a['p95_dist']:.3f} "
              f"C(0.6)={a['coverage_curve']['fraction'][2]:.3f}")

        for c in sorted(set(y_g.tolist()) | set(y_t.tolist())):
            gi, ti = (y_g == c), (y_t == c)
            if min(int(gi.sum()), int(ti.sum())) < MIN_PER_SIDE:
                continue
            cell = coverage_metrics(G[gi], T[ti])
            cells[c] = cell
            print(f"  {c:28s} mean={cell['mean_dist']:.3f} p95={cell['p95_dist']:.3f}")

        report[emb_name] = cells

    Path(args.output).write_text(json.dumps(report, indent=2))
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
