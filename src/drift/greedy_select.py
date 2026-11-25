"""Greedy budgeted selection of enrichment texts (slides "ОПТИМІЗАЦІЯ ДОБОРУ"
and "ЖАДІБНИЙ АЛГОРИТМ").

Given the gold sample G and a selection pool T_select, choose S ⊆ T_select,
|S| = b, minimizing

    J(S) = D_MMD(G ∪ S, T_select) + λ · Q(G ∪ S, T_select)

    D_MMD = MMD^2_biased / a       (distributional term, slide "ЯДЕРНИЙ КРИТЕРІЙ MMD")
    Q     = 1/(c·n) Σ_{t ∈ T_select} min_{x ∈ A} ||t − x||^2
                                   (mean squared nearest-representative distance)
    A = G ∪ S;  a, c > 0 — fixed component scales;  λ ≥ 0 — coverage weight.

Greedy loop (slide "ЖАДІБНИЙ АЛГОРИТМ"):

    S_0 = ∅
    s* = argmin_{s ∈ T_select \\ S_k} J(S_k ∪ {s})
    S_{k+1} = S_k ∪ {s*},  k = 0, …, b−1
    r_{A ∪ {s}}(t)^2 = min{ r_A(t)^2, ||t − s||^2 }   (incremental coverage update)

Kernel sufficient sums are reused across steps, so each step is O(n_t^2)
vectorized instead of O(n_t) full re-evaluations. Global optimality is not
guaranteed (greedy).

CLI:
    python3 src/drift/greedy_select.py --budget 200 --lam 1.0 [--t-frac 0.5]

T is split into T_select (used for selection) and T_test (held out for
independent evaluation — slide "СТАТИСТИЧНА ПЕРЕВІРКА") group-wise by
``conversation_id`` when present, so near-duplicates never straddle the split.
Writes ``data/processed/greedy_selection.json``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .measure_drift import PROCESSED, load_records
    from .mmd import l2_normalize, median_heuristic, mmd2_biased, sqdist_unit
except ImportError:  # run as a plain script
    from measure_drift import PROCESSED, load_records
    from mmd import l2_normalize, median_heuristic, mmd2_biased, sqdist_unit

GOLD_FILE = PROCESSED / "crag_domain_open_ai_embeddings_subclass.json"
TRACING_FILE = PROCESSED / "chatbot_arena_open_ai_embeddings_sample3000_subclass_en.json"
EMB_COL = "open_ai_embeddings"
DEFAULT_OUTPUT = PROCESSED / "greedy_selection.json"

SEED = 42
A_SCALE = 1.0   # 'a' — scale of the MMD component
C_SCALE = 2.0   # 'c' — scale of the coverage component (unit-norm max sq-dist = 4; 2 is a sane mid-scale)


# ---------------------------------------------------------------------------
# T_select / T_test split
# ---------------------------------------------------------------------------

def split_select_test(records: list[dict], frac: float,
                      rng: np.random.Generator) -> tuple[list[int], list[int]]:
    """Group-wise split of tracing records into T_select and T_test.

    Groups by ``conversation_id`` when present (a conversation never straddles
    the split), otherwise by row index. ``frac`` is the T_select share.
    """
    groups: dict[str, list[int]] = {}
    for i, r in enumerate(records):
        key = str(r.get("conversation_id", f"row_{i}"))
        groups.setdefault(key, []).append(i)

    keys = sorted(groups)
    rng.shuffle(keys)
    k = max(1, int(round(frac * len(keys))))
    sel = sorted(i for key in keys[:k] for i in groups[key])
    tst = sorted(i for key in keys[k:] for i in groups[key])
    return sel, tst


# ---------------------------------------------------------------------------
# Greedy selection
# ---------------------------------------------------------------------------

def greedy_select(G: np.ndarray, T_sel: np.ndarray, budget: int, lam: float,
                  sigma: float | None = None) -> dict:
    """Greedy minimization of J(S) = D_MMD + λ·Q over subsets of T_sel.

    Returns chosen indices (into T_sel), the J-trajectory, and final terms.
    """
    n_g, n_t = G.shape[0], T_sel.shape[0]
    budget = min(budget, n_t)
    if sigma is None:
        sigma = median_heuristic(G, T_sel)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)

    # --- Precomputed structures -------------------------------------------
    Kg = np.exp(-sqdist_unit(G, G) * inv_2s2).astype(np.float64)
    Kgt = np.exp(-sqdist_unit(G, T_sel) * inv_2s2).astype(np.float64)
    Ktt = np.exp(-sqdist_unit(T_sel, T_sel) * inv_2s2).astype(np.float64)
    SQtt = sqdist_unit(T_sel, T_sel).astype(np.float64)   # ||t_i - t_j||^2

    a_g = float(Kg.mean())          # A_G: constant, G is fixed

    # --- Initial state: A = G ---------------------------------------------
    sum_kt = Kgt.sum(axis=0)        # Σ_{x ∈ A} K(x, t) over A = G   (n_t,)
    w_aa = float(Kg.sum())          # Σ_{x,y ∈ A} K(x, y) over A = G
    n_a = n_g
    r_sq = sqdist_unit(T_sel, G).min(axis=1).astype(np.float64)   # r_A(t)^2

    d_mmd = (a_g + float(Ktt.mean()) - 2.0 * float(Kgt.mean())) / A_SCALE
    q_cov = float(r_sq.mean()) / C_SCALE
    j_curve = [d_mmd + lam * q_cov]

    chosen: list[int] = []
    in_s = np.zeros(n_t, dtype=bool)

    for _ in range(budget):
        # Per-candidate sufficient statistics (vectorized over all s ∈ T_sel).
        n_a1 = n_a + 1

        # a_at(s) = mean kernel over (A ∪ {s}) × T_sel, for every candidate s:
        #   (Σ_{x∈A} K(x,t) + K(s,t)) / (n_a1 · n_t)   →  (n_t s × n_t t)
        a_at = (sum_kt[None, :] + Ktt) / (n_a1 * n_t)

        # a_aa(s) = biased within-mean over A ∪ {s}:
        #   (Σ_{x,y∈A} K + 2 Σ_{x∈A} K(x,s) + K(s,s)) / n_a1^2,  K(s,s)=1
        cross = sum_kt                                   # Σ_{x∈A} K(x, s) per s
        a_aa = (w_aa + 2.0 * cross + 1.0) / (n_a1 * n_a1)

        # MMD²(A ∪ {s}, T_sel) = A_{A∪{s}} + A_T - 2 A_{A∪{s},T}.
        # Average the cross-kernel over target rows exactly once.
        a_t = float(Ktt.mean())
        d_mmd_all = (a_aa + a_t - 2.0 * a_at.mean(axis=1)) / A_SCALE

        # Coverage with candidate s added: r_new(t)^2 = min(r(t)^2, ||t-s||^2)
        r_all = np.minimum(r_sq[None, :], SQtt)          # (n_t candidates × n_t targets)
        q_all = r_all.mean(axis=1) / C_SCALE

        # Both terms use the same scaling here and in the committed J trajectory.
        j_all = d_mmd_all + lam * q_all
        j_all[in_s] = np.inf
        s_star = int(np.argmin(j_all))

        # --- Commit s_star ---------------------------------------------------
        chosen.append(s_star)
        in_s[s_star] = True
        r_sq = r_all[s_star]
        n_a = n_a1
        sum_kt = sum_kt + Ktt[s_star]
        w_aa = w_aa + 2.0 * float(cross[s_star]) + 1.0

        q_cov = float(r_sq.mean()) / C_SCALE
        a_t = float(Ktt.mean())
        a_a = w_aa / (n_a * n_a)                   # biased within-mean of A
        a_at = float(sum_kt.sum() / (n_a * n_t))   # mean kernel A × T_sel
        d_mmd = (a_a + a_t - 2.0 * a_at) / A_SCALE
        j_curve.append(d_mmd + lam * q_cov)

    return {
        "indices": chosen,
        "j_curve": j_curve,
        "sigma": sigma,
        "final": {
            "d_mmd2_scaled": d_mmd,
            "q_coverage": q_cov,
            "j": j_curve[-1],
        },
    }


# ---------------------------------------------------------------------------
# Independent evaluation on T_test
# ---------------------------------------------------------------------------

def evaluate_on_holdout(G: np.ndarray, S: np.ndarray, T_test: np.ndarray,
                        sigma: float | None = None) -> dict:
    """Independent evaluation of A = G ∪ S against the held-out T_test."""
    A = np.vstack([G, S]) if S.shape[0] else G
    if sigma is None:
        sigma = median_heuristic(A, T_test)
    r = np.sqrt(sqdist_unit(T_test, A).min(axis=1))
    return {
        "sigma": sigma,
        "mmd2_biased": mmd2_biased(A, T_test, sigma),
        "coverage": {
            "mean_dist": float(r.mean()),
            "p95_dist": float(np.percentile(r, 95)),
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--budget", type=int, default=200)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--t-frac", type=float, default=0.5,
                        help="share of tracing groups assigned to T_select")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)

    G, _ = load_records(GOLD_FILE, EMB_COL)
    tracing = json.loads(TRACING_FILE.read_text())
    Gn = l2_normalize(G)

    sel_idx, tst_idx = split_select_test(tracing, args.t_frac, rng)
    T_sel = l2_normalize(np.vstack([
        np.asarray(tracing[i][EMB_COL], dtype=np.float32) for i in sel_idx]))
    T_test = l2_normalize(np.vstack([
        np.asarray(tracing[i][EMB_COL], dtype=np.float32) for i in tst_idx]))
    print(f"G n={Gn.shape[0]} | T_select n={T_sel.shape[0]} | T_test n={T_test.shape[0]}")

    print(f"greedy selection: b={args.budget} lambda={args.lam} ...")
    res = greedy_select(Gn, T_sel, args.budget, args.lam)
    print(f"  J: {res['j_curve'][0]:.5f} -> {res['j_curve'][-1]:.5f} "
          f"(D_MMD={res['final']['d_mmd2_scaled']:.5f}, Q={res['final']['q_coverage']:.5f})")

    S = T_sel[res["indices"]]
    holdout = evaluate_on_holdout(Gn, S, T_test)
    print(f"  holdout: mmd2={holdout['mmd2_biased']:.5f} "
          f"mean_dist={holdout['coverage']['mean_dist']:.3f} "
          f"p95={holdout['coverage']['p95_dist']:.3f}")

    out = {
        "meta": {
            "budget": args.budget,
            "lam": args.lam,
            "t_frac": args.t_frac,
            "seed": SEED,
            "a_scale": A_SCALE,
            "c_scale": C_SCALE,
            "n_gold": int(Gn.shape[0]),
            "n_select": int(T_sel.shape[0]),
            "n_test": int(T_test.shape[0]),
        },
        "selected_tracing_indices": [sel_idx[i] for i in res["indices"]],
        "selected_queries": [tracing[sel_idx[i]]["query"] for i in res["indices"]],
        "j_curve": res["j_curve"],
        "final": res["final"],
        "holdout_eval": holdout,
    }
    Path(args.output).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
