"""Regression and smoke tests for the representativeness metrics."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "drift"))

from mmd import (  # noqa: E402
    l2_normalize,
    median_heuristic,
    mmd2_biased,
    mmd2_unbiased,
    permutation_test,
)
from coverage import coverage_metrics  # noqa: E402
from greedy_select import greedy_select, split_select_test  # noqa: E402


class RepresentativenessTests(unittest.TestCase):
    def test_mmd_and_permutation_detect_distribution_shift(self):
        rng = np.random.default_rng(0)
        a = l2_normalize(rng.normal(size=(120, 24)))
        b = l2_normalize(rng.normal(size=(120, 24)))
        sigma = median_heuristic(a, b)

        self.assertGreaterEqual(mmd2_biased(a, b, sigma), -1e-7)
        self.assertLess(abs(mmd2_unbiased(a, b, sigma)), 0.03)
        same = permutation_test(a, b, sigma, n_perm=99, seed=11)
        self.assertGreater(same["p_value"], 0)
        self.assertLessEqual(same["p_value"], 1)

        shifted = l2_normalize(rng.normal(size=(120, 24)) + 1.8)
        sigma_shift = median_heuristic(a, shifted)
        different = permutation_test(a, shifted, sigma_shift, n_perm=99, seed=11)
        self.assertLess(different["p_value"], 0.05)

    def test_coverage_curve_is_monotonic_and_reports_distance_summary(self):
        rng = np.random.default_rng(1)
        g = l2_normalize(rng.normal(size=(40, 16)))
        t = l2_normalize(rng.normal(size=(35, 16)))
        result = coverage_metrics(g, t, eps_grid=[0.5, 1.0, 1.5])

        fractions = result["coverage_curve"]["fraction"]
        self.assertLessEqual(fractions[0], fractions[1])
        self.assertLessEqual(fractions[1], fractions[2])
        self.assertEqual(result["n_gold"], 40)
        self.assertEqual(result["n_target"], 35)
        self.assertLessEqual(result["mean_dist"], result["p95_dist"])
        self.assertLessEqual(result["p95_dist"], result["max_dist"])

    def test_greedy_first_choice_matches_brute_force_objective(self):
        """Regression for the former cross-kernel scaling bug in greedy_select."""
        rng = np.random.default_rng(2)
        g = l2_normalize(rng.normal(size=(18, 10)))
        t = l2_normalize(rng.normal(size=(13, 10)))
        lam = 0.7
        sigma = median_heuristic(g, t)

        result = greedy_select(g, t, budget=1, lam=lam, sigma=sigma)
        actual_idx = result["indices"][0]

        # Independently calculate J({s}) with full MMD and direct distances.
        from mmd import mmd2_biased, sqdist_unit

        objective = []
        for i in range(len(t)):
            a = np.vstack([g, t[i:i + 1]])
            d_mmd = mmd2_biased(a, t, sigma)
            nearest_sq = sqdist_unit(t, a).min(axis=1)
            q = float(nearest_sq.mean()) / 2.0
            objective.append(d_mmd + lam * q)

        self.assertEqual(actual_idx, int(np.argmin(objective)))
        self.assertAlmostEqual(result["j_curve"][-1], objective[actual_idx], delta=1e-6)

    def test_greedy_final_metrics_match_full_recalculation(self):
        rng = np.random.default_rng(3)
        g = l2_normalize(rng.normal(size=(20, 12)))
        t = l2_normalize(rng.normal(size=(16, 12)))
        lam = 0.5
        result = greedy_select(g, t, budget=4, lam=lam)

        from mmd import mmd2_biased, sqdist_unit

        a = np.vstack([g, t[result["indices"]]])
        d_mmd = mmd2_biased(a, t, result["sigma"])
        q = float(sqdist_unit(t, a).min(axis=1).mean()) / 2.0
        self.assertAlmostEqual(result["final"]["d_mmd2_scaled"], d_mmd, delta=1e-6)
        self.assertAlmostEqual(result["final"]["q_coverage"], q, delta=1e-6)
        self.assertAlmostEqual(result["final"]["j"], d_mmd + lam * q, delta=1e-6)

    def test_groupwise_split_never_leaks_conversations(self):
        records = [{"conversation_id": f"c{i // 3}", "query": str(i)} for i in range(30)]
        select, test = split_select_test(records, 0.5, np.random.default_rng(4))
        select_groups = {records[i]["conversation_id"] for i in select}
        test_groups = {records[i]["conversation_id"] for i in test}
        self.assertTrue(select_groups.isdisjoint(test_groups))
        self.assertEqual(len(select) + len(test), len(records))


if __name__ == "__main__":
    unittest.main(verbosity=2)
