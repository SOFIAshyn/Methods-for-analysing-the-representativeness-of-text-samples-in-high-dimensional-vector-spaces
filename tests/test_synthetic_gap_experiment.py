from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from augmentation.synthetic_gap_experiment import run  # noqa: E402


class SyntheticGapTests(unittest.TestCase):
    def test_known_gap_benchmark_is_reproducible_and_reports_methods(self):
        a = run(seed=7, n_repeats=5, budgets=(10, 20))
        b = run(seed=7, n_repeats=5, budgets=(10, 20))
        self.assertEqual(a, b)
        self.assertEqual([x["budget"] for x in a["budgets"]], [10, 20])
        self.assertIn("combined_J", a["budgets"][0]["strategies"])
        self.assertIn("random_pool_quota", a["budgets"][0]["strategies"])
        self.assertIn("combined_J_vs_random_pool_quota", a["budgets"][0]["paired_vs_random"])
        self.assertEqual(a["epsilons"][a["epsilons"].index(0.15)], 0.15)


if __name__ == "__main__":
    unittest.main()
