from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "drift"))

from compare_reviewed_gold import compare  # noqa: E402


class ReviewedGoldComparisonTests(unittest.TestCase):
    def test_excludes_approved_source_queries_and_marks_nonindependent(self):
        rng = np.random.default_rng(5)
        crag = [{"query": f"gold {i}", "open_ai_embeddings": rng.normal(size=8).tolist()} for i in range(40)]
        source_queries = [f"source candidate {i}" for i in range(5)]
        additions = [{"id": f"d{i}", "query": f"rewritten {i}",
                      "open_ai_embeddings": rng.normal(size=8).tolist()} for i in range(5)]
        reviewed = crag + additions
        tracing = [{"query": q, "open_ai_embeddings": rng.normal(size=8).tolist()} for q in source_queries]
        tracing += [{"query": f"target {i}", "open_ai_embeddings": rng.normal(size=8).tolist()} for i in range(150)]
        drafts = [{"id": f"d{i}", "query_original": source_queries[i]} for i in range(5)]
        decisions = [{"id": f"d{i}", "verdict": "approve"} for i in range(5)]
        manifest = {"provisional_llm_judge_approvals": True,
                    "approved_ids": [f"d{i}" for i in range(5)], "n_approved_drafts": 5}
        result = compare(crag, reviewed, tracing, manifest, drafts, decisions)
        self.assertEqual(result["target_exclusion"]["approved_source_queries_found_and_removed"], 5)
        self.assertEqual(result["counts"]["tracing_target"], 150)
        self.assertFalse(result["target_exclusion"]["independent_holdout"])
        self.assertIn("not_independent_test", result["status"])

    def test_refuses_non_llm_manifest(self):
        with self.assertRaisesRegex(ValueError, "does not mark"):
            compare([], [], [], {}, [], [])


if __name__ == "__main__":
    unittest.main()
