from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "drift"))

from repair_drafts import GATES, _validate, select_pilot  # noqa: E402


class RepairDraftTests(unittest.TestCase):
    def setUp(self):
        self.drafts = []
        self.judgments = []
        for i, failed in enumerate((("gate_class",), ("gate_answer",), ("gate_suit",), (), ("gate_sources",))):
            item_id = f"id-{i}"
            self.drafts.append({
                "id": item_id, "query": f"q{i}", "query_original": f"source q{i}",
                "expected_answer": f"a{i}", "class": "open", "difficulty": "medium",
                "ambiguity": "single-answer", "sources": [{"url": f"https://example.test/{i}", "why_relevant": "note"}],
            })
            self.judgments.append({"id": item_id, "verdict": "needs_more_work", "confidence": 3,
                                   **{gate: gate not in failed for gate in GATES}})

    def test_pilot_is_deterministic_and_covers_distinct_issue_types(self):
        a = select_pilot(self.drafts, self.judgments, 4, seed=42)
        b = select_pilot(self.drafts, self.judgments, 4, seed=42)
        self.assertEqual([x["draft"]["id"] for x in a], [x["draft"]["id"] for x in b])
        covered = {issue for entry in a for issue in entry["issues"]}
        self.assertGreaterEqual(len(covered), 3)

    def test_repair_must_not_change_sources(self):
        original = self.drafts[0]
        value = {
            "action": "repair_suggested",
            "fields": {"query": "revised q", "expected_answer": "a0", "class": "open",
                       "difficulty": "medium", "ambiguity": "single-answer", "sources": []},
            "changed_fields": ["query"], "reasoning": "narrower", "requires_source_verification": True,
        }
        with self.assertRaisesRegex(ValueError, "changed sources"):
            _validate(value, "id-0", original)

    def test_reported_changed_fields_must_match_actual(self):
        original = self.drafts[0]
        value = {
            "action": "repair_suggested",
            "fields": {"query": "revised q", "expected_answer": "a0", "class": "open",
                       "difficulty": "medium", "ambiguity": "single-answer", "sources": original["sources"]},
            "changed_fields": [], "reasoning": "narrower", "requires_source_verification": True,
        }
        with self.assertRaisesRegex(ValueError, "does not match"):
            _validate(value, "id-0", original)


if __name__ == "__main__":
    unittest.main()
