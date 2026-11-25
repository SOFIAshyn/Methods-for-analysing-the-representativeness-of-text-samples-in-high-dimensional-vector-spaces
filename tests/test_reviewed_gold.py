from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "drift"))

from build_reviewed_gold import GATES, build_reviewed_gold  # noqa: E402


class ReviewedGoldTests(unittest.TestCase):
    def setUp(self):
        self.crag = [{
            "domain": "sports", "class": "sports", "query": "Who won the final?",
            "open_ai_embeddings": [0.1, 0.2],
        }]
        self.drafts = [{
            "id": "trace_1", "query": "What is the capital of France?",
            "class": "geography_places", "expected_answer": "Paris.",
            "sources": [{"url": "https://example.test/france"}],
            "provenance": {"needs_review": True},
        }]
        self.decisions = [{
            "id": "trace_1", "annotator": "reviewer-1", "ts": "2026-11-17T00:00:00Z",
            "verdict": "approve", **{gate: True for gate in GATES},
            "fields": {
                "query": "What is the capital of France?",
                "expected_answer": "Paris.",
                "sources": [{"url": "https://example.test/france", "why_relevant": "Official source"}],
                "class": "geography_places", "difficulty": "easy", "ambiguity": "single-answer",
            },
        }]
        self.embedded = [{
            **self.drafts[0], "open_ai_embeddings": [0.3, 0.4],
        }]

    def test_approved_valid_item_is_added_without_changing_crag(self):
        combined, summary = build_reviewed_gold(self.crag, self.drafts, self.decisions, self.embedded)
        self.assertEqual(len(combined), 2)
        self.assertEqual(combined[0], self.crag[0])
        self.assertEqual(combined[1]["open_ai_embeddings"], [0.3, 0.4])
        self.assertEqual(summary["n_approved_drafts"], 1)

    def test_llm_refusal_is_counted_and_excluded_when_other_item_approved(self):
        second_draft = {
            "id": "trace_2", "query": "What is the capital of Japan?",
            "class": "geography_places", "expected_answer": "Tokyo.",
            "sources": [{"url": "https://example.test/japan"}],
        }
        second_embedded = {**second_draft, "open_ai_embeddings": [0.5, 0.6]}
        refused = {
            "id": "trace_2", "verdict": "judge_refused", "evaluation_method": "llm_as_judge",
        }
        combined, summary = build_reviewed_gold(
            self.crag, self.drafts + [second_draft], self.decisions + [refused],
            self.embedded + [second_embedded],
        )
        self.assertEqual(len(combined), 2)
        self.assertEqual(summary["skipped"]["judge_refused"], 1)

    def test_unreviewed_records_are_not_added(self):
        with self.assertRaisesRegex(ValueError, "No approved drafts"):
            build_reviewed_gold(self.crag, self.drafts, [], self.embedded)

    def test_approval_requires_every_gate(self):
        self.decisions[0]["gate_answer"] = False
        with self.assertRaisesRegex(ValueError, "unchecked quality gates"):
            build_reviewed_gold(self.crag, self.drafts, self.decisions, self.embedded)

    def test_changed_reviewed_query_requires_matching_embedding(self):
        self.decisions[0]["fields"]["query"] = "What is France's capital?"
        with self.assertRaisesRegex(ValueError, "differs from its embedded draft"):
            build_reviewed_gold(self.crag, self.drafts, self.decisions, self.embedded)

    def test_identical_duplicate_draft_and_embedding_ids_are_collapsed(self):
        self.drafts.append({**self.drafts[0], "query_original": "same query with trailing whitespace\\n"})
        self.embedded.append({**self.embedded[0]})
        combined, summary = build_reviewed_gold(self.crag, self.drafts, self.decisions, self.embedded)
        self.assertEqual(len(combined), 2)
        self.assertEqual(summary["duplicate_draft_ids_collapsed"], 1)
        self.assertEqual(summary["duplicate_embedding_ids_collapsed"], 1)

    def test_conflicting_duplicate_ids_are_rejected(self):
        self.drafts.append({**self.drafts[0], "expected_answer": "A different answer"})
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate id"):
            build_reviewed_gold(self.crag, self.drafts, self.decisions, self.embedded)

    def test_duplicate_of_crag_is_rejected(self):
        self.decisions[0]["fields"]["query"] = " who won the final? "
        self.drafts[0]["query"] = " who won the final? "
        self.embedded[0]["query"] = " who won the final? "
        with self.assertRaisesRegex(ValueError, "duplicates a CRAG query"):
            build_reviewed_gold(self.crag, self.drafts, self.decisions, self.embedded)


if __name__ == "__main__":
    unittest.main()
