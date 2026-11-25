from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "drift"))

from judge_drafts import (
    GATES, JUDGMENT_SCHEMA, JudgeRefusalError, _estimate_usd, _norm_text, _validate_judgment,
)  # noqa: E402


class JudgeDraftTests(unittest.TestCase):
    def test_refusal_has_distinct_unresolved_exception(self):
        error = JudgeRefusalError("Judge refused item sample")
        self.assertIn("sample", str(error))

    def test_norm_text_collapses_whitespace_and_case(self):
        self.assertEqual(_norm_text("  A  B\n"), "a b")
    def test_structured_output_schema_uses_supported_integer_shape(self):
        self.assertEqual(JUDGMENT_SCHEMA["properties"]["confidence"], {"type": "integer"})
        self.assertNotIn("minimum", JUDGMENT_SCHEMA["properties"]["confidence"])
        self.assertNotIn("maximum", JUDGMENT_SCHEMA["properties"]["confidence"])

    def test_valid_judgment_accepted(self):
        judgment = {
            "verdict": "approve",
            **{gate: True for gate in GATES},
            "confidence": 4,
            "reasoning": {
                "class": "Correct.", "answer": "Plausible.", "sources": "Metadata present.",
                "ambiguity": "Single answer.", "suitability": "Clear.",
            },
            "limitations": "URLs were not opened.",
        }
        self.assertEqual(_validate_judgment(judgment, "sample") ["verdict"], "approve")

    def test_approve_requires_gates_and_confidence(self):
        judgment = {
            "verdict": "approve", **{gate: True for gate in GATES}, "gate_answer": False,
            "confidence": 5,
            "reasoning": {key: "reason" for key in ("class", "answer", "sources", "ambiguity", "suitability")},
            "limitations": "URLs were not opened.",
        }
        with self.assertRaisesRegex(ValueError, "approves without passing"):
            _validate_judgment(judgment, "sample")

    def test_estimate_scales_with_record_count(self):
        row = {"id": "x", "query": "question", "expected_answer": "answer", "sources": []}
        self.assertGreater(_estimate_usd([row, row]), _estimate_usd([row]))


if __name__ == "__main__":
    unittest.main()
