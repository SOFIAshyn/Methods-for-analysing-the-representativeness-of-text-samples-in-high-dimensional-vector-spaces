from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ReportSplitSummaryTests(unittest.TestCase):
    def test_report_cli_creates_versioned_report_and_summary(self):
        source = ROOT / "report" / "augmentation_class_gap_corrected_v3"
        summary = ROOT / "report" / "augmentation_class_gap_split_summary_v2.json"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "report"
            cmd = [sys.executable, str(ROOT / "src/augmentation/report.py"),
                   "--input-dir", str(source), "--output-dir", str(out),
                   "--split-summary", str(summary), "--presentation-summary"]
            subprocess.run(cmd, check=True, cwd=ROOT, capture_output=True, text=True)
            self.assertTrue((out / "tables/results_by_budget.csv").exists())
            self.assertTrue((out / "tables/paired_random_deltas.csv").exists())
            self.assertTrue((out / "figures/augmentation_metrics.png").exists())
            self.assertTrue((out / "figures/coverage_across_splits.png").exists())
            text = (out / "augmentation_conclusion_for_review.md").read_text()
            self.assertIn("not population confidence intervals", text)


if __name__ == "__main__":
    unittest.main()
