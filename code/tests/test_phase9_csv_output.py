"""Phase 9 tests: validate generated output.csv, evaluation.md, usage_report.md, and traces."""

import csv
import json
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.schemas import CampaignPlanOutput


class TestPhase9OutputArtifacts(unittest.TestCase):
    def test_output_csv_schema_and_500_rows(self) -> None:
        out_csv = ROOT_DIR / "output.csv"
        self.assertTrue(out_csv.exists(), "Root output.csv does not exist")

        raw_bytes = out_csv.read_bytes()
        self.assertNotIn(b"\r\n", raw_bytes, "output.csv must use LF line endings")

        with (ROOT_DIR / "dataset" / "output.csv").open(encoding="utf-8", newline="") as f:
            expected_header = next(csv.reader(f))

        with (ROOT_DIR / "dataset" / "marketing_requests.csv").open(encoding="utf-8", newline="") as f:
            expected_case_ids = [r["case_id"] for r in csv.DictReader(f)]

        with out_csv.open(encoding="utf-8", newline="") as f:
            reader = csv.reader(f)
            actual_header = next(reader)
            self.assertEqual(actual_header, expected_header)

        with out_csv.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 500)
        self.assertEqual([r["case_id"] for r in rows], expected_case_ids)

        for r in rows:
            plan = CampaignPlanOutput(
                case_id=r["case_id"],
                allocations_json=json.loads(r["allocations_json"]),
                unallocated_budget_usd=float(r["unallocated_budget_usd"]),
                decision_metrics_json=json.loads(r["decision_metrics_json"]),
                creative_recommendations_json=json.loads(r["creative_recommendations_json"]),
                comparisons_json=json.loads(r["comparisons_json"]),
                evidence_refs_json=json.loads(r["evidence_refs_json"]),
                rationale=r["rationale"],
            )
            self.assertEqual(plan.case_id, r["case_id"])

    def test_evaluation_reports_and_traces_exist(self) -> None:
        eval_md = CODE_DIR / "evaluation" / "evaluation.md"
        usage_md = CODE_DIR / "evaluation" / "usage_report.md"
        traces_jsonl = CODE_DIR / "evaluation" / "traces" / "scored_traces.jsonl"

        self.assertTrue(eval_md.exists())
        self.assertTrue(usage_md.exists())
        self.assertTrue(traces_jsonl.exists())

        eval_txt = eval_md.read_text(encoding="utf-8")
        self.assertIn("**PASS:** 500", eval_txt)
        self.assertIn("**FAIL:** 0", eval_txt)

        usage_txt = usage_md.read_text(encoding="utf-8")
        self.assertIn("**Requests Processed:** 500", usage_txt)

        trace_lines = traces_jsonl.read_text(encoding="utf-8").strip().splitlines()
        self.assertEqual(len(trace_lines), 500)


if __name__ == "__main__":
    unittest.main(verbosity=2)
