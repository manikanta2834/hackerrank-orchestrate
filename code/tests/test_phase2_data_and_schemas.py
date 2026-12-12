"""Phase 2 tests: schemas, brief_retriever, performance_query, and sample_output validation."""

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
from tools.brief_retriever import get_client_brief, load_all_briefs, load_all_requests
from tools.performance_query import query_performance


class TestPhase2DataAndSchemas(unittest.TestCase):
    def test_load_all_30_briefs_and_537_requests(self) -> None:
        briefs = load_all_briefs(str(ROOT_DIR / "dataset"))
        self.assertEqual(len(briefs), 30)
        for i in range(1, 31):
            self.assertIn(f"campaign_{i:02d}", briefs)

        reqs = load_all_requests(str(ROOT_DIR / "dataset"))
        self.assertEqual(len(reqs), 537)  # 500 scored + 37 sample

    def test_get_client_brief_case_01(self) -> None:
        bundle = get_client_brief("case_01", dataset_dir=str(ROOT_DIR / "dataset"))
        self.assertEqual(bundle.brief.campaign_id, "campaign_03")
        self.assertIsNotNone(bundle.request)
        assert bundle.request is not None
        self.assertEqual(bundle.request.budget_usd, 180.0)
        self.assertEqual(bundle.request.objective, "cost_per_outcome")
        self.assertEqual(bundle.request.success_event, "first_fulfilled_attributed_app_order")
        self.assertEqual(bundle.request.secondary_operator, "<=")
        self.assertEqual(bundle.request.secondary_limit_pct, 10.0)
        self.assertTrue(len(bundle.scopes) > 0)
        self.assertTrue(len(bundle.ads) > 0)

    def test_query_performance_as_of_cutoff(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        res_full = query_performance(case_id="case_01", as_of="2026-06-05", dataset_dir=ds)
        self.assertTrue(len(res_full.deliveries) > 0)
        self.assertTrue(len(res_full.ab_tests) > 0)
        for d in res_full.deliveries:
            self.assertLessEqual(d.delivery_date, "2026-06-05")
            for o in d.outcomes:
                self.assertLessEqual(o.reported_on, "2026-06-05")
            for s in d.secondary_reports:
                self.assertLessEqual(s.reported_on, "2026-06-05")

        # Earlier cutoff must exclude future reports
        res_early = query_performance(case_id="case_01", as_of="2026-05-27", dataset_dir=ds)
        self.assertGreater(res_early.excluded_future_records_count, 0)
        self.assertEqual(len(res_early.ab_tests), 0)

    def test_include_peer_does_not_leak_other_campaigns(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        bundle = get_client_brief("case_01", dataset_dir=ds)
        allowed_ads = {a.ad_id for a in bundle.ads}
        res_peer = query_performance(
            case_id="case_01", as_of="2026-06-05", include_peer=True, dataset_dir=ds
        )
        for d in res_peer.deliveries:
            self.assertIn(d.ad_id, allowed_ads)

    def test_validate_all_37_sample_outputs_against_schema(self) -> None:
        sample_out = ROOT_DIR / "dataset" / "sample_output.csv"
        with sample_out.open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 37)

        for row in rows:
            plan = CampaignPlanOutput(
                case_id=row["case_id"],
                allocations_json=json.loads(row["allocations_json"]),
                unallocated_budget_usd=float(row["unallocated_budget_usd"]),
                decision_metrics_json=json.loads(row["decision_metrics_json"]),
                creative_recommendations_json=json.loads(row["creative_recommendations_json"]),
                comparisons_json=json.loads(row["comparisons_json"]),
                evidence_refs_json=json.loads(row["evidence_refs_json"]),
                rationale=row["rationale"],
            )
            csv_dict = plan.to_csv_dict()
            self.assertEqual(csv_dict["case_id"], row["case_id"])
            for col in (
                "allocations_json",
                "decision_metrics_json",
                "creative_recommendations_json",
                "comparisons_json",
                "evidence_refs_json",
            ):
                self.assertNotIn("\n", csv_dict[col])
                parsed = json.loads(csv_dict[col])
                self.assertIsInstance(parsed, list)


if __name__ == "__main__":
    unittest.main(verbosity=2)
