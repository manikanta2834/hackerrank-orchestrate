"""Phase 6 & 7 tests: prompts, planner, critic, correction loop, and full orchestrator."""

import csv
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.orchestrator import _repair_plan_from_validation, _safe_fallback_plan, run_case
from agent.schemas import AllocationItem, ScopeRef
from agent.state import TokenUsageTracker
from tools.brief_retriever import get_client_brief
from tools.constraint_validator import check_plan
from tools.performance_query import query_performance


class TestPhase6Orchestrator(unittest.TestCase):
    def test_all_8_prompts_exist_and_have_required_sections(self) -> None:
        required_prompts = [
            "request_understanding.md",
            "campaign_analysis.md",
            "creative_inspection.md",
            "statistical_analysis.md",
            "budget_planning.md",
            "constraint_review.md",
            "independent_critic.md",
            "final_explanation.md",
        ]
        required_headers = [
            "## Role",
            "## Responsibilities",
            "## Input Structure",
            "## Expected Output Structure",
            "## Evidence Requirements",
            "## Safety Instructions",
            "## Explicit Limitations",
        ]
        for fname in required_prompts:
            p = CODE_DIR / "prompts" / fname
            self.assertTrue(p.exists(), f"Missing prompt: {fname}")
            txt = p.read_text(encoding="utf-8")
            for hdr in required_headers:
                self.assertIn(hdr, txt, f"{fname} missing section {hdr}")

    def test_run_case_01_and_case_34_full_pipeline(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        tracker = TokenUsageTracker()

        plan1, trace1 = run_case("case_01", dataset_dir=ds, tracker=tracker)
        self.assertTrue(trace1.validation_passed)
        self.assertTrue(trace1.critic_approved)
        self.assertFalse(trace1.fallback_used)
        self.assertTrue(any(c.comparison_id == "ab-test_01" for c in plan1.comparisons_json))
        self.assertTrue(any(c.status == "proposed" for c in plan1.comparisons_json))
        self.assertTrue(any(cr.reference == "00:03–00:04" for cr in plan1.creative_recommendations_json))

        plan34, trace34 = run_case("case_34", dataset_dir=ds, tracker=tracker)
        self.assertTrue(trace34.validation_passed)
        self.assertTrue(trace34.critic_approved)
        self.assertTrue(any(cr.reference == "00:04–00:07.8" for cr in plan34.creative_recommendations_json))
        self.assertEqual(tracker.total_requests, 2)

        # case_636 & case_637: test pricing feasibility ($25 per arm -> $50)
        plan636, _ = run_case("case_636", dataset_dir=ds, tracker=tracker)
        prop636 = [c for c in plan636.comparisons_json if c.status == "proposed"]
        self.assertTrue(len(prop636) >= 1)
        self.assertEqual(prop636[0].estimated_cost_usd, 50.0)
        self.assertTrue(prop636[0].fits_budget)

        plan637, _ = run_case("case_637", dataset_dir=ds, tracker=tracker)
        prop637 = [c for c in plan637.comparisons_json if c.status == "proposed"]
        self.assertTrue(len(prop637) >= 1)
        self.assertEqual(prop637[0].estimated_cost_usd, 50.0)
        self.assertFalse(prop637[0].fits_budget)

    def test_correction_loop_and_safe_fallback(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        bundle = get_client_brief("case_01", dataset_dir=ds)
        assert bundle.request is not None
        perf = query_performance(case_id="case_01", as_of=bundle.request.as_of, dataset_dir=ds)

        plan, _ = run_case("case_01", dataset_dir=ds)
        # Inject an invalid allocation (ad_13 in scope_110 fails 10% uninstall limit)
        corrupted = plan.model_copy(
            update={
                "allocations_json": plan.allocations_json
                + [AllocationItem(ad_variant_id="ad_13", scope=ScopeRef(scope_id="scope_110"), allocation_usd=10)],
                "unallocated_budget_usd": max(0.0, plan.unallocated_budget_usd - 10),
            }
        )
        val_bad = check_plan(corrupted, bundle, perf)
        self.assertFalse(val_bad.is_valid)

        repaired = _repair_plan_from_validation(corrupted, val_bad, bundle.request.budget_usd)
        val_repaired = check_plan(repaired, bundle, perf)
        self.assertTrue(val_repaired.is_valid)

        fb = _safe_fallback_plan(bundle)
        self.assertEqual(fb.allocations_json, [])
        self.assertEqual(fb.unallocated_budget_usd, bundle.request.budget_usd)
        self.assertTrue(check_plan(fb, bundle, perf).is_valid)

    def test_all_37_samples_through_orchestrator(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        with (ROOT_DIR / "dataset" / "sample_marketing_requests.csv").open(encoding="utf-8", newline="") as f:
            reqs = list(csv.DictReader(f))
        tracker = TokenUsageTracker()
        for r in reqs:
            plan, trace = run_case(r["case_id"], dataset_dir=ds, tracker=tracker)
            self.assertTrue(trace.validation_passed, f"{r['case_id']} failed validation")
            self.assertTrue(trace.critic_approved, f"{r['case_id']} rejected by critic: {trace.critic_issues}")
            self.assertEqual(len(plan.to_csv_dict()), 8)
        self.assertEqual(tracker.total_requests, 37)


if __name__ == "__main__":
    unittest.main(verbosity=2)
