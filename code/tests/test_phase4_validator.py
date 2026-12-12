"""Phase 4 tests: deterministic constraint validator (check_plan)."""

import csv
import json
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.schemas import (
    AllocationItem,
    CampaignPlanOutput,
    DecisionMetricItem,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
)
from tools.brief_retriever import get_client_brief
from tools.budget_allocator import allocate_budget
from tools.constraint_validator import check_plan
from tools.performance_query import query_performance


class TestPhase4Validator(unittest.TestCase):
    def test_all_37_sample_outputs_pass_check_plan(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        with (ROOT_DIR / "dataset" / "sample_output.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))

        for row in rows:
            cid = row["case_id"]
            bundle = get_client_brief(cid, dataset_dir=ds)
            assert bundle.request is not None
            perf = query_performance(case_id=cid, as_of=bundle.request.as_of, dataset_dir=ds)
            plan = CampaignPlanOutput(
                case_id=cid,
                allocations_json=json.loads(row["allocations_json"]),
                unallocated_budget_usd=float(row["unallocated_budget_usd"]),
                decision_metrics_json=json.loads(row["decision_metrics_json"]),
                creative_recommendations_json=json.loads(row["creative_recommendations_json"]),
                comparisons_json=json.loads(row["comparisons_json"]),
                evidence_refs_json=json.loads(row["evidence_refs_json"]),
                rationale=row["rationale"],
            )
            res = check_plan(plan, bundle, perf)
            self.assertTrue(res.is_valid, f"{cid} failed check_plan: {res.errors}")

    def test_adversarial_plan_failures_caught(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        bundle = get_client_brief("case_01", dataset_dir=ds)
        assert bundle.request is not None
        perf = query_performance(case_id="case_01", as_of=bundle.request.as_of, dataset_dir=ds)

        # 1. Over budget + invalid ID
        bad_budget = CampaignPlanOutput(
            case_id="case_01",
            allocations_json=[
                AllocationItem(ad_variant_id="ad_999", scope=ScopeRef(scope_id="scope_110"), allocation_usd=250)
            ],
            unallocated_budget_usd=0,
            rationale="Invalid test plan",
        )
        res1 = check_plan(bad_budget, bundle, perf)
        codes1 = {e.code for e in res1.errors}
        self.assertFalse(res1.is_valid)
        self.assertIn("BUDGET_EXCEEDED", codes1)
        self.assertIn("INVALID_AD_ID", codes1)

        # 2. Guardrail failure (ad_13 in scope_110 has 12% > 10% uninstall rate)
        bad_guard = CampaignPlanOutput(
            case_id="case_01",
            allocations_json=[
                AllocationItem(ad_variant_id="ad_13", scope=ScopeRef(scope_id="scope_110"), allocation_usd=50)
            ],
            unallocated_budget_usd=130,
            rationale="Test guardrail failure",
        )
        res2 = check_plan(bad_guard, bundle, perf)
        self.assertFalse(res2.is_valid)
        self.assertIn("GUARDRAIL_FAILED", {e.code for e in res2.errors})

        # 3. Pending secondary report (ad_12 in scope_29 has pending uninstall report)
        bad_pending = CampaignPlanOutput(
            case_id="case_01",
            allocations_json=[
                AllocationItem(ad_variant_id="ad_12", scope=ScopeRef(scope_id="scope_29"), allocation_usd=50)
            ],
            unallocated_budget_usd=130,
            rationale="Test pending report",
        )
        res3 = check_plan(bad_pending, bundle, perf)
        self.assertFalse(res3.is_valid)
        self.assertIn("UNCONFIRMED_SECONDARY_METRIC", {e.code for e in res3.errors})

        # 4. Ineligible scope (case_03 has eligible=0) + peer ad + duplicate + reconciliation error
        b3 = get_client_brief("case_03", dataset_dir=ds)
        assert b3.request is not None
        p3 = query_performance(case_id="case_03", as_of=b3.request.as_of, dataset_dir=ds)
        inelig_scope = next(s.scope_id for s in b3.scopes if s.eligible == 0)
        peer_ad = next(a.ad_id for a in b3.ads if a.ad_source == "peer")
        bad_multi = CampaignPlanOutput(
            case_id="case_03",
            allocations_json=[
                AllocationItem(ad_variant_id=peer_ad, scope=ScopeRef(scope_id=inelig_scope), allocation_usd=10),
                AllocationItem(ad_variant_id=peer_ad, scope=ScopeRef(scope_id=inelig_scope), allocation_usd=10),
            ],
            unallocated_budget_usd=10,  # does not sum to budget
            rationale="Test peer, ineligible, duplicate, reconciliation",
        )
        res4 = check_plan(bad_multi, b3, p3)
        codes4 = {e.code for e in res4.errors}
        self.assertIn("PEER_AD_FUNDED", codes4)
        self.assertIn("INELIGIBLE_SCOPE", codes4)
        self.assertIn("DUPLICATE_ALLOCATION", codes4)
        self.assertIn("BUDGET_RECONCILIATION_ERROR", codes4)

        # 5. Decision metric meets_limit contradiction
        bad_dm = CampaignPlanOutput(
            case_id="case_01",
            allocations_json=[],
            unallocated_budget_usd=180,
            decision_metrics_json=[
                DecisionMetricItem(
                    ad_variant_id="ad_13",
                    scope=ScopeRef(scope_id="scope_110"),
                    primary=PrimaryMetric(name="cost_per_outcome", value=6.0, unit="USD", status="confirmed"),
                    secondary=SecondaryMetric(
                        name="seven_day_uninstall_rate",
                        value=12.0,
                        unit="percent",
                        status="confirmed",
                        operator="<=",
                        limit=10.0,
                        meets_limit=True,  # Contradiction!
                    ),
                )
            ],
            rationale="Test contradictory decision metric",
        )
        res5 = check_plan(bad_dm, bundle, perf)
        self.assertFalse(res5.is_valid)
        self.assertIn("DECISION_METRIC_GUARDRAIL_MISMATCH", {e.code for e in res5.errors})

    def test_all_500_allocator_plans_pass_check_plan(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        with (ROOT_DIR / "dataset" / "marketing_requests.csv").open(encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 500)

        for row in rows:
            cid = row["case_id"]
            bundle = get_client_brief(cid, dataset_dir=ds)
            assert bundle.request is not None
            perf = query_performance(case_id=cid, as_of=bundle.request.as_of, dataset_dir=ds)
            alloc_res = allocate_budget(bundle, perf)
            plan = CampaignPlanOutput(
                case_id=cid,
                allocations_json=alloc_res.allocations,
                unallocated_budget_usd=alloc_res.unallocated_budget_usd,
                decision_metrics_json=alloc_res.decision_metrics,
                rationale="Deterministic baseline plan.",
            )
            val = check_plan(plan, bundle, perf)
            self.assertTrue(val.is_valid, f"{cid} failed check_plan: {val.errors}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
