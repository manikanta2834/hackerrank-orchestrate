"""Phase 3 tests: statistical engine, blended guardrail, and deterministic budget allocator."""

import csv
import json
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from tools.brief_retriever import get_client_brief
from tools.budget_allocator import allocate_budget
from tools.performance_query import query_performance
from tools.statistical_engine import (
    VariantInput,
    bayesian_prob_b_better,
    compare_variants,
    compute_blended_guardrail,
    wilson_interval,
)


class TestPhase3StatsAndAllocator(unittest.TestCase):
    def test_wilson_and_bayesian_and_compare_variants(self) -> None:
        lo, hi = wilson_interval(3, 25)
        self.assertGreater(lo, 0.0)
        self.assertLess(hi, 1.0)
        self.assertLess(lo, 0.12)
        self.assertGreater(hi, 0.12)

        # Tiny sample warning
        a = VariantInput(label="arm_a", spend_usd=30, qualifying_outcomes=3, clicks=15, secondary_numerator=1, secondary_denominator=5)
        b = VariantInput(label="arm_b", spend_usd=30, qualifying_outcomes=4, clicks=16, secondary_numerator=2, secondary_denominator=6)
        cmp_sec = compare_variants(a, b, metric="secondary_rate")
        self.assertEqual(cmp_sec.evidence_sufficiency, "insufficient")
        self.assertTrue(len(cmp_sec.uncertainty_warnings) >= 1)

        # Sufficient sample
        p_b = bayesian_prob_b_better(10, 100, 30, 100, lower_is_better=False)
        self.assertGreater(p_b, 0.99)

    def test_blended_guardrail_never_averages_percentages(self) -> None:
        # 1/10 (10%) and 1/100 (1%) -> blended = 2/110 = 1.818%, NOT (10+1)/2 = 5.5%
        res = compute_blended_guardrail([(1, 10, 1.0), (1, 100, 1.0)], "<=", 5.0)
        self.assertAlmostEqual(res.blended_rate_pct or 0.0, 1.8182, places=3)
        self.assertTrue(res.meets_limit)

    def test_allocate_budget_case_01_matches_sample_output(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        bundle = get_client_brief("case_01", dataset_dir=ds)
        assert bundle.request is not None
        perf = query_performance(case_id="case_01", as_of=bundle.request.as_of, dataset_dir=ds)
        plan = allocate_budget(bundle, perf)

        got = {(a.ad_variant_id, a.scope.scope_id): a.allocation_usd for a in plan.allocations}
        self.assertEqual(got, {("ad_12", "scope_110"): 55, ("ad_13", "scope_29"): 110})
        self.assertEqual(plan.unallocated_budget_usd, 15.0)

    def test_allocate_budget_case_13_leaves_all_unallocated(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        bundle = get_client_brief("case_13", dataset_dir=ds)
        assert bundle.request is not None
        perf = query_performance(case_id="case_13", as_of=bundle.request.as_of, dataset_dir=ds)
        plan = allocate_budget(bundle, perf)
        self.assertEqual(plan.allocations, [])
        self.assertEqual(plan.unallocated_budget_usd, 200.0)

    def test_allocate_budget_against_all_37_samples(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        with (ROOT_DIR / "dataset" / "sample_output.csv").open(encoding="utf-8", newline="") as f:
            expected_rows = list(csv.DictReader(f))

        exact_matches = 0
        mismatches = []
        for row in expected_rows:
            cid = row["case_id"]
            bundle = get_client_brief(cid, dataset_dir=ds)
            assert bundle.request is not None
            perf = query_performance(case_id=cid, as_of=bundle.request.as_of, dataset_dir=ds)
            plan = allocate_budget(bundle, perf)

            got = {(a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd) for a in plan.allocations}
            exp = {(a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"]) for a in json.loads(row["allocations_json"])}
            if got == exp and abs(plan.unallocated_budget_usd - float(row["unallocated_budget_usd"])) < 1e-6:
                exact_matches += 1
            else:
                mismatches.append((cid, got, exp))

        # Report exact match rate; assert high agreement (at least 30/37 before creative/VLM adjustments)
        if mismatches:
            print(f"\n[Phase 3 sample benchmark] Exact matches: {exact_matches}/37. Mismatches ({len(mismatches)}):")
            for cid, got, exp in mismatches[:10]:
                print(f"  {cid}: got={got}, exp={exp}")
        self.assertGreaterEqual(exact_matches, 30)

    def test_net_value_per_ad_contrib_and_single_reservation(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        # case_36: per-ad contribution in question text
        b36 = get_client_brief("case_36", dataset_dir=ds)
        assert b36.request is not None
        p36 = query_performance(case_id="case_36", as_of=b36.request.as_of, dataset_dir=ds)
        plan36 = allocate_budget(b36, p36)
        self.assertTrue(len(plan36.allocations) > 0)

        # case_59: per-ad contribution in ad_limits.reason + full-budget reservation
        b59 = get_client_brief("case_59", dataset_dir=ds)
        assert b59.request is not None
        p59 = query_performance(case_id="case_59", as_of=b59.request.as_of, dataset_dir=ds)
        plan59 = allocate_budget(b59, p59)
        self.assertLessEqual(len(plan59.allocations), 1)
        if plan59.allocations:
            self.assertEqual(plan59.allocations[0].allocation_usd, 135)


if __name__ == "__main__":
    unittest.main(verbosity=2)
