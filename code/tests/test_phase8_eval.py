"""Phase 8 tests: 3-layer evaluator, 8 adversarial scenarios, and ablation experiments."""

import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.orchestrator import run_case
from eval.ablation import run_ablations
from eval.adversarial_tests import run_adversarial_suite
from eval.evaluate import evaluate_case
from tools.brief_retriever import get_client_brief
from tools.budget_allocator import allocate_budget
from tools.performance_query import query_performance


class TestPhase8Eval(unittest.TestCase):
    def test_adversarial_suite_all_8_pass(self) -> None:
        results = run_adversarial_suite(dataset_dir=str(ROOT_DIR / "dataset"))
        self.assertEqual(len(results), 8)
        for r in results:
            self.assertTrue(r.passed, f"Adversarial test {r.name} failed: {r.detail}")

    def test_3_layer_evaluate_case(self) -> None:
        ds = str(ROOT_DIR / "dataset")
        for cid in ("case_01", "case_13", "case_34", "case_36", "case_59"):
            plan, trace = run_case(cid, dataset_dir=ds)
            b = get_client_brief(cid, dataset_dir=ds)
            assert b.request is not None
            p = query_performance(case_id=cid, as_of=b.request.as_of, dataset_dir=ds)
            alloc = allocate_budget(b, p)
            verdict = evaluate_case(plan, trace, b, p, alloc)
            self.assertEqual(verdict.verdict, "PASS", f"{cid}: {verdict.reason}")

    def test_ablation_experiments(self) -> None:
        abls = run_ablations(dataset_dir=str(ROOT_DIR / "dataset"))
        by_name = {a.variant: a for a in abls}
        full = by_name["full_hybrid_system"]
        no_val = by_name["without_validator_and_guardrail"]
        self.assertEqual(full.allocation_exact_matches, 37)
        self.assertEqual(full.constraint_pass_count, 37)
        self.assertGreater(full.creative_recs_count, 0)
        self.assertGreater(full.allocation_exact_matches, no_val.allocation_exact_matches)
        self.assertGreater(full.constraint_pass_count, no_val.constraint_pass_count)


if __name__ == "__main__":
    unittest.main(verbosity=2)
