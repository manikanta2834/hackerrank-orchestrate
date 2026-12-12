"""Evaluation entrypoint: runs adversarial suite and ablation experiments."""

from __future__ import annotations

import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from eval.ablation import run_ablations
from eval.adversarial_tests import run_adversarial_suite


def main(dataset_dir: str = "dataset") -> int:
    print("=== Adversarial Test Suite ===")
    adv = run_adversarial_suite(dataset_dir=dataset_dir)
    for r in adv:
        status = "PASS" if r.passed else "FAIL"
        print(f"  [{status}] {r.name}: {r.detail}")

    print("\n=== Ablation Experiments (37-Sample Validation Set) ===")
    abls = run_ablations(dataset_dir=dataset_dir)
    for a in abls:
        print(
            f"  {a.variant}: matches={a.allocation_exact_matches}/{a.total_cases}, "
            f"constraints_pass={a.constraint_pass_count}/{a.total_cases}, "
            f"creative_recs={a.creative_recs_count}, proposed_tests={a.proposed_tests_count}"
        )
    return 0 if all(r.passed for r in adv) else 1


if __name__ == "__main__":
    raise SystemExit(main())
