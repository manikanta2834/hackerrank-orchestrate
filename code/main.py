"""Main entry point: runs the hybrid marketing optimization agent on all scored requests."""

from __future__ import annotations

import argparse
import csv
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent.orchestrator import run_case
from agent.state import TokenUsageTracker
from eval.evaluate import CaseEvalVerdict, evaluate_case, write_evaluation_markdown
from tools.brief_retriever import get_client_brief
from tools.budget_allocator import allocate_budget
from tools.performance_query import query_performance

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def run_pipeline(
    dataset_dir: Path,
    output_csv: Path,
    eval_dir: Path,
    use_vlm: bool = False,
    use_llm: bool = False,
) -> tuple[int, int]:
    """Run all requests in marketing_requests.csv and write output.csv, evaluation.md, usage_report.md, and traces."""
    req_path = dataset_dir / "marketing_requests.csv"
    with req_path.open(encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))

    tracker = TokenUsageTracker()
    csv_rows: list[dict[str, object]] = []
    verdicts: list[CaseEvalVerdict] = []

    traces_dir = eval_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)
    traces_path = traces_dir / "scored_traces.jsonl"

    with traces_path.open("w", encoding="utf-8", newline="\n") as tf:
        for req_row in requests:
            cid = req_row["case_id"]
            plan, trace = run_case(
                case_id=cid,
                dataset_dir=str(dataset_dir),
                tracker=tracker,
                use_vlm=use_vlm,
                use_llm=use_llm,
            )
            csv_rows.append(plan.to_csv_dict())

            bundle = get_client_brief(cid, dataset_dir=str(dataset_dir))
            assert bundle.request is not None
            perf = query_performance(
                case_id=cid, as_of=bundle.request.as_of, dataset_dir=str(dataset_dir)
            )
            alloc_res = allocate_budget(bundle, perf)
            verdict = evaluate_case(plan, trace, bundle, perf, alloc_res)
            verdicts.append(verdict)

            tf.write(trace.model_dump_json() + "\n")

    # Write output.csv with UTF-8 and LF line endings
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(csv_rows)

    # Write evaluation/evaluation.md and evaluation/usage_report.md
    write_evaluation_markdown(verdicts, eval_dir / "evaluation.md")
    (eval_dir / "usage_report.md").write_text(tracker.to_markdown(), encoding="utf-8")

    passed = sum(1 for v in verdicts if v.verdict == "PASS")
    return (len(csv_rows), passed)


def main() -> int:
    load_dotenv(CODE_DIR / ".env")
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="HackerRank Orchestrate Dec 2026 Agent Runner")
    parser.add_argument("--dataset-dir", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--output-csv", type=Path, default=REPO_ROOT / "output.csv")
    parser.add_argument("--eval-dir", type=Path, default=CODE_DIR / "evaluation")
    parser.add_argument("--use-vlm", action="store_true", default=False)
    parser.add_argument("--use-llm", action="store_true", default=False)
    args = parser.parse_args()

    # Auto-enable VLM/LLM only if explicitly requested via CLI or env flag
    use_vlm = args.use_vlm or (os.getenv("ENABLE_VLM", "").lower() == "true")
    use_llm = args.use_llm or (os.getenv("ENABLE_LLM", "").lower() == "true")

    total, passed = run_pipeline(
        dataset_dir=args.dataset_dir,
        output_csv=args.output_csv,
        eval_dir=args.eval_dir,
        use_vlm=use_vlm,
        use_llm=use_llm,
    )
    print(f"Generated {args.output_csv} ({total} rows). Evaluation PASS={passed}/{total}.")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
