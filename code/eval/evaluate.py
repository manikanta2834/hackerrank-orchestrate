"""3-Layer Evaluator combining Evidence, Grounding, and Hard Constraint Validation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from agent.schemas import CampaignPlanOutput, ClientBriefBundle, PerformanceQueryResult
from agent.state import CaseTrace
from eval.evidence_checks import check_evidence
from eval.grounding_checks import check_grounding
from tools.budget_allocator import AllocationPlanResult
from tools.constraint_validator import check_plan


class CaseEvalVerdict(BaseModel):
    case_id: str
    verdict: Literal["PASS", "FAIL"]
    evidence_passed: bool
    grounding_passed: bool
    constraints_passed: bool
    critic_approved: bool
    reason: str
    steps_summary: list[str] = Field(default_factory=list)


def evaluate_case(
    plan: CampaignPlanOutput,
    trace: CaseTrace,
    bundle: ClientBriefBundle,
    perf: PerformanceQueryResult,
    alloc_res: AllocationPlanResult,
) -> CaseEvalVerdict:
    ev = check_evidence(plan, trace, bundle, perf)
    gr = check_grounding(plan, bundle, alloc_res)
    val = check_plan(plan, bundle, perf)

    passed = ev.passed and gr.passed and val.is_valid and trace.critic_approved
    reasons: list[str] = []
    if not ev.passed:
        reasons.append("Evidence: " + "; ".join(ev.issues))
    if not gr.passed:
        reasons.append("Grounding: " + "; ".join(gr.issues))
    if not val.is_valid:
        reasons.append("Constraints: " + "; ".join(e.code for e in val.errors))
    if not trace.critic_approved:
        reasons.append("Critic: " + "; ".join(trace.critic_issues))

    reason = (
        "All 3 evaluation layers (Evidence, Grounding, Hard Constraints) and Critic passed."
        if passed
        else " | ".join(reasons)
    )
    return CaseEvalVerdict(
        case_id=plan.case_id,
        verdict="PASS" if passed else "FAIL",
        evidence_passed=ev.passed,
        grounding_passed=gr.passed,
        constraints_passed=val.is_valid,
        critic_approved=trace.critic_approved,
        reason=reason,
        steps_summary=[f"{s.step}({s.tool})" for s in trace.steps],
    )


def write_evaluation_markdown(
    verdicts: list[CaseEvalVerdict],
    out_path: Path,
) -> None:
    total = len(verdicts)
    passed = sum(1 for v in verdicts if v.verdict == "PASS")
    failed = total - passed
    lines = [
        "# Evaluation Report",
        "",
        f"- **Total Scored Cases Evaluated:** {total}",
        f"- **PASS:** {passed}",
        f"- **FAIL:** {failed}",
        "",
        "## Per-Case Verdicts",
        "",
        "| Case ID | Verdict | Evidence | Grounding | Constraints | Critic | Reason |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for v in verdicts:
        lines.append(
            f"| {v.case_id} | {v.verdict} | {v.evidence_passed} | {v.grounding_passed} | "
            f"{v.constraints_passed} | {v.critic_approved} | {v.reason} |"
        )
    lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
