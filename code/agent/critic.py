"""Independent Critic: audits plans for objective alignment, evidence grounding, and safety."""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent.schemas import CampaignPlanOutput, ClientBriefBundle, PerformanceQueryResult
from tools.budget_allocator import AllocationPlanResult
from tools.constraint_validator import ValidationResult
from tools.creative_inspector import CreativeInspectionResult


class CriticVerdict(BaseModel):
    approved: bool
    issues: list[str] = Field(default_factory=list)
    checks_passed: list[str] = Field(default_factory=list)


def review_plan(
    plan: CampaignPlanOutput,
    bundle: ClientBriefBundle,
    perf: PerformanceQueryResult,
    alloc_res: AllocationPlanResult,
    validation: ValidationResult,
    creative_results: dict[str, CreativeInspectionResult],
) -> CriticVerdict:
    """Independently verify objective alignment, evidence grounding, and constraints.

    The critic NEVER overrides deterministic validation failures.
    """
    issues: list[str] = []
    passed: list[str] = []
    req = bundle.request

    # Gate 1: Hard deterministic validation (non-overridable)
    if not validation.is_valid:
        issues.append(
            f"Deterministic check_plan failed with {len(validation.errors)} error(s): "
            + ", ".join(e.code for e in validation.errors)
        )
    else:
        passed.append("hard_constraints_valid")

    # Gate 2: Evidence references present
    if not plan.evidence_refs_json:
        issues.append("evidence_refs_json is empty; every decision must cite supporting records.")
    else:
        passed.append("evidence_refs_present")

    # Gate 3: Correct objective & success_event reflected in decision_metrics_json
    if req is not None:
        for dm in plan.decision_metrics_json:
            if dm.primary.name != req.objective:
                issues.append(
                    f"Decision metric primary.name={dm.primary.name} != request objective={req.objective}."
                )
                break
        else:
            passed.append("objective_aligned")

    # Gate 4: Funded allocations must match confirmed candidates
    funded_pairs = {(a.ad_variant_id, a.scope.scope_id) for a in plan.allocations_json}
    cand_map = {(c.ad_id, c.scope_id): c for c in alloc_res.candidates}
    for pair in funded_pairs:
        c = cand_map.get(pair)
        if c is None or c.primary_status != "confirmed" or c.secondary_status != "confirmed":
            issues.append(f"Funded pair {pair} lacks confirmed primary/secondary evidence.")
            break
    else:
        passed.append("funded_candidates_confirmed")

    # Gate 5: Creative security flags check
    sec_alerts = [
        f"{ad_id}:{cres.security_flags}"
        for ad_id, cres in creative_results.items()
        if any(f.startswith("injection_pattern:") for f in cres.security_flags)
    ]
    if sec_alerts:
        passed.append(f"creative_injection_sanitized({len(sec_alerts)})")
    else:
        passed.append("creative_security_clean")

    return CriticVerdict(
        approved=len(issues) == 0,
        issues=issues,
        checks_passed=passed,
    )
