"""Layer 2: Claim grounding checks — verify IDs and metrics in plans trace to tool outputs."""

from __future__ import annotations

import re
from pydantic import BaseModel, Field

from agent.schemas import CampaignPlanOutput, ClientBriefBundle
from tools.budget_allocator import AllocationPlanResult


class GroundingCheckResult(BaseModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)


def check_grounding(
    plan: CampaignPlanOutput,
    bundle: ClientBriefBundle,
    alloc_res: AllocationPlanResult,
) -> GroundingCheckResult:
    issues: list[str] = []

    valid_ad_ids = {a.ad_id for a in bundle.ads}
    valid_scope_ids = {s.scope_id for s in bundle.scopes}

    # Check all ad_XX and scope_XX IDs mentioned in rationale exist in the case
    for ad_ref in re.findall(r"\bad_\d+\b", plan.rationale):
        if ad_ref not in valid_ad_ids:
            issues.append(f"Rationale cites unknown ad ID {ad_ref!r}.")
    for sc_ref in re.findall(r"\bscope_\d+\b", plan.rationale):
        if sc_ref not in valid_scope_ids:
            issues.append(f"Rationale cites unknown scope ID {sc_ref!r}.")

    # Check decision_metrics_json matches deterministic allocator outputs
    expected_dm = {
        (dm.ad_variant_id, dm.scope.scope_id): dm for dm in alloc_res.decision_metrics
    }
    for dm in plan.decision_metrics_json:
        key = (dm.ad_variant_id, dm.scope.scope_id)
        exp = expected_dm.get(key)
        if exp is None:
            issues.append(f"decision_metrics_json contains ungrounded pair {key}.")
            continue
        if dm.primary.value != exp.primary.value or dm.secondary.value != exp.secondary.value:
            issues.append(f"decision_metrics_json values for {key} do not match tool output.")

    return GroundingCheckResult(passed=len(issues) == 0, issues=issues)
