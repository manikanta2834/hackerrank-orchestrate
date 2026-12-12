"""Layer 1: Evidence checks — verify required tools ran and funded placements have as_of evidence."""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent.schemas import CampaignPlanOutput, ClientBriefBundle, PerformanceQueryResult
from agent.state import CaseTrace


class EvidenceCheckResult(BaseModel):
    passed: bool
    issues: list[str] = Field(default_factory=list)


def check_evidence(
    plan: CampaignPlanOutput,
    trace: CaseTrace,
    bundle: ClientBriefBundle,
    perf: PerformanceQueryResult,
) -> EvidenceCheckResult:
    issues: list[str] = []
    req = bundle.request
    if req is None:
        return EvidenceCheckResult(passed=False, issues=["Missing request in bundle."])

    tools_called = {s.tool for s in trace.steps}
    for required_tool in ("get_client_brief", "query_performance", "allocate_budget", "check_plan"):
        if required_tool not in tools_called:
            issues.append(f"Required tool {required_tool!r} was not recorded in trace.")

    if not plan.evidence_refs_json:
        issues.append("evidence_refs_json is empty.")

    deliv_by_pair: dict[tuple[str, str], list] = {}
    for d in perf.deliveries:
        deliv_by_pair.setdefault((d.ad_id, d.scope_id), []).append(d)

    for alloc in plan.allocations_json:
        pair = (alloc.ad_variant_id, alloc.scope.scope_id)
        delivs = deliv_by_pair.get(pair, [])
        if not delivs:
            issues.append(f"Funded {pair} has no delivery records <= {req.as_of}.")
            continue
        has_out = any(
            o.event == req.success_event and o.status == "confirmed"
            for d in delivs
            for o in d.outcomes
        )
        has_sec = any(
            s.metric == req.secondary_metric and s.status == "confirmed"
            for d in delivs
            for s in d.secondary_reports
        )
        if not has_out or not has_sec:
            issues.append(f"Funded {pair} lacks confirmed primary/secondary evidence.")

    return EvidenceCheckResult(passed=len(issues) == 0, issues=issues)
