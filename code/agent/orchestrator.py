"""Hybrid Agent Orchestrator with validation-correction loop and safe deterministic fallback."""

from __future__ import annotations

from typing import Optional

from agent.critic import CriticVerdict, review_plan
from agent.planner import build_plan
from agent.schemas import CampaignPlanOutput, ClientBriefBundle, PerformanceQueryResult
from agent.state import AgentTraceStep, CaseTrace, TokenUsageTracker
from tools.brief_retriever import get_client_brief
from tools.budget_allocator import AllocationPlanResult, allocate_budget
from tools.constraint_validator import ValidationResult, check_plan
from tools.creative_inspector import CreativeInspectionResult, inspect_creative
from tools.performance_query import query_performance


def _repair_plan_from_validation(
    plan: CampaignPlanOutput,
    validation: ValidationResult,
    budget_usd: float,
) -> CampaignPlanOutput:
    """Deterministically remove offending allocations flagged by check_plan."""
    bad_pairs = {
        (e.ad_id, e.scope_id)
        for e in validation.errors
        if e.ad_id is not None and e.scope_id is not None
    }
    bad_scopes = {
        e.scope_id for e in validation.errors if e.code == "SCOPE_CAP_EXCEEDED" and e.scope_id
    }
    kept = [
        a
        for a in plan.allocations_json
        if (a.ad_variant_id, a.scope.scope_id) not in bad_pairs
        and a.scope.scope_id not in bad_scopes
    ]
    total = sum(a.allocation_usd for a in kept)
    if total > budget_usd:
        kept = []
        total = 0.0
    unalloc = round(max(0.0, budget_usd - total), 2)
    return plan.model_copy(
        update={
            "allocations_json": kept,
            "unallocated_budget_usd": unalloc,
        }
    )


def _safe_fallback_plan(bundle: ClientBriefBundle) -> CampaignPlanOutput:
    """Conservative safe fallback when validation fails after max correction iterations."""
    req = bundle.request
    assert req is not None
    return CampaignPlanOutput(
        case_id=req.case_id,
        allocations_json=[],
        unallocated_budget_usd=req.budget_usd,
        decision_metrics_json=[],
        creative_recommendations_json=[],
        comparisons_json=[],
        evidence_refs_json=[],
        rationale=(
            f"Safe fallback: held all ${req.budget_usd:g} unallocated because proposed "
            f"allocations did not pass deterministic constraint validation at {req.as_of}."
        ),
    )


def run_case(
    case_id: str,
    dataset_dir: str = "dataset",
    tracker: Optional[TokenUsageTracker] = None,
    use_vlm: bool = False,
    use_llm: bool = False,
    max_corrections: int = 3,
) -> tuple[CampaignPlanOutput, CaseTrace]:
    """Execute the full hybrid agent pipeline for a single case_id."""
    if tracker is not None:
        tracker.total_requests += 1

    # 1. Retrieve brief & request
    bundle: ClientBriefBundle = get_client_brief(case_id, dataset_dir=dataset_dir)
    req = bundle.request
    assert req is not None
    trace = CaseTrace(case_id=req.case_id, campaign_id=req.campaign_id, as_of=req.as_of)
    trace.steps.append(
        AgentTraceStep(
            step="1_brief",
            tool="get_client_brief",
            summary=f"Loaded {req.campaign_id} ({req.objective}, budget=${req.budget_usd}, as_of={req.as_of}).",
        )
    )

    # 2. Query performance strictly <= as_of (include peer ads if question references peer/competitor)
    q_low = req.question.lower()
    peer_brands = {a.brand.lower() for a in bundle.ads if a.ad_source == "peer" and a.brand}
    needs_peer = (
        "peer" in q_low
        or "competitor" in q_low
        or any(pb in q_low for pb in peer_brands)
    )
    perf: PerformanceQueryResult = query_performance(
        case_id=req.case_id,
        as_of=req.as_of,
        include_peer=needs_peer,
        dataset_dir=dataset_dir,
    )
    trace.steps.append(
        AgentTraceStep(
            step="2_performance",
            tool="query_performance",
            summary=(
                f"Retrieved {len(perf.deliveries)} deliveries, {len(perf.ab_tests)} A/B arms, "
                f"{len(perf.video_segments)} video segments (excluded {perf.excluded_future_records_count} future records)."
            ),
        )
    )

    # 3. Inspect creatives for active campaign ads (and peer ads when referenced)
    active_ad_ids = {d.ad_id for d in perf.deliveries if d.ad_source != "peer"}
    seg_by_deliv: dict[str, list] = {}
    for seg in perf.video_segments:
        seg_by_deliv.setdefault(seg.delivery_id, []).append(seg)

    creative_results: dict[str, CreativeInspectionResult] = {}
    for ad in bundle.ads:
        is_active_campaign = ad.ad_source == "campaign" and ad.ad_id in active_ad_ids
        is_referenced_peer = ad.ad_source == "peer" and needs_peer
        if not (is_active_campaign or is_referenced_peer):
            continue
        ad_segs = [
            seg
            for d in perf.deliveries
            if d.ad_id == ad.ad_id
            for seg in seg_by_deliv.get(d.delivery_id, [])
        ]
        cres = inspect_creative(
            path=ad.media_path,
            question=req.question,
            ad_record=ad,
            video_segments=ad_segs,
            dataset_dir=dataset_dir,
            use_vlm=use_vlm,
        )
        creative_results[ad.ad_id] = cres
        if tracker is not None and cres.vlm_used and not cres.cache_hit:
            tracker.record_call(
                "google",
                cres.model_name or "gemini-3.1-flash-lite",
                cres.input_tokens,
                cres.output_tokens,
            )

    trace.steps.append(
        AgentTraceStep(
            step="3_creatives",
            tool="inspect_creative",
            summary=f"Inspected {len(creative_results)} active campaign creatives.",
        )
    )

    # 4. Deterministic constrained allocation
    alloc_res: AllocationPlanResult = allocate_budget(bundle, perf)
    trace.steps.append(
        AgentTraceStep(
            step="4_allocate",
            tool="allocate_budget",
            summary=(
                f"Allocated ${req.budget_usd - alloc_res.unallocated_budget_usd:g} across "
                f"{len(alloc_res.allocations)} placement(s); unallocated=${alloc_res.unallocated_budget_usd:g}."
            ),
        )
    )

    # 5. Build plan + validation/correction loop (up to max_corrections)
    plan = build_plan(
        bundle=bundle,
        perf=perf,
        alloc_res=alloc_res,
        creative_results=creative_results,
        tracker=tracker,
        use_llm=use_llm,
    )

    validation = check_plan(plan, bundle, perf)
    attempts = 1
    while not validation.is_valid and attempts < max_corrections:
        plan = _repair_plan_from_validation(plan, validation, req.budget_usd)
        validation = check_plan(plan, bundle, perf)
        attempts += 1

    trace.validation_attempts = attempts
    trace.validation_passed = validation.is_valid
    if not validation.is_valid:
        plan = _safe_fallback_plan(bundle)
        validation = check_plan(plan, bundle, perf)
        trace.fallback_used = True
        trace.validation_passed = validation.is_valid

    trace.steps.append(
        AgentTraceStep(
            step="5_validate",
            tool="check_plan",
            summary=f"Validation passed={validation.is_valid} in {attempts} attempt(s); fallback={trace.fallback_used}.",
        )
    )

    # 6. Independent Critic review
    verdict: CriticVerdict = review_plan(
        plan=plan,
        bundle=bundle,
        perf=perf,
        alloc_res=alloc_res,
        validation=validation,
        creative_results=creative_results,
    )
    trace.critic_approved = verdict.approved
    trace.critic_issues = verdict.issues
    trace.steps.append(
        AgentTraceStep(
            step="6_critic",
            tool="review_plan",
            summary=f"Critic approved={verdict.approved}; checks={verdict.checks_passed}.",
        )
    )

    return (plan, trace)
