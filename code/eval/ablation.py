"""Ablation experiments on the 37-sample validation set (never hardcoded)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from pydantic import BaseModel

from agent.orchestrator import run_case
from agent.schemas import AllocationItem, CampaignPlanOutput, ScopeRef
from tools.brief_retriever import get_client_brief
from tools.budget_allocator import allocate_budget
from tools.constraint_validator import check_plan
from tools.performance_query import query_performance


class AblationResult(BaseModel):
    variant: str
    total_cases: int
    allocation_exact_matches: int
    constraint_pass_count: int
    creative_recs_count: int
    proposed_tests_count: int


def run_ablations(dataset_dir: str = "dataset") -> list[AblationResult]:
    base = Path(dataset_dir)
    with (base / "sample_output.csv").open(encoding="utf-8", newline="") as f:
        expected_rows = list(csv.DictReader(f))

    exp_allocs = {
        r["case_id"]: {
            (a["ad_variant_id"], a["scope"]["scope_id"]): float(a["allocation_usd"])
            for a in json.loads(r["allocations_json"])
        }
        for r in expected_rows
    }
    case_ids = [r["case_id"] for r in expected_rows]

    # 1. Full Hybrid System
    full_matches = 0
    full_pass = 0
    full_cre = 0
    full_prop = 0
    for cid in case_ids:
        plan, trace = run_case(cid, dataset_dir=dataset_dir)
        got = {(a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd) for a in plan.allocations_json}
        if got == exp_allocs[cid]:
            full_matches += 1
        if trace.validation_passed:
            full_pass += 1
        full_cre += len(plan.creative_recommendations_json)
        full_prop += sum(1 for c in plan.comparisons_json if c.status == "proposed")

    # 2. Without Creative / Video Segment Inspection (no creative_recs, no video-triggered tests)
    no_cre_matches = 0
    no_cre_pass = 0
    for cid in case_ids:
        b = get_client_brief(cid, dataset_dir=dataset_dir)
        assert b.request is not None
        p = query_performance(case_id=cid, as_of=b.request.as_of, dataset_dir=dataset_dir)
        alloc = allocate_budget(b, p)
        got = {(a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd) for a in alloc.allocations}
        if got == exp_allocs[cid]:
            no_cre_matches += 1
        plan = CampaignPlanOutput(
            case_id=cid,
            allocations_json=alloc.allocations,
            unallocated_budget_usd=alloc.unallocated_budget_usd,
            decision_metrics_json=alloc.decision_metrics,
            rationale="Ablation without creative inspection.",
        )
        if check_plan(plan, b, p).is_valid:
            no_cre_pass += 1

    # 3. Without Validator & Guardrail Enforcement (naive CPO-only greedy, ignoring secondary limit)
    no_val_matches = 0
    no_val_pass = 0
    for cid in case_ids:
        b = get_client_brief(cid, dataset_dir=dataset_dir)
        assert b.request is not None
        p = query_performance(case_id=cid, as_of=b.request.as_of, dataset_dir=dataset_dir)
        # Naive: pick lowest CPO eligible ad even if guardrail fails
        alloc_safe = allocate_budget(b, p)
        naive_cands = [
            c for c in alloc_safe.candidates
            if c.eligible and c.max_allowed_spend_usd > 0 and c.primary_status == "confirmed" and c.qualifying_outcomes
        ]
        naive_cands.sort(key=lambda c: (c.spend_usd / (c.qualifying_outcomes or 1)))
        rem = b.request.budget_usd
        naive_allocs = []
        for c in naive_cands[:1]:
            amt = min(rem, c.max_allowed_spend_usd)
            if amt > 0:
                naive_allocs.append(AllocationItem(ad_variant_id=c.ad_id, scope=ScopeRef(scope_id=c.scope_id), allocation_usd=amt))
                rem = round(rem - amt, 2)
        got = {(a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd) for a in naive_allocs}
        if got == exp_allocs[cid]:
            no_val_matches += 1
        plan = CampaignPlanOutput(
            case_id=cid,
            allocations_json=naive_allocs,
            unallocated_budget_usd=rem,
            rationale="Ablation without guardrail/validator.",
        )
        if check_plan(plan, b, p).is_valid:
            no_val_pass += 1

    # 4. With Statistical Uncertainty Penalty + 1% Guardrail Safety Margin
    unc_matches = 0
    unc_pass = 0
    for cid in case_ids:
        b = get_client_brief(cid, dataset_dir=dataset_dir)
        assert b.request is not None
        p = query_performance(case_id=cid, as_of=b.request.as_of, dataset_dir=dataset_dir)
        alloc = allocate_budget(b, p, guardrail_margin_pct=1.0, use_uncertainty_penalty=True)
        got = {(a.ad_variant_id, a.scope.scope_id): float(a.allocation_usd) for a in alloc.allocations}
        if got == exp_allocs[cid]:
            unc_matches += 1
        plan = CampaignPlanOutput(
            case_id=cid,
            allocations_json=alloc.allocations,
            unallocated_budget_usd=alloc.unallocated_budget_usd,
            decision_metrics_json=alloc.decision_metrics,
            rationale="Ablation with 1% guardrail safety margin & uncertainty penalty.",
        )
        if check_plan(plan, b, p).is_valid:
            unc_pass += 1

    return [
        AblationResult(
            variant="full_hybrid_system",
            total_cases=len(case_ids),
            allocation_exact_matches=full_matches,
            constraint_pass_count=full_pass,
            creative_recs_count=full_cre,
            proposed_tests_count=full_prop,
        ),
        AblationResult(
            variant="without_creative_inspection",
            total_cases=len(case_ids),
            allocation_exact_matches=no_cre_matches,
            constraint_pass_count=no_cre_pass,
            creative_recs_count=0,
            proposed_tests_count=0,
        ),
        AblationResult(
            variant="without_validator_and_guardrail",
            total_cases=len(case_ids),
            allocation_exact_matches=no_val_matches,
            constraint_pass_count=no_val_pass,
            creative_recs_count=0,
            proposed_tests_count=0,
        ),
        AblationResult(
            variant="with_uncertainty_penalty_and_1pct_margin",
            total_cases=len(case_ids),
            allocation_exact_matches=unc_matches,
            constraint_pass_count=unc_pass,
            creative_recs_count=0,
            proposed_tests_count=0,
        ),
    ]
