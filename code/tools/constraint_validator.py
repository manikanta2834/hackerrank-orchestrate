"""Tool E: check_plan — deterministic constraint validator (zero LLM judgment)."""

from __future__ import annotations

from collections import defaultdict
from typing import Optional

from pydantic import BaseModel, Field

from agent.schemas import (
    CampaignPlanOutput,
    ClientBriefBundle,
    PerformanceQueryResult,
)
from tools.budget_allocator import _extract_per_ad_contributions, _resolve_ad_cap
from tools.statistical_engine import compute_blended_guardrail, evaluate_guardrail


class ValidationIssue(BaseModel):
    code: str
    field: str
    message: str
    ad_id: Optional[str] = None
    scope_id: Optional[str] = None


class ValidationResult(BaseModel):
    case_id: str
    is_valid: bool
    errors: list[ValidationIssue] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def check_plan(
    plan: CampaignPlanOutput,
    bundle: ClientBriefBundle,
    perf: PerformanceQueryResult,
) -> ValidationResult:
    """Deterministically validate a CampaignPlanOutput against all hard constraints."""
    errors: list[ValidationIssue] = []
    warnings: list[str] = []

    req = bundle.request
    if req is None:
        errors.append(
            ValidationIssue(
                code="MISSING_REQUEST",
                field="request",
                message="ClientBriefBundle.request is required for validation.",
            )
        )
        return ValidationResult(case_id=plan.case_id, is_valid=False, errors=errors)

    if plan.case_id != req.case_id:
        errors.append(
            ValidationIssue(
                code="CASE_ID_MISMATCH",
                field="case_id",
                message=f"Plan case_id {plan.case_id!r} != request case_id {req.case_id!r}.",
            )
        )

    # 1. Budget reconciliation
    total_alloc = sum(a.allocation_usd for a in plan.allocations_json)
    if total_alloc > req.budget_usd + 1e-4:
        errors.append(
            ValidationIssue(
                code="BUDGET_EXCEEDED",
                field="allocations_json",
                message=f"Total allocation ${total_alloc:.2f} exceeds budget ${req.budget_usd:.2f}.",
            )
        )
    if abs((total_alloc + plan.unallocated_budget_usd) - req.budget_usd) > 1e-2:
        errors.append(
            ValidationIssue(
                code="BUDGET_RECONCILIATION_ERROR",
                field="unallocated_budget_usd",
                message=(
                    f"allocations (${total_alloc:.2f}) + unallocated (${plan.unallocated_budget_usd:.2f}) "
                    f"!= budget (${req.budget_usd:.2f})."
                ),
            )
        )

    # Index valid ads & scopes
    ad_map = {a.ad_id: a for a in bundle.ads}
    scope_map = {s.scope_id: s for s in bundle.scopes}

    # Index performance by (ad_id, scope_id) strictly <= as_of
    grouped_delivs = defaultdict(list)
    for d in perf.deliveries:
        if perf.as_of and d.delivery_date > perf.as_of:
            errors.append(
                ValidationIssue(
                    code="FUTURE_DELIVERY_LEAK",
                    field="deliveries",
                    message=f"Delivery {d.delivery_id} date {d.delivery_date} > as_of {perf.as_of}.",
                    ad_id=d.ad_id,
                    scope_id=d.scope_id,
                )
            )
            continue
        grouped_delivs[(d.ad_id, d.scope_id)].append(d)

    is_single_res = (
        "full-budget alternatives" in req.question.lower()
        or "use at most one" in req.question.lower()
    )
    if is_single_res and len(plan.allocations_json) > 1:
        errors.append(
            ValidationIssue(
                code="MULTIPLE_RESERVATIONS",
                field="allocations_json",
                message="Request allows at most one full-budget reservation.",
            )
        )

    per_ad_contrib = _extract_per_ad_contributions(req.question, req.as_of, bundle.ad_limits)
    outcome_val = req.outcome_value_usd or 0.0
    incentive_cost = req.incentive_cost_usd or 0.0

    scope_spend: dict[str, float] = defaultdict(float)
    seen_pairs: set[tuple[str, str]] = set()
    blended_items: list[tuple[int, int, float]] = []

    for alloc in plan.allocations_json:
        ad_id = alloc.ad_variant_id
        scope_id = alloc.scope.scope_id
        amt = alloc.allocation_usd

        if (ad_id, scope_id) in seen_pairs:
            errors.append(
                ValidationIssue(
                    code="DUPLICATE_ALLOCATION",
                    field="allocations_json",
                    message=f"Duplicate allocation for ({ad_id}, {scope_id}).",
                    ad_id=ad_id,
                    scope_id=scope_id,
                )
            )
        seen_pairs.add((ad_id, scope_id))

        # Check ad validity & campaign source
        ad = ad_map.get(ad_id)
        if ad is None:
            errors.append(
                ValidationIssue(
                    code="INVALID_AD_ID",
                    field="allocations_json",
                    message=f"Ad ID {ad_id!r} does not belong to campaign {req.campaign_id}.",
                    ad_id=ad_id,
                    scope_id=scope_id,
                )
            )
            continue
        if ad.ad_source != "campaign":
            errors.append(
                ValidationIssue(
                    code="PEER_AD_FUNDED",
                    field="allocations_json",
                    message=f"Peer ad {ad_id!r} cannot receive campaign funding.",
                    ad_id=ad_id,
                    scope_id=scope_id,
                )
            )

        # Check scope validity & eligibility
        sc = scope_map.get(scope_id)
        if sc is None:
            errors.append(
                ValidationIssue(
                    code="INVALID_SCOPE_ID",
                    field="allocations_json",
                    message=f"Scope ID {scope_id!r} does not belong to {req.case_id}.",
                    ad_id=ad_id,
                    scope_id=scope_id,
                )
            )
            continue
        if sc.eligible != 1:
            errors.append(
                ValidationIssue(
                    code="INELIGIBLE_SCOPE",
                    field="allocations_json",
                    message=f"Scope {scope_id!r} is marked ineligible (eligible={sc.eligible}).",
                    ad_id=ad_id,
                    scope_id=scope_id,
                )
            )

        scope_spend[scope_id] += amt

        # Check supporting performance evidence
        delivs = grouped_delivs.get((ad_id, scope_id), [])
        if not delivs:
            errors.append(
                ValidationIssue(
                    code="UNSUPPORTED_ALLOCATION",
                    field="allocations_json",
                    message=f"No delivery performance evidence for ({ad_id}, {scope_id}) by {req.as_of}.",
                    ad_id=ad_id,
                    scope_id=scope_id,
                )
            )
            continue

        spend = sum(d.spend_usd for d in delivs)
        out_recs = [o for d in delivs for o in d.outcomes if o.event == req.success_event]
        sec_recs = [s for d in delivs for s in d.secondary_reports if s.metric == req.secondary_metric]

        if not out_recs or any(o.status != "confirmed" or o.count is None for o in out_recs):
            errors.append(
                ValidationIssue(
                    code="UNCONFIRMED_PRIMARY_OUTCOME",
                    field="allocations_json",
                    message=f"Primary outcome {req.success_event!r} is pending/unavailable for ({ad_id}, {scope_id}).",
                    ad_id=ad_id,
                    scope_id=scope_id,
                )
            )
            continue

        outcomes = sum(o.count for o in out_recs if o.count is not None)
        if outcomes <= 0:
            errors.append(
                ValidationIssue(
                    code="ZERO_OUTCOMES",
                    field="allocations_json",
                    message=f"({ad_id}, {scope_id}) has 0 confirmed {req.success_event} outcomes.",
                    ad_id=ad_id,
                    scope_id=scope_id,
                )
            )
            continue

        cpo = spend / outcomes
        ad_cap, _ = _resolve_ad_cap(bundle.ad_limits, scope_id, ad_id, cpo)
        if ad_cap is not None and amt > ad_cap + 1e-4:
            errors.append(
                ValidationIssue(
                    code="AD_LIMIT_EXCEEDED",
                    field="allocations_json",
                    message=f"Allocation ${amt:.2f} for ({ad_id}, {scope_id}) exceeds ad limit ${ad_cap:.2f}.",
                    ad_id=ad_id,
                    scope_id=scope_id,
                )
            )

        if req.objective == "net_value":
            unit_ov = per_ad_contrib.get(ad_id, outcome_val)
            if (unit_ov - incentive_cost) * outcomes - spend <= 0 and not is_single_res:
                warnings.append(
                    f"({ad_id}, {scope_id}) has non-positive historical net value."
                )

        if not sec_recs or any(
            s.status != "confirmed" or s.numerator is None or not s.denominator
            for s in sec_recs
        ):
            errors.append(
                ValidationIssue(
                    code="UNCONFIRMED_SECONDARY_METRIC",
                    field="allocations_json",
                    message=f"Secondary metric {req.secondary_metric!r} is pending/unavailable for ({ad_id}, {scope_id}).",
                    ad_id=ad_id,
                    scope_id=scope_id,
                )
            )
            continue

        num = sum(s.numerator for s in sec_recs if s.numerator is not None)
        den = sum(s.denominator for s in sec_recs if s.denominator is not None)
        rate_pct = 100.0 * num / den if den > 0 else None
        if not evaluate_guardrail(rate_pct, req.secondary_operator, req.secondary_limit_pct):
            errors.append(
                ValidationIssue(
                    code="GUARDRAIL_FAILED",
                    field="allocations_json",
                    message=(
                        f"({ad_id}, {scope_id}) secondary {req.secondary_metric}={rate_pct:.2f}% "
                        f"violates {req.secondary_operator} {req.secondary_limit_pct}%."
                    ),
                    ad_id=ad_id,
                    scope_id=scope_id,
                )
            )

        weight = (amt / spend) if spend > 0 else 1.0
        blended_items.append((num, den, weight))

    # Scope-level spend cap check
    for sid, total_sc_spend in scope_spend.items():
        sc = scope_map.get(sid)
        if sc and sc.max_spend_usd is not None and total_sc_spend > sc.max_spend_usd + 1e-4:
            errors.append(
                ValidationIssue(
                    code="SCOPE_CAP_EXCEEDED",
                    field="allocations_json",
                    message=f"Total spend ${total_sc_spend:.2f} in {sid} exceeds scope cap ${sc.max_spend_usd:.2f}.",
                    scope_id=sid,
                )
            )

    # Blended guardrail check
    if blended_items:
        blend = compute_blended_guardrail(
            blended_items, req.secondary_operator, req.secondary_limit_pct
        )
        if blend.meets_limit is False:
            errors.append(
                ValidationIssue(
                    code="BLENDED_GUARDRAIL_FAILED",
                    field="allocations_json",
                    message=(
                        f"Blended {req.secondary_metric}={blend.blended_rate_pct:.2f}% "
                        f"violates {req.secondary_operator} {req.secondary_limit_pct}%."
                    ),
                )
            )

    # Decision metrics internal consistency check
    for dm in plan.decision_metrics_json:
        sec = dm.secondary
        if sec.status == "confirmed" and sec.value is not None and sec.meets_limit is not None:
            expected_meets = evaluate_guardrail(sec.value, sec.operator, sec.limit)
            if sec.meets_limit != expected_meets:
                errors.append(
                    ValidationIssue(
                        code="DECISION_METRIC_GUARDRAIL_MISMATCH",
                        field="decision_metrics_json",
                        message=(
                            f"({dm.ad_variant_id}, {dm.scope.scope_id}) secondary meets_limit="
                            f"{sec.meets_limit} contradicts {sec.value} {sec.operator} {sec.limit}."
                        ),
                        ad_id=dm.ad_variant_id,
                        scope_id=dm.scope.scope_id,
                    )
                )

    return ValidationResult(
        case_id=plan.case_id,
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
    )
