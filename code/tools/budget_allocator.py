"""Deterministic constrained budget allocation engine."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Optional

from pydantic import BaseModel, Field

from agent.schemas import (
    AdLimit,
    AllocationItem,
    CaseScope,
    ClientBriefBundle,
    DecisionMetricItem,
    MetricStatus,
    PerformanceQueryResult,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
)
from tools.statistical_engine import (
    BlendedGuardrailResult,
    compute_blended_guardrail,
    evaluate_guardrail,
)


class CandidateEvaluation(BaseModel):
    ad_id: str
    scope_id: str
    eligible: bool
    spend_usd: float
    impressions: int
    clicks: int
    qualifying_outcomes: Optional[int] = None
    primary_value: Optional[float] = None
    primary_unit: str
    primary_status: MetricStatus
    secondary_numerator: Optional[int] = None
    secondary_denominator: Optional[int] = None
    secondary_value_pct: Optional[float] = None
    secondary_status: MetricStatus
    meets_limit: Optional[bool] = None
    outcome_settles_on: Optional[str] = None
    secondary_settles_on: Optional[str] = None
    max_allowed_spend_usd: float
    score_for_ranking: Optional[float] = None
    rejection_reasons: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)


class AllocationPlanResult(BaseModel):
    case_id: str
    budget_usd: float
    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float
    decision_metrics: list[DecisionMetricItem] = Field(default_factory=list)
    candidates: list[CandidateEvaluation] = Field(default_factory=list)
    blended_guardrail: Optional[BlendedGuardrailResult] = None
    warnings: list[str] = Field(default_factory=list)


def _resolve_ad_cap(
    ad_limits: list[AdLimit],
    scope_id: str,
    ad_id: str,
    cpo: Optional[float],
) -> tuple[Optional[float], Optional[str]]:
    matching = [lim for lim in ad_limits if lim.scope_id == scope_id and lim.ad_id == ad_id]
    if not matching:
        return (None, None)

    # Pick latest effective_on; if ties, take strictest (minimum) cap
    latest_eff = max(lim.effective_on for lim in matching)
    latest = [lim for lim in matching if lim.effective_on == latest_eff]

    caps: list[float] = []
    limit_ids: list[str] = []
    for lim in latest:
        limit_ids.append(lim.limit_id)
        if lim.max_spend_usd is not None:
            caps.append(lim.max_spend_usd)
        if lim.remaining_capacity is not None:
            if lim.remaining_capacity == 0:
                caps.append(0.0)
            elif cpo is not None and cpo > 0:
                caps.append(lim.remaining_capacity * cpo)

    return (min(caps) if caps else None, limit_ids[0] if limit_ids else None)


def _extract_per_ad_contributions(
    question: str,
    as_of: str,
    ad_limits: list[AdLimit],
) -> dict[str, float]:
    """Extract per-ad signed contribution (USD) from ad_limits.reason or request question."""
    per_ad: dict[str, float] = {}

    # 1. From ad_limits.reason (already filtered by as_of)
    for lim in ad_limits:
        m = re.search(
            r"Contribution is \$([0-9]+(?:\.[0-9]+)?)\s+per qualifying",
            lim.reason,
            flags=re.IGNORECASE,
        )
        if m:
            per_ad[lim.ad_id] = float(m.group(1))

    # 2. From question text (check effective date <= as_of if stated)
    eff_match = re.search(r"effective on (\d{4}-\d{2}-\d{2})", question)
    if not eff_match or eff_match.group(1) <= as_of:
        for m in re.finditer(
            r"\$([0-9]+(?:\.[0-9]+)?)\s+(?:per qualifying (?:unit|order)\s+)?for\s+(ad_\d+)",
            question,
            flags=re.IGNORECASE,
        ):
            per_ad[m.group(2)] = float(m.group(1))

    return per_ad


def allocate_budget(
    bundle: ClientBriefBundle,
    perf: PerformanceQueryResult,
    guardrail_margin_pct: float = 0.0,
    min_outcomes_for_funding: int = 1,
    use_uncertainty_penalty: bool = False,
) -> AllocationPlanResult:
    """Deterministically evaluate all (ad_id, scope_id) candidates and allocate budget."""
    req = bundle.request
    if req is None:
        raise ValueError("ClientBriefBundle.request is required for budget allocation")

    scope_map: dict[str, CaseScope] = {s.scope_id: s for s in bundle.scopes}
    warnings: list[str] = []

    # Group deliveries by (ad_id, scope_id), excluding peer ads
    grouped = defaultdict(list)
    for d in perf.deliveries:
        if d.ad_source == "peer":
            continue
        grouped[(d.ad_id, d.scope_id)].append(d)

    candidates: list[CandidateEvaluation] = []
    decision_metrics: list[DecisionMetricItem] = []

    outcome_val = req.outcome_value_usd or 0.0
    incentive_cost = req.incentive_cost_usd or 0.0
    per_ad_contrib = _extract_per_ad_contributions(req.question, req.as_of, bundle.ad_limits)
    is_single_reservation = (
        "full-budget alternatives" in req.question.lower()
        or "use at most one" in req.question.lower()
    )

    for (ad_id, scope_id), delivs in sorted(grouped.items()):
        scope = scope_map.get(scope_id)
        eligible = bool(scope and scope.eligible == 1)
        spend = round(sum(d.spend_usd for d in delivs), 2)
        impr = sum(d.impressions for d in delivs)
        clicks = sum(d.clicks for d in delivs)
        ev_ids: list[str] = [d.delivery_id for d in delivs]

        # Aggregate primary outcome
        out_recs = [
            o for d in delivs for o in d.outcomes if o.event == req.success_event
        ]
        ev_ids.extend(o.report_id for o in out_recs)

        pending_out_dates = [o.settles_on for o in out_recs if o.status == "pending" and o.settles_on]
        confirmed_out = [o for o in out_recs if o.status == "confirmed" and o.count is not None]

        if not out_recs:
            primary_status: MetricStatus = "unavailable"
            outcomes_total: Optional[int] = None
        elif pending_out_dates:
            primary_status = "pending"
            outcomes_total = None
        elif confirmed_out:
            primary_status = "confirmed"
            outcomes_total = sum(o.count for o in confirmed_out if o.count is not None)
        else:
            primary_status = "unavailable"
            outcomes_total = None

        # Aggregate secondary metric
        sec_recs = [
            s for d in delivs for s in d.secondary_reports if s.metric == req.secondary_metric
        ]
        ev_ids.extend(s.report_id for s in sec_recs)

        pending_sec_dates = [s.settles_on for s in sec_recs if s.status == "pending" and s.settles_on]
        confirmed_sec = [
            s for s in sec_recs
            if s.status == "confirmed" and s.numerator is not None and s.denominator is not None and s.denominator > 0
        ]

        if not sec_recs:
            sec_status: MetricStatus = "unavailable"
            sec_num: Optional[int] = None
            sec_den: Optional[int] = None
            sec_val_pct: Optional[float] = None
        elif pending_sec_dates:
            sec_status = "pending"
            sec_num = None
            sec_den = None
            sec_val_pct = None
        elif confirmed_sec:
            sec_status = "confirmed"
            sec_num = sum(s.numerator for s in confirmed_sec if s.numerator is not None)
            sec_den = sum(s.denominator for s in confirmed_sec if s.denominator is not None)
            sec_val_pct = round(100.0 * sec_num / sec_den, 2) if sec_den > 0 else None
        else:
            sec_status = "unavailable"
            sec_num = None
            sec_den = None
            sec_val_pct = None

        meets_limit = (
            evaluate_guardrail(sec_val_pct, req.secondary_operator, req.secondary_limit_pct, margin_pct=0.0)
            if sec_status == "confirmed"
            else None
        )

        # Compute primary metric value & unit
        cpo: Optional[float] = None
        if outcomes_total is not None and outcomes_total > 0:
            cpo = spend / outcomes_total

        if req.objective == "cost_per_outcome":
            primary_unit = "USD"
            if primary_status == "confirmed" and (outcomes_total is None or outcomes_total == 0):
                primary_value = None
                primary_status = "unavailable"
            elif primary_status == "confirmed" and cpo is not None:
                primary_value = round(cpo, 2)
            else:
                primary_value = None
        elif req.objective == "net_value":
            primary_unit = "USD"
            unit_ov = per_ad_contrib.get(ad_id, outcome_val)
            net_unit_val = unit_ov - incentive_cost
            if primary_status == "confirmed" and outcomes_total is not None:
                primary_value = round(net_unit_val * outcomes_total - spend, 2)
            else:
                primary_value = None
        else:  # max_confirmed_outcomes
            primary_unit = "count"
            primary_value = float(outcomes_total) if (primary_status == "confirmed" and outcomes_total is not None) else None

        # Resolve spend caps
        scope_cap = scope.max_spend_usd if (scope and scope.max_spend_usd is not None) else req.budget_usd
        ad_cap, limit_id = _resolve_ad_cap(bundle.ad_limits, scope_id, ad_id, cpo)
        if limit_id:
            ev_ids.append(limit_id)

        max_allowed = req.budget_usd
        if not eligible:
            max_allowed = 0.0
        else:
            max_allowed = min(max_allowed, scope_cap)
            if ad_cap is not None:
                max_allowed = min(max_allowed, ad_cap)
        max_allowed = round(max(0.0, max_allowed), 2)

        # Rejection checks
        reasons: list[str] = []
        if not eligible:
            reasons.append("scope_ineligible")
        if max_allowed <= 0:
            reasons.append("zero_spend_cap")
        if primary_status != "confirmed":
            reasons.append(f"primary_{primary_status}")
        elif outcomes_total is not None and outcomes_total < min_outcomes_for_funding:
            reasons.append("insufficient_outcomes")
        if sec_status != "confirmed":
            reasons.append(f"secondary_{sec_status}")
        elif meets_limit is False:
            reasons.append("guardrail_failed")
        elif guardrail_margin_pct > 0 and not evaluate_guardrail(
            sec_val_pct, req.secondary_operator, req.secondary_limit_pct, margin_pct=guardrail_margin_pct
        ):
            reasons.append("guardrail_margin_failed")

        # Ranking score (higher is better)
        score: Optional[float] = None
        if not reasons and outcomes_total is not None and spend > 0:
            eff_outcomes = float(outcomes_total)
            if use_uncertainty_penalty and outcomes_total > 0:
                # Conservative lower bound on outcomes: k - 0.5*sqrt(k)
                eff_outcomes = max(0.1, outcomes_total - 0.5 * math.sqrt(outcomes_total))
            if req.objective == "cost_per_outcome":
                # Higher outcomes per dollar <=> lower CPO
                score = eff_outcomes / spend
            elif req.objective == "net_value":
                unit_ov = per_ad_contrib.get(ad_id, outcome_val)
                net_unit_val = unit_ov - incentive_cost
                if is_single_reservation:
                    res_price = min(req.budget_usd, max_allowed)
                    proj_outcomes = math.floor(res_price * (eff_outcomes / spend))
                    net_c = net_unit_val * proj_outcomes - res_price
                    if net_c <= 0:
                        reasons.append("non_positive_net_value")
                    else:
                        score = net_c / res_price if res_price > 0 else None
                else:
                    net_c = net_unit_val * eff_outcomes - spend
                    if net_c <= 0:
                        reasons.append("non_positive_net_value")
                    else:
                        score = net_c / spend
            else:  # max_confirmed_outcomes
                score = eff_outcomes / spend

        cand = CandidateEvaluation(
            ad_id=ad_id,
            scope_id=scope_id,
            eligible=eligible,
            spend_usd=spend,
            impressions=impr,
            clicks=clicks,
            qualifying_outcomes=outcomes_total,
            primary_value=primary_value,
            primary_unit=primary_unit,
            primary_status=primary_status,
            secondary_numerator=sec_num,
            secondary_denominator=sec_den,
            secondary_value_pct=sec_val_pct,
            secondary_status=sec_status,
            meets_limit=meets_limit,
            outcome_settles_on=max(pending_out_dates) if pending_out_dates else None,
            secondary_settles_on=max(pending_sec_dates) if pending_sec_dates else None,
            max_allowed_spend_usd=max_allowed,
            score_for_ranking=score,
            rejection_reasons=reasons,
            evidence_ids=sorted(set(ev_ids)),
        )
        candidates.append(cand)

        if scope is not None:
            decision_metrics.append(
                DecisionMetricItem(
                    ad_variant_id=ad_id,
                    scope=ScopeRef(scope_id=scope_id),
                    spend_usd=spend,
                    qualifying_outcomes=outcomes_total,
                    primary=PrimaryMetric(
                        name=req.objective,
                        value=primary_value,
                        unit=primary_unit,
                        status=primary_status,
                    ),
                    secondary=SecondaryMetric(
                        name=req.secondary_metric,
                        value=sec_val_pct,
                        unit="percent",
                        status=sec_status,
                        operator=req.secondary_operator,
                        limit=req.secondary_limit_pct,
                        meets_limit=meets_limit,
                        numerator=sec_num,
                        denominator=sec_den,
                    ),
                )
            )

    # Greedy constrained allocation in ranked order
    fundable = [c for c in candidates if not c.rejection_reasons and c.score_for_ranking is not None]
    fundable.sort(key=lambda c: (-c.score_for_ranking, c.ad_id, c.scope_id))  # type: ignore[operator]

    remaining_budget = round(req.budget_usd, 2)
    remaining_scope_cap: dict[str, float] = {
        s.scope_id: (s.max_spend_usd if s.max_spend_usd is not None else req.budget_usd)
        for s in bundle.scopes
        if s.eligible == 1
    }
    allocations: list[AllocationItem] = []
    blended_items: list[tuple[int, int, float]] = []

    for cand in fundable:
        if remaining_budget <= 0:
            break
        scope_rem = remaining_scope_cap.get(cand.scope_id, 0.0)
        alloc_amt = round(min(remaining_budget, scope_rem, cand.max_allowed_spend_usd), 2)
        if alloc_amt <= 0:
            continue

        # Verify blended guardrail with this candidate added
        weight = (alloc_amt / cand.spend_usd) if cand.spend_usd > 0 else 1.0
        assert cand.secondary_numerator is not None and cand.secondary_denominator is not None
        trial_items = blended_items + [(cand.secondary_numerator, cand.secondary_denominator, weight)]
        trial_blend = compute_blended_guardrail(
            trial_items, req.secondary_operator, req.secondary_limit_pct, margin_pct=guardrail_margin_pct
        )
        if trial_blend.meets_limit is False:
            warnings.append(
                f"Skipped ({cand.ad_id}, {cand.scope_id}) because blended guardrail would fail."
            )
            continue

        alloc_val: int | float = int(alloc_amt) if float(alloc_amt).is_integer() else alloc_amt
        allocations.append(
            AllocationItem(
                ad_variant_id=cand.ad_id,
                scope=ScopeRef(scope_id=cand.scope_id),
                allocation_usd=alloc_val,
            )
        )
        blended_items = trial_items
        remaining_budget = round(remaining_budget - alloc_amt, 2)
        remaining_scope_cap[cand.scope_id] = round(
            remaining_scope_cap.get(cand.scope_id, 0.0) - alloc_amt, 2
        )
        if is_single_reservation:
            break

    final_blend = (
        compute_blended_guardrail(
            blended_items, req.secondary_operator, req.secondary_limit_pct, margin_pct=0.0
        )
        if blended_items
        else None
    )

    if not allocations and req.budget_usd > 0:
        warnings.append("No eligible, confirmed, guardrail-passing candidate; budget left unallocated.")

    return AllocationPlanResult(
        case_id=req.case_id,
        budget_usd=req.budget_usd,
        allocations=allocations,
        unallocated_budget_usd=max(0.0, remaining_budget),
        decision_metrics=decision_metrics,
        candidates=candidates,
        blended_guardrail=final_blend,
        warnings=warnings,
    )
