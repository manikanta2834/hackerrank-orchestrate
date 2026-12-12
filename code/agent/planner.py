"""Planner agent: converts deterministic tool outputs + creative/comparison evidence into CampaignPlanOutput."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from datetime import datetime, timedelta
from typing import Optional

import requests

from agent.schemas import (
    CampaignPlanOutput,
    ClientBriefBundle,
    ComparisonItem,
    CreativeRecommendationItem,
    EvidenceRefItem,
    PerformanceQueryResult,
)
from agent.state import TokenUsageTracker
from tools.budget_allocator import AllocationPlanResult
from tools.creative_inspector import CreativeInspectionResult
from tools.statistical_engine import evaluate_guardrail


def _extract_test_feasibility(
    question: str,
    as_of: str,
    decision_deadline: str,
    available_usd: float,
) -> dict[str, object]:
    """Extract test cost and timing feasibility when the request specifies test prices/days."""
    q_low = question.lower()
    arm_prices = re.findall(
        r"\$([0-9]+(?:\.[0-9]+)?)(?:\s+of\s+media)?[\s-]+(?:per[\s-]+arm|for\s+each\s+arm|each\s+arm)",
        q_low,
    )
    one_time = re.findall(
        r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:one-time|setup|creative|editing)\s*fee",
        q_low,
    )
    est_cost: Optional[float] = None
    if arm_prices:
        est_cost = 2.0 * float(arm_prices[0]) + sum(float(x) for x in one_time)
    else:
        m_two = re.search(
            r"(?:two|both)\s+arms?\s+(?:at|cost|costs)\s+\$([0-9]+(?:\.[0-9]+)?)",
            q_low,
        )
        if m_two:
            est_cost = float(m_two.group(1)) + sum(float(x) for x in one_time)

    if est_cost is None:
        return {}

    out: dict[str, object] = {
        "estimated_cost_usd": round(est_cost, 2),
        "available_for_test_usd": round(available_usd, 2),
        "fits_budget": est_cost <= available_usd + 1e-6,
    }

    # Check timing if days are specified
    days_matches = [int(d) for d in re.findall(r"(\d+)\s+days?", q_low)]
    if days_matches:
        try:
            d_asof = datetime.strptime(as_of, "%Y-%m-%d")
            d_dead = datetime.strptime(decision_deadline, "%Y-%m-%d")
            total_days = sum(days_matches) if len(days_matches) <= 2 else max(days_matches)
            settle_dt = d_asof + timedelta(days=total_days)
            out["fits_deadline"] = settle_dt <= d_dead
        except ValueError:
            pass

    return out


def _build_analyzed_comparisons(
    bundle: ClientBriefBundle,
    perf: PerformanceQueryResult,
) -> tuple[list[ComparisonItem], list[EvidenceRefItem]]:
    req = bundle.request
    if not req or not perf.ab_tests:
        return ([], [])

    deliv_map = {d.delivery_id: d for d in perf.deliveries}
    by_comp = defaultdict(list)
    for row in perf.ab_tests:
        by_comp[row.comparison_id].append(row)

    items: list[ComparisonItem] = []
    ev_refs: list[EvidenceRefItem] = []

    for comp_id, rows in sorted(by_comp.items()):
        by_arm = defaultdict(list)
        for r in rows:
            by_arm[r.arm_id].append(r)

        arm_ids = sorted(by_arm.keys())
        arm_summaries: list[str] = []
        for arm_id in arm_ids:
            d_ids = [r.delivery_id for r in by_arm[arm_id]]
            delivs = [deliv_map[did] for did in d_ids if did in deliv_map]
            spend = sum(d.spend_usd for d in delivs)
            outcomes = sum(
                o.count
                for d in delivs
                for o in d.outcomes
                if o.event == req.success_event and o.status == "confirmed" and o.count is not None
            )
            sec_num = sum(
                s.numerator
                for d in delivs
                for s in d.secondary_reports
                if s.metric == req.secondary_metric and s.status == "confirmed" and s.numerator is not None
            )
            sec_den = sum(
                s.denominator
                for d in delivs
                for s in d.secondary_reports
                if s.metric == req.secondary_metric and s.status == "confirmed" and s.denominator is not None
            )
            cpo_str = f"${spend / outcomes:.2f}/outcome" if outcomes > 0 else "no confirmed outcomes"
            if sec_den > 0:
                sec_pct = 100.0 * sec_num / sec_den
                passes = evaluate_guardrail(sec_pct, req.secondary_operator, req.secondary_limit_pct)
                sec_str = f"{sec_pct:.1f}% ({sec_num}/{sec_den}, {'pass' if passes else 'fail'})"
            else:
                sec_str = "secondary pending/unavailable"
            arm_summaries.append(f"{arm_id}: ${spend:.0f} spend, {outcomes} outcomes ({cpo_str}), {sec_str}")

        changed_txt = rows[0].changed_element[:140]
        fixed_txt = rows[0].held_fixed[:140]
        items.append(
            ComparisonItem(
                status="analyzed",
                comparison_id=comp_id,
                arms=arm_ids,
                varied=[changed_txt],
                held_fixed=[fixed_txt],
                finding="; ".join(arm_summaries) + ".",
            )
        )
        ev_refs.append(
            EvidenceRefItem(
                source_id=comp_id,
                detail=f"Completed A/B comparison across {', '.join(arm_ids)} reported by {rows[0].reported_on}.",
            )
        )

    return (items, ev_refs)


def build_plan(
    bundle: ClientBriefBundle,
    perf: PerformanceQueryResult,
    alloc_res: AllocationPlanResult,
    creative_results: dict[str, CreativeInspectionResult],
    tracker: Optional[TokenUsageTracker] = None,
    use_llm: bool = False,
) -> CampaignPlanOutput:
    """Assemble a complete, evidence-grounded CampaignPlanOutput from deterministic tools."""
    req = bundle.request
    assert req is not None

    ev_refs: list[EvidenceRefItem] = [
        EvidenceRefItem(
            source_id=req.case_id,
            detail=(
                f"Objective={req.objective} on {req.success_event}; budget=${req.budget_usd:g}; "
                f"guardrail {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%; as_of={req.as_of}."
            ),
        )
    ]

    # Cite scopes, outcome reports, secondary reports, and ad limits for evaluated candidates
    scope_map = {s.scope_id: s for s in bundle.scopes}
    limit_map = {l.limit_id: l for l in bundle.ad_limits}
    deliv_by_pair: dict[tuple[str, str], list] = defaultdict(list)
    for d in perf.deliveries:
        if d.ad_source != "peer":
            deliv_by_pair[(d.ad_id, d.scope_id)].append(d)

    for cand in alloc_res.candidates:
        sc = scope_map.get(cand.scope_id)
        loc = f"{sc.region or sc.country}" if sc else cand.scope_id
        ev_refs.append(
            EvidenceRefItem(
                source_id=cand.scope_id,
                detail=f"{loc} placement ({'eligible' if cand.eligible else 'ineligible'}, cap=${cand.max_allowed_spend_usd:g}).",
            )
        )
        for d in deliv_by_pair.get((cand.ad_id, cand.scope_id), []):
            for o in d.outcomes:
                if o.event == req.success_event:
                    o_desc = (
                        f"{o.count} confirmed {o.event}"
                        if o.status == "confirmed"
                        else f"pending {o.event} (settles {o.settles_on})"
                    )
                    ev_refs.append(
                        EvidenceRefItem(
                            source_id=o.report_id,
                            detail=f"{cand.ad_id} in {loc}: {o_desc}.",
                        )
                    )
            for s in d.secondary_reports:
                if s.metric == req.secondary_metric:
                    s_desc = (
                        f"{s.numerator}/{s.denominator} ({100.0 * s.numerator / s.denominator:.2f}%)"
                        if (s.status == "confirmed" and s.numerator is not None and s.denominator)
                        else f"pending {s.metric} (settles {s.settles_on})"
                    )
                    ev_refs.append(
                        EvidenceRefItem(
                            source_id=s.report_id,
                            detail=f"{cand.ad_id} in {loc}: {s_desc}.",
                        )
                    )
        for eid in cand.evidence_ids:
            if eid in limit_map:
                lim = limit_map[eid]
                ev_refs.append(
                    EvidenceRefItem(
                        source_id=lim.limit_id,
                        detail=f"Ad limit for {lim.ad_id} in {lim.scope_id}: max_spend=${lim.max_spend_usd}, remaining_capacity={lim.remaining_capacity}.",
                    )
                )

    # Analyzed comparisons
    comparisons, comp_refs = _build_analyzed_comparisons(bundle, perf)
    ev_refs.extend(comp_refs)

    # Creative recommendations from video segment / creative inspection
    creative_recs: list[CreativeRecommendationItem] = []
    for ad_id, cres in sorted(creative_results.items()):
        if (
            cres.best_cta_segment
            and cres.opening_segment
            and cres.best_cta_segment.segment_report_id != cres.opening_segment.segment_report_id
            and (cres.best_cta_segment.cta_per_100_playbacks or 0.0)
            > (cres.opening_segment.cta_per_100_playbacks or 0.0)
        ):
            best = cres.best_cta_segment
            opening = cres.opening_segment
            creative_recs.append(
                CreativeRecommendationItem(
                    ad_variant_id=ad_id,
                    element="video opening",
                    proposed_change=f"Open with the higher-engaging {best.timestamp_range} segment.",
                    reference=best.timestamp_range,
                    reason=(
                        f"Segment {best.timestamp_range} drew {best.cta_clicks} CTA clicks across "
                        f"{best.playbacks_at_start} starts ({best.cta_per_100_playbacks}/100) vs "
                        f"{opening.cta_per_100_playbacks}/100 in {opening.timestamp_range}."
                    ),
                    source_id=best.segment_report_id,
                )
            )
            ev_refs.append(
                EvidenceRefItem(
                    source_id=best.segment_report_id,
                    detail=f"{ad_id} segment {best.timestamp_range}: {best.cta_clicks} CTA clicks / {best.playbacks_at_start} starts.",
                )
            )

            # Propose follow-up A/B test if request asks to test or has unallocated budget
            feas = _extract_test_feasibility(
                req.question, req.as_of, req.decision_deadline, alloc_res.unallocated_budget_usd
            )
            comparisons.append(
                ComparisonItem(
                    status="proposed",
                    comparison_id=None,
                    arms=["current opening", f"lead with {best.timestamp_range} segment"],
                    varied=["opening scene"],
                    held_fixed=["copy", "CTA", "offer", "audience", "placement"],
                    decision_rule=(
                        f"Switch if the new opener improves {req.objective} on {req.success_event} "
                        f"while keeping {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
                    ),
                    **feas,  # type: ignore[arg-type]
                )
            )

    # If no proposed test was added from video segments, check if request asks for a test, isolate claim, or peer benchmark
    has_proposed = any(c.status == "proposed" for c in comparisons)
    q_low = req.question.lower()
    asks_for_test = any(
        kw in q_low
        for kw in (
            "controlled test",
            "two-arm",
            "follow-up",
            "propose a test",
            "future test",
            "experiment",
            "test next",
            "isolate",
            "message test",
        )
    )
    if not has_proposed and asks_for_test:
        feas = _extract_test_feasibility(
            req.question, req.as_of, req.decision_deadline, alloc_res.unallocated_budget_usd
        )
        lead_ad = (
            alloc_res.allocations[0].ad_variant_id
            if alloc_res.allocations
            else (alloc_res.candidates[0].ad_id if alloc_res.candidates else None)
        )
        comparisons.append(
            ComparisonItem(
                status="proposed",
                comparison_id=None,
                arms=[f"Current {lead_ad or 'control'}", f"Modified {lead_ad or 'variant'}"],
                varied=["isolated creative or copy element"],
                held_fixed=["audience", "placement", "offer", "equal arm spend"],
                decision_rule=(
                    f"Switch if the variant improves {req.objective} on {req.success_event} "
                    f"while keeping {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}%."
                ),
                **feas,  # type: ignore[arg-type]
            )
        )

    # Emit grounded creative recommendation when copy/creative test or peer benchmark is requested without video-segment rec
    if not creative_recs and asks_for_test:
        lead_ad = (
            alloc_res.allocations[0].ad_variant_id
            if alloc_res.allocations
            else (alloc_res.candidates[0].ad_id if alloc_res.candidates else None)
        )
        ad_obj = next((a for a in bundle.ads if a.ad_id == lead_ad), None)
        if ad_obj is not None:
            copy_ref = (ad_obj.ad_copy or "")[:160]
            if any(w in q_low for w in ("sentence", "copy", "message", "wording")):
                elem = "ad copy"
                change = "Test a clearer, approved copy variant while holding visual, CTA, and audience fixed."
            else:
                elem = "creative framing"
                change = "Test an isolated single-variable creative edit while holding flavor, copy, and audience fixed."
            creative_recs.append(
                CreativeRecommendationItem(
                    ad_variant_id=ad_obj.ad_id,
                    element=elem,
                    proposed_change=change,
                    reference=copy_ref or ad_obj.media_path,
                    reason="Isolated single-variable creative test requested by client.",
                    source_id=ad_obj.ad_id,
                )
            )
            ev_refs.append(
                EvidenceRefItem(
                    source_id=ad_obj.ad_id,
                    detail=f"Creative copy/asset for {ad_obj.ad_id} ({ad_obj.brand}).",
                )
            )

    # Cite any inspected peer ads referenced by the request
    for ad in bundle.ads:
        if ad.ad_source == "peer" and ad.ad_id in creative_results:
            ev_refs.append(
                EvidenceRefItem(
                    source_id=ad.ad_id,
                    detail=f"Peer creative ({ad.brand}): directional idea only; not directly comparable without matching goal/audience/window.",
                )
            )

    # Deduplicate evidence_refs by source_id
    seen_src: set[str] = set()
    dedup_refs: list[EvidenceRefItem] = []
    for er in ev_refs:
        if er.source_id not in seen_src:
            seen_src.add(er.source_id)
            dedup_refs.append(er)

    # Build grounded rationale
    parts: list[str] = []
    if alloc_res.allocations:
        alloc_desc = ", ".join(
            f"{a.ad_variant_id} in {a.scope.scope_id} (${a.allocation_usd})"
            for a in alloc_res.allocations
        )
        parts.append(
            f"Fund {alloc_desc} (unallocated ${alloc_res.unallocated_budget_usd:g} of ${req.budget_usd:g}) "
            f"to optimize {req.objective} on {req.success_event}."
        )
        if alloc_res.blended_guardrail and alloc_res.blended_guardrail.blended_rate_pct is not None:
            parts.append(
                f"Blended {req.secondary_metric} is {alloc_res.blended_guardrail.blended_rate_pct:.2f}% "
                f"({req.secondary_operator} {req.secondary_limit_pct}% limit satisfied)."
            )
    else:
        parts.append(
            f"Hold all ${req.budget_usd:g} unallocated: no eligible candidate has settled "
            f"evidence passing {req.secondary_metric} {req.secondary_operator} {req.secondary_limit_pct}% by {req.as_of}."
        )

    rejected_notes: list[str] = []
    for cand in alloc_res.candidates:
        if "guardrail_failed" in cand.rejection_reasons:
            rejected_notes.append(
                f"{cand.ad_id} ({cand.scope_id}) failed {req.secondary_metric} at {cand.secondary_value_pct}%"
            )
        elif "secondary_pending" in cand.rejection_reasons and cand.secondary_settles_on:
            timing = (
                "before deadline"
                if cand.secondary_settles_on <= req.decision_deadline
                else "after decision deadline"
            )
            rejected_notes.append(
                f"{cand.ad_id} ({cand.scope_id}) secondary report settles {cand.secondary_settles_on} ({timing})"
            )
    if rejected_notes:
        parts.append("Key exclusions: " + "; ".join(rejected_notes[:3]) + ".")

    if creative_recs:
        parts.append(
            f"Creative test idea: {creative_recs[0].proposed_change} (ref {creative_recs[0].reference})."
        )

    rationale = " ".join(parts)

    # Optional LLM polish (only if explicitly enabled & API key present)
    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if use_llm and api_key:
        try:
            model_name = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite")
            prompt = (
                "Rewrite the following grounded marketing rationale into 2-3 crisp sentences. "
                "Do NOT change, round differently, or invent any numbers, IDs, dates, or percentages.\n\n"
                f"{rationale}"
            )
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            resp = requests.post(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0.1},
                },
                timeout=20,
            )
            resp.raise_for_status()
            data = resp.json()
            usage = data.get("usageMetadata", {})
            if tracker is not None:
                tracker.record_call(
                    "google",
                    model_name,
                    int(usage.get("promptTokenCount", 0) or 0),
                    int(usage.get("candidatesTokenCount", 0) or 0),
                )
            polished = data["candidates"][0]["content"]["parts"][0]["text"].strip().replace("\n", " ")
            if polished:
                rationale = polished
        except Exception:
            pass

    return CampaignPlanOutput(
        case_id=req.case_id,
        allocations_json=alloc_res.allocations,
        unallocated_budget_usd=alloc_res.unallocated_budget_usd,
        decision_metrics_json=alloc_res.decision_metrics,
        creative_recommendations_json=creative_recs,
        comparisons_json=comparisons,
        evidence_refs_json=dedup_refs,
        rationale=rationale,
    )
