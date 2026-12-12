"""Pydantic v2 schemas for inputs, tool outputs, and the output.csv contract."""

from __future__ import annotations

import json
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator, model_validator


MetricStatus = Literal[
    "confirmed",
    "pending",
    "unavailable",
    "partial_window",
    "projected",
]
SecondaryOperator = Literal["<=", ">="]
ObjectiveType = Literal["cost_per_outcome", "net_value", "max_confirmed_outcomes"]


class MarketingRequest(BaseModel):
    case_id: str
    campaign_id: str
    question: str
    as_of: str
    decision_deadline: str
    budget_usd: float = Field(ge=0)
    objective: ObjectiveType
    success_event: str
    outcome_value_usd: Optional[float] = None
    incentive_cost_usd: Optional[float] = None
    secondary_metric: str
    secondary_operator: SecondaryOperator
    secondary_limit_pct: float


class CampaignBrief(BaseModel):
    campaign_id: str
    title: str
    brand: str
    summary: str
    primary_metric_text: str
    qualifying_outcome_text: str
    total_budget_usd: Optional[float] = None
    testing_allowance_usd: Optional[float] = None
    decision_deadline_text: Optional[str] = None
    source_path: str


class CaseScope(BaseModel):
    scope_id: str
    case_id: Optional[str] = None
    country: str
    region: Optional[str] = None
    audience: str
    platform: str
    channel: str
    device: Optional[str] = None
    os: Optional[str] = None
    language: Optional[str] = None
    age_band: Optional[str] = None
    eligible: Optional[int] = None
    max_spend_usd: Optional[float] = None


class AdLimit(BaseModel):
    limit_id: str
    scope_id: str
    ad_id: str
    max_spend_usd: Optional[float] = None
    remaining_capacity: Optional[int] = None
    effective_on: str
    reported_on: str
    reason: str


class AdRecord(BaseModel):
    ad_id: str
    campaign_id: str
    ad_copy: Optional[str] = None
    cta: Optional[str] = None
    media_path: str = ""
    ad_source: Literal["campaign", "peer"]
    brand: str


class ClientBriefBundle(BaseModel):
    brief: CampaignBrief
    request: Optional[MarketingRequest] = None
    scopes: list[CaseScope] = Field(default_factory=list)
    ad_limits: list[AdLimit] = Field(default_factory=list)
    ads: list[AdRecord] = Field(default_factory=list)


class OutcomeReportRecord(BaseModel):
    report_id: str
    delivery_id: str
    event: str
    stage: Literal["funnel", "outcome"]
    count: Optional[int] = None
    reported_on: str
    settles_on: Optional[str] = None
    measurement_definition: Optional[str] = None
    status: MetricStatus = "confirmed"


class SecondaryReportRecord(BaseModel):
    report_id: str
    delivery_id: str
    metric: str
    numerator: Optional[int] = None
    denominator: Optional[int] = None
    window_days: int
    reported_on: str
    settles_on: Optional[str] = None
    status: MetricStatus = "confirmed"


class DeliveryPerformance(BaseModel):
    delivery_id: str
    scope_id: str
    ad_id: str
    delivery_date: str
    impressions: int = Field(ge=0)
    clicks: int = Field(ge=0)
    interactions: Optional[int] = None
    video_starts: Optional[int] = None
    spend_usd: float = Field(ge=0)
    ad_source: Optional[Literal["campaign", "peer"]] = None
    brand: Optional[str] = None
    outcomes: list[OutcomeReportRecord] = Field(default_factory=list)
    secondary_reports: list[SecondaryReportRecord] = Field(default_factory=list)


class ABTestArmRecord(BaseModel):
    comparison_id: str
    arm_id: str
    delivery_id: str
    assignment_method: str
    changed_element: str
    held_fixed: str
    reported_on: str


class VideoSegmentRecord(BaseModel):
    segment_report_id: str
    delivery_id: str
    segment_start_ms: int
    segment_end_ms: int
    playbacks_at_start: int
    playbacks_at_end: int
    cta_clicks: Optional[int] = None
    reported_on: str


class PerformanceQueryResult(BaseModel):
    as_of: Optional[str] = None
    deliveries: list[DeliveryPerformance] = Field(default_factory=list)
    ab_tests: list[ABTestArmRecord] = Field(default_factory=list)
    video_segments: list[VideoSegmentRecord] = Field(default_factory=list)
    excluded_future_records_count: int = 0


# ---------------------------------------------------------------------------
# Output CSV contract models (matching dataset/output_json.md & sample_output)
# ---------------------------------------------------------------------------


class ScopeRef(BaseModel):
    scope_id: str


class AllocationItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float = Field(ge=0)


class PrimaryMetric(BaseModel):
    name: str
    value: Optional[float] = None
    unit: str
    status: MetricStatus


class SecondaryMetric(BaseModel):
    name: str
    value: Optional[float] = None
    unit: str
    status: MetricStatus
    operator: SecondaryOperator
    limit: float
    meets_limit: Optional[bool] = None
    numerator: Optional[int] = None
    denominator: Optional[int] = None


class DecisionMetricItem(BaseModel):
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: Optional[float] = None
    qualifying_outcomes: Optional[int] = None
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendationItem(BaseModel):
    ad_variant_id: Optional[str] = None
    element: str
    proposed_change: str
    reference: Optional[str] = None
    reason: Optional[str] = None
    source_id: Optional[str] = None


class ComparisonItem(BaseModel):
    status: Literal["analyzed", "proposed"]
    comparison_id: Optional[str] = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: Optional[str] = None
    decision_rule: Optional[str] = None
    estimated_cost_usd: Optional[float] = None
    available_for_test_usd: Optional[float] = None
    fits_budget: Optional[bool] = None
    fits_deadline: Optional[bool] = None

    @model_validator(mode="after")
    def check_status_fields(self) -> "ComparisonItem":
        if self.status == "analyzed" and not self.comparison_id:
            raise ValueError("analyzed comparison must include comparison_id")
        if self.status == "proposed" and self.comparison_id is not None:
            raise ValueError("proposed comparison must have comparison_id=None")
        return self


class EvidenceRefItem(BaseModel):
    source_id: str
    detail: str


def _compact_json(items: list[BaseModel]) -> str:
    return json.dumps(
        [item.model_dump(exclude_none=False) for item in items],
        ensure_ascii=False,
        separators=(",", ":"),
    )


class CampaignPlanOutput(BaseModel):
    case_id: str
    allocations_json: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float = Field(ge=0)
    decision_metrics_json: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations_json: list[CreativeRecommendationItem] = Field(
        default_factory=list
    )
    comparisons_json: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs_json: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str

    @field_validator("rationale")
    @classmethod
    def rationale_non_empty(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("rationale must be non-empty")
        return v.strip()

    def to_csv_dict(self) -> dict[str, Any]:
        """Serialize to an output.csv row dict with compact single-line JSON."""
        unalloc: int | float = (
            int(self.unallocated_budget_usd)
            if float(self.unallocated_budget_usd).is_integer()
            else round(self.unallocated_budget_usd, 2)
        )
        return {
            "case_id": self.case_id,
            "allocations_json": _compact_json(self.allocations_json),
            "unallocated_budget_usd": unalloc,
            "decision_metrics_json": _compact_json(self.decision_metrics_json),
            "creative_recommendations_json": _compact_json(
                self.creative_recommendations_json
            ),
            "comparisons_json": _compact_json(self.comparisons_json),
            "evidence_refs_json": _compact_json(self.evidence_refs_json),
            "rationale": self.rationale,
        }
