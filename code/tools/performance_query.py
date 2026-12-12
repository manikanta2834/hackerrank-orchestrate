"""Tool B: query_performance — retrieves delivery, outcome, secondary, A/B test, and video segment records with strict as_of cutoff."""

from __future__ import annotations

import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Optional

from agent.schemas import (
    ABTestArmRecord,
    DeliveryPerformance,
    MetricStatus,
    OutcomeReportRecord,
    PerformanceQueryResult,
    SecondaryReportRecord,
    VideoSegmentRecord,
)


def _derive_outcome_status(count: Optional[int], settles_on: Optional[str]) -> MetricStatus:
    if count is not None:
        return "confirmed"
    if settles_on is not None:
        return "pending"
    return "unavailable"


def _derive_secondary_status(
    numerator: Optional[int], denominator: Optional[int], settles_on: Optional[str]
) -> MetricStatus:
    if numerator is not None and denominator is not None and denominator > 0:
        return "confirmed"
    if settles_on is not None:
        return "pending"
    return "unavailable"


def query_performance(
    case_id: Optional[str] = None,
    campaign_id: Optional[str] = None,
    ad_id: Optional[str] = None,
    scope_id: Optional[str] = None,
    metric: Optional[str] = None,
    as_of: Optional[str] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
    include_peer: bool = False,
    dataset_dir: str = "dataset",
) -> PerformanceQueryResult:
    """Query delivery performance and linked outcome, secondary, A/B test, and video segment records.

    Strictly enforces `as_of`: no delivery or report with date/reported_on > as_of is returned.
    """
    base = Path(dataset_dir)
    excluded_future = 0

    # 1. Resolve campaign_id from case_id if not explicitly provided
    if case_id and not campaign_id:
        from tools.brief_retriever import load_all_requests

        reqs = load_all_requests(dataset_dir)
        if case_id in reqs:
            campaign_id = reqs[case_id].campaign_id

    # 2. Resolve scope_ids if case_id is provided
    target_scope_ids: Optional[list[str]] = None
    if scope_id:
        target_scope_ids = [scope_id]
    elif case_id:
        with closing(sqlite3.connect(base / "case_scopes.sqlite")) as conn:
            if include_peer:
                rows = conn.execute(
                    "SELECT scope_id FROM case_scopes WHERE case_id = ? OR case_id IS NULL",
                    (case_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT scope_id FROM case_scopes WHERE case_id = ?",
                    (case_id,),
                ).fetchall()
            target_scope_ids = [r[0] for r in rows]
        if not target_scope_ids:
            return PerformanceQueryResult(as_of=as_of)

    # 3. Load ad metadata (and filter by campaign_id / include_peer if needed)
    ad_meta: dict[str, tuple[str, str, str]] = {}  # ad_id -> (campaign_id, ad_source, brand)
    with closing(sqlite3.connect(base / "ads.sqlite")) as conn:
        if campaign_id:
            rows = conn.execute(
                "SELECT ad_id, campaign_id, ad_source, brand FROM ads WHERE campaign_id = ?",
                (campaign_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT ad_id, campaign_id, ad_source, brand FROM ads"
            ).fetchall()
        for r in rows:
            if not include_peer and r[2] != "campaign" and not ad_id:
                continue
            ad_meta[r[0]] = (r[1], r[2], r[3])

    # 4. Query delivery_report
    clauses: list[str] = []
    params: list[str] = []
    if target_scope_ids is not None:
        placeholders = ",".join("?" for _ in target_scope_ids)
        clauses.append(f"scope_id IN ({placeholders})")
        params.extend(target_scope_ids)
    if ad_id:
        clauses.append("ad_id = ?")
        params.append(ad_id)
    elif campaign_id:
        if not ad_meta:
            return PerformanceQueryResult(as_of=as_of)
        placeholders = ",".join("?" for _ in ad_meta)
        clauses.append(f"ad_id IN ({placeholders})")
        params.extend(ad_meta.keys())
    if date_from:
        clauses.append("delivery_date >= ?")
        params.append(date_from)
    if date_to:
        clauses.append("delivery_date <= ?")
        params.append(date_to)

    where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    deliveries_by_id: dict[str, DeliveryPerformance] = {}

    with closing(sqlite3.connect(base / "delivery_report.sqlite")) as conn:
        conn.row_factory = sqlite3.Row
        for row in conn.execute(
            f"SELECT * FROM delivery_report {where_sql} ORDER BY delivery_date, delivery_id",
            params,
        ):
            if as_of and row["delivery_date"] > as_of:
                excluded_future += 1
                continue
            meta = ad_meta.get(row["ad_id"])
            dp = DeliveryPerformance(
                delivery_id=row["delivery_id"],
                scope_id=row["scope_id"],
                ad_id=row["ad_id"],
                delivery_date=row["delivery_date"],
                impressions=row["impressions"],
                clicks=row["clicks"],
                interactions=row["interactions"],
                video_starts=row["video_starts"],
                spend_usd=row["spend_usd"],
                ad_source=meta[1] if meta else None,  # type: ignore[arg-type]
                brand=meta[2] if meta else None,
            )
            deliveries_by_id[dp.delivery_id] = dp

    if not deliveries_by_id:
        return PerformanceQueryResult(
            as_of=as_of, excluded_future_records_count=excluded_future
        )

    deliv_ids = list(deliveries_by_id.keys())
    d_placeholders = ",".join("?" for _ in deliv_ids)

    # 4. Query outcome_reports
    with closing(sqlite3.connect(base / "outcome_reports.sqlite")) as conn:
        conn.row_factory = sqlite3.Row
        q = f"SELECT * FROM outcome_reports WHERE delivery_id IN ({d_placeholders})"
        q_params: list[str] = list(deliv_ids)
        if metric:
            q += " AND event = ?"
            q_params.append(metric)
        q += " ORDER BY reported_on, report_id"
        for row in conn.execute(q, q_params):
            if as_of and row["reported_on"] > as_of:
                excluded_future += 1
                continue
            status = _derive_outcome_status(row["count"], row["settles_on"])
            rec = OutcomeReportRecord(
                report_id=row["report_id"],
                delivery_id=row["delivery_id"],
                event=row["event"],
                stage=row["stage"],
                count=row["count"],
                reported_on=row["reported_on"],
                settles_on=row["settles_on"],
                measurement_definition=row["measurement_definition"],
                status=status,
            )
            deliveries_by_id[row["delivery_id"]].outcomes.append(rec)

    # 5. Query secondary_reports
    with closing(sqlite3.connect(base / "secondary_reports.sqlite")) as conn:
        conn.row_factory = sqlite3.Row
        q = f"SELECT * FROM secondary_reports WHERE delivery_id IN ({d_placeholders})"
        q_params = list(deliv_ids)
        if metric:
            q += " AND metric = ?"
            q_params.append(metric)
        q += " ORDER BY reported_on, report_id"
        for row in conn.execute(q, q_params):
            if as_of and row["reported_on"] > as_of:
                excluded_future += 1
                continue
            status = _derive_secondary_status(
                row["numerator"], row["denominator"], row["settles_on"]
            )
            rec = SecondaryReportRecord(
                report_id=row["report_id"],
                delivery_id=row["delivery_id"],
                metric=row["metric"],
                numerator=row["numerator"],
                denominator=row["denominator"],
                window_days=row["window_days"],
                reported_on=row["reported_on"],
                settles_on=row["settles_on"],
                status=status,
            )
            deliveries_by_id[row["delivery_id"]].secondary_reports.append(rec)

    # 6. Query ab_tests
    ab_tests: list[ABTestArmRecord] = []
    with closing(sqlite3.connect(base / "ab_tests.sqlite")) as conn:
        conn.row_factory = sqlite3.Row
        for row in conn.execute(
            f"SELECT * FROM ab_tests WHERE delivery_id IN ({d_placeholders}) ORDER BY comparison_id, arm_id",
            deliv_ids,
        ):
            if as_of and row["reported_on"] > as_of:
                excluded_future += 1
                continue
            ab_tests.append(ABTestArmRecord(**dict(row)))

    # 7. Query video_segment_metrics
    video_segments: list[VideoSegmentRecord] = []
    with closing(sqlite3.connect(base / "video_segment_metrics.sqlite")) as conn:
        conn.row_factory = sqlite3.Row
        for row in conn.execute(
            f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({d_placeholders}) ORDER BY delivery_id, segment_start_ms",
            deliv_ids,
        ):
            if as_of and row["reported_on"] > as_of:
                excluded_future += 1
                continue
            video_segments.append(VideoSegmentRecord(**dict(row)))

    return PerformanceQueryResult(
        as_of=as_of,
        deliveries=list(deliveries_by_id.values()),
        ab_tests=ab_tests,
        video_segments=video_segments,
        excluded_future_records_count=excluded_future,
    )
