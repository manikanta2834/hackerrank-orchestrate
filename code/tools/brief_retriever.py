"""Tool A: get_client_brief — retrieves campaign brief, request rules, scopes, ads, and ad limits."""

from __future__ import annotations

import csv
import re
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from typing import Optional

from agent.schemas import (
    AdLimit,
    AdRecord,
    CampaignBrief,
    CaseScope,
    ClientBriefBundle,
    MarketingRequest,
)


def _parse_usd(text: str) -> Optional[float]:
    m = re.search(r"USD\s*([0-9]+(?:\.[0-9]+)?)", text, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"\$([0-9]+(?:\.[0-9]+)?)", text)
    return float(m2.group(1)) if m2 else None


def _parse_brief_md(path: Path) -> CampaignBrief:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()

    title = ""
    brand = ""
    campaign_id = ""
    section = ""
    sections: dict[str, list[str]] = {}

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("# ") and not title:
            title = stripped[2:].strip()
            brand = title.split("·")[0].strip() if "·" in title else title
        elif "Campaign ID" in stripped and "`" in stripped:
            campaign_id = stripped.split("`")[1].strip()
        elif stripped.startswith("## "):
            section = stripped[3:].strip().lower()
            sections[section] = []
        elif section and stripped:
            sections[section].append(stripped)

    summary = " ".join(sections.get("what the campaign is about", []))
    primary_metric_text = ""
    qualifying_outcome_text = ""
    for line in sections.get("success criteria", []):
        if "**Primary metric**" in line:
            primary_metric_text = line.split("**Primary metric**", 1)[1].strip()
        elif "**Qualifying outcome**" in line:
            qualifying_outcome_text = line.split("**Qualifying outcome**", 1)[1].strip()

    total_budget_usd = None
    testing_allowance_usd = None
    decision_deadline_text = None
    for line in sections.get("budget", []):
        if "**Total budget**" in line:
            total_budget_usd = _parse_usd(line)
        elif "**Testing allowance**" in line:
            testing_allowance_usd = _parse_usd(line)
        elif "**Decision deadline**" in line:
            decision_deadline_text = line.split("**Decision deadline**", 1)[1].strip()

    return CampaignBrief(
        campaign_id=campaign_id,
        title=title,
        brand=brand,
        summary=summary,
        primary_metric_text=primary_metric_text,
        qualifying_outcome_text=qualifying_outcome_text,
        total_budget_usd=total_budget_usd,
        testing_allowance_usd=testing_allowance_usd,
        decision_deadline_text=decision_deadline_text,
        source_path=str(path),
    )


@lru_cache(maxsize=4)
def load_all_briefs(dataset_dir: str = "dataset") -> dict[str, CampaignBrief]:
    briefs: dict[str, CampaignBrief] = {}
    briefs_dir = Path(dataset_dir) / "campaign_briefs"
    for md_path in sorted(briefs_dir.glob("*.md")):
        brief = _parse_brief_md(md_path)
        if brief.campaign_id:
            briefs[brief.campaign_id] = brief
    return briefs


@lru_cache(maxsize=4)
def load_all_requests(dataset_dir: str = "dataset") -> dict[str, MarketingRequest]:
    requests: dict[str, MarketingRequest] = {}
    base = Path(dataset_dir)
    for fname in ("marketing_requests.csv", "sample_marketing_requests.csv"):
        csv_path = base / fname
        if not csv_path.exists():
            continue
        with csv_path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                req = MarketingRequest(
                    case_id=row["case_id"],
                    campaign_id=row["campaign_id"],
                    question=row["question"],
                    as_of=row["as_of"],
                    decision_deadline=row["decision_deadline"],
                    budget_usd=float(row["budget_usd"]),
                    objective=row["objective"],  # type: ignore[arg-type]
                    success_event=row["success_event"],
                    outcome_value_usd=(
                        float(row["outcome_value_usd"])
                        if row["outcome_value_usd"] != ""
                        else None
                    ),
                    incentive_cost_usd=(
                        float(row["incentive_cost_usd"])
                        if row["incentive_cost_usd"] != ""
                        else None
                    ),
                    secondary_metric=row["secondary_metric"],
                    secondary_operator=row["secondary_operator"],  # type: ignore[arg-type]
                    secondary_limit_pct=float(row["secondary_limit_pct"]),
                )
                requests[req.case_id] = req
    return requests


def get_client_brief(
    client_id: str,
    case_id: Optional[str] = None,
    dataset_dir: str = "dataset",
) -> ClientBriefBundle:
    """Retrieve client brief, request parameters, eligible/ineligible scopes, ads, and ad limits.

    `client_id` may be a `campaign_id` (e.g. 'campaign_03') or a `case_id` (e.g. 'case_01').
    """
    requests = load_all_requests(dataset_dir)
    briefs = load_all_briefs(dataset_dir)

    req: Optional[MarketingRequest] = None
    campaign_id = client_id
    if case_id and case_id in requests:
        req = requests[case_id]
        campaign_id = req.campaign_id
    elif client_id in requests:
        req = requests[client_id]
        case_id = req.case_id
        campaign_id = req.campaign_id

    if campaign_id not in briefs:
        raise KeyError(f"Unknown campaign_id: {campaign_id!r}")

    brief = briefs[campaign_id]
    base = Path(dataset_dir)

    # Load ads for this campaign (both campaign and peer ads)
    ads: list[AdRecord] = []
    with closing(sqlite3.connect(base / "ads.sqlite")) as conn:
        conn.row_factory = sqlite3.Row
        for row in conn.execute(
            "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id", (campaign_id,)
        ):
            ads.append(AdRecord(**dict(row)))

    scopes: list[CaseScope] = []
    ad_limits: list[AdLimit] = []
    if case_id:
        with closing(sqlite3.connect(base / "case_scopes.sqlite")) as conn:
            conn.row_factory = sqlite3.Row
            for row in conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ):
                scopes.append(CaseScope(**dict(row)))

        scope_ids = [s.scope_id for s in scopes]
        if scope_ids:
            placeholders = ",".join("?" for _ in scope_ids)
            as_of = req.as_of if req else None
            with closing(sqlite3.connect(base / "ad_limits.sqlite")) as conn:
                conn.row_factory = sqlite3.Row
                query = f"SELECT * FROM ad_limits WHERE scope_id IN ({placeholders})"
                params: list[str] = list(scope_ids)
                if as_of:
                    query += " AND reported_on <= ? AND effective_on <= ?"
                    params.extend([as_of, as_of])
                query += " ORDER BY limit_id"
                for row in conn.execute(query, params):
                    ad_limits.append(AdLimit(**dict(row)))

    return ClientBriefBundle(
        brief=brief,
        request=req,
        scopes=scopes,
        ad_limits=ad_limits,
        ads=ads,
    )
