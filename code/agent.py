"""Constraint-aware Campaign Strategist Agent.

Retrieves grounded evidence strictly up to `as_of`, computes primary and
secondary metrics with proper pending/unavailable handling, enforces scope
eligibility, ad-specific spend/capacity limits, minimum outcome thresholds,
and secondary guardrails, analyzes completed A/B comparisons, designs
proposed follow-up tests with cost/deadline feasibility, and produces
timestamped creative recommendations.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass, field
from typing import Any

from tools import EvidenceStore


def _round2(val: float) -> float:
    return round(float(val), 2)


def _fmt_money(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return f"${int(round(val))}"
    return f"${val:.2f}"


def _fmt_ts(ms: int) -> str:
    sec = ms / 1000.0
    m = int(sec // 60)
    s = int(round(sec % 60))
    if s == 60:
        m += 1
        s = 0
    return f"{m:02d}:{s:02d}"


def _parse_date(s: str | None) -> dt.date | None:
    if not s:
        return None
    s = s.strip()
    try:
        return dt.date.fromisoformat(s)
    except ValueError:
        return None


MONTH_MAP = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}


def _parse_named_date(text: str, ref_year: int) -> dt.date | None:
    m = re.search(
        r"\b(January|February|March|April|May|June|July|August|September|October|November|December|"
        r"Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\s+(\d{1,2})(?:,?\s+(\d{4}))?\b",
        text,
        re.IGNORECASE,
    )
    if not m:
        return None
    month = MONTH_MAP[m.group(1).lower()]
    day = int(m.group(2))
    year = int(m.group(3)) if m.group(3) else ref_year
    try:
        return dt.date(year, month, day)
    except ValueError:
        return None


def _check_operator(value: float, operator: str, limit_pct: float) -> bool:
    if operator == "<=":
        return value <= limit_pct + 1e-9
    if operator == "<":
        return value < limit_pct - 1e-9
    if operator == ">=":
        return value >= limit_pct - 1e-9
    if operator == ">":
        return value > limit_pct + 1e-9
    if operator == "==":
        return abs(value - limit_pct) <= 1e-9
    return value <= limit_pct + 1e-9


@dataclass
class ParsedConstraints:
    min_outcomes: int | None = None
    per_ad_contribution: dict[str, float] = field(default_factory=dict)
    full_budget_alternatives: bool = False
    single_complete_block: bool = False
    reference_deliveries: list[str] = field(default_factory=list)
    requires_creative_note: str | None = None
    requests_test: bool = False
    requests_creative_edit: bool = False
    test_quote: dict[str, Any] | None = None
    test_deadline: dt.date | None = None


def _parse_constraints(request: dict[str, Any], limit_reasons: list[str]) -> ParsedConstraints:
    q = request.get("question", "")
    ql = q.lower()
    as_of_date = _parse_date(request.get("as_of")) or dt.date(2026, 1, 1)

    c = ParsedConstraints()

    # Minimum confirmed outcomes threshold
    m_min = re.search(r"require at least\s+(\d+)\s+(?:confirmed\s+)?outcomes?", ql)
    if m_min:
        c.min_outcomes = int(m_min.group(1))

    # Signed per-ad contribution terms: e.g. "$22 per qualifying unit for ad_09 and $25 for ad_11"
    for m in re.finditer(
        r"\$(\d+(?:\.\d+)?)\s+(?:per\s+[a-z\s]+?\s+)?for\s+(ad_\d+)",
        q,
        re.IGNORECASE,
    ):
        c.per_ad_contribution[m.group(2)] = float(m.group(1))

    # Full-budget alternatives / single block
    if "full-budget alternatives" in ql or "at most one and leave the budget unallocated" in ql:
        c.full_budget_alternatives = True
    if "book at most one complete block" in ql or "no partial blocks" in ql:
        c.single_complete_block = True

    # Referenced delivery_NNNN extracts
    c.reference_deliveries = sorted(set(re.findall(r"\bdelivery_\d+\b", q)))

    # Placement approval creative requirement
    m_app = re.search(r"Placement approval requires the shipped creative to use\s+([^.]+)\.", q, re.IGNORECASE)
    if m_app:
        c.requires_creative_note = m_app.group(1).strip()

    # Explicit test / creative edit signals
    if any(k in ql for k in ["propose", "follow-up", "test", "experiment", "a/b", "comparison", "opening", "timestamp", "peer creative"]):
        c.requests_test = True
    if any(k in ql for k in ["opening", "timestamp", "creative edit", "cut", "headline", "caption", "peer creative", "revise the next creative", "suggest one idea"]):
        c.requests_creative_edit = True

    # Parse deadline in question for test results (e.g., "by January 31")
    m_by = re.search(r"\bby\s+((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:,?\s+\d{4})?|\d{4}-\d{2}-\d{2})\b", q, re.IGNORECASE)
    if m_by:
        d_iso = _parse_date(m_by.group(1))
        c.test_deadline = d_iso if d_iso else _parse_named_date(m_by.group(1), as_of_date.year)

    # Parse test quote from question + limit_reasons
    combined_texts = [q] + limit_reasons
    for txt in combined_texts:
        tl = txt.lower()
        # Media cost per arm
        m_media = re.search(
            r"(?:media(?:\s+floor)?\s+(?:is\s+)?\$(\d+(?:\.\d+)?)\s+(?:per|for each)\s+arm"
            r"|experiment\s+at\s+\$(\d+(?:\.\d+)?)\s+of\s+media\s+for\s+each\s+arm"
            r"|\$(\d+(?:\.\d+)?)\s+(?:of\s+)?media\s+(?:per|for each)\s+arm)",
            tl,
        )
        if m_media:
            media_per_arm = float(next(g for g in m_media.groups() if g is not None))
            m_setup = re.search(r"(?:setup(?:\s+charge|\s+fee)?\s+(?:is\s+)?\$(\d+(?:\.\d+)?)|no setup charge)", tl)
            setup_fee = 0.0
            if m_setup and m_setup.group(1):
                setup_fee = float(m_setup.group(1))

            m_start = re.search(
                r"(?:test\s+slot\s+is|begins|starts(?:\s+on)?)\s+"
                r"((?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2}(?:,?\s+\d{4})?|\d{4}-\d{2}-\d{2})",
                txt,
                re.IGNORECASE,
            )
            start_date = None
            if m_start:
                start_date = _parse_date(m_start.group(1)) or _parse_named_date(m_start.group(1), as_of_date.year)

            m_req_n = re.search(r"(\d+)\s+(?:distinct|unique)\s+eligible\s+\w+\s+(?:per|for each)\s+arm", tl)
            m_avail = re.search(r"(\d+)\s+available\s+per\s+arm", tl)
            m_rate = re.search(r"(\d+)\s+(?:assigned\s+)?per\s+arm\s+(?:per|each)\s+day", tl)
            m_review = re.search(r"allow\s+(one|two|three|four|five|six|seven|\d+)\s+days?\s+after\s+delivery", tl)

            word_nums = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7}
            review_days = 0
            if m_review:
                tok = m_review.group(1)
                review_days = word_nums.get(tok, int(tok) if tok.isdigit() else 0)

            req_n = int(m_req_n.group(1)) if m_req_n else None
            avail_n = int(m_avail.group(1)) if m_avail else None
            daily_rate = int(m_rate.group(1)) if m_rate else None
            delivery_days = math.ceil(req_n / daily_rate) if (req_n and daily_rate and daily_rate > 0) else None
            sample_ok = (avail_n >= req_n) if (avail_n is not None and req_n is not None) else True

            result_date = None
            if start_date is not None and delivery_days is not None:
                result_date = start_date + dt.timedelta(days=delivery_days + review_days)

            c.test_quote = {
                "media_per_arm_usd": media_per_arm,
                "setup_fee_usd": setup_fee,
                "estimated_cost_usd": _round2(2.0 * media_per_arm + setup_fee),
                "start_date": start_date.isoformat() if start_date else None,
                "required_per_arm": req_n,
                "available_per_arm": avail_n,
                "daily_per_arm": daily_rate,
                "delivery_days": delivery_days,
                "review_days": review_days,
                "result_date": result_date.isoformat() if result_date else None,
                "sample_feasible": sample_ok,
                "source_text": txt[:200],
            }
            break

    return c


class CampaignStrategistAgent:
    """Grounded multi-step agent producing structured campaign plans and traces."""

    def __init__(self, store: EvidenceStore):
        self.store = store

    def run_case(self, request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """Execute full retrieval -> analysis -> allocation -> verification for one case."""
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]
        budget = float(request["budget_usd"])
        objective = request["objective"]
        success_event = request["success_event"]
        sec_metric = request["secondary_metric"]
        sec_op = request["secondary_operator"]
        sec_limit = float(request["secondary_limit_pct"])
        outcome_val = float(request["outcome_value_usd"]) if request.get("outcome_value_usd") not in (None, "") else None
        incentive_cost = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") not in (None, "") else 0.0

        tool_calls: list[dict[str, Any]] = []
        evidence_refs: list[dict[str, str]] = []
        seen_evidence: set[tuple[str, str]] = set()

        def add_ref(source_id: str, detail: str) -> None:
            key = (source_id, detail)
            if source_id and key not in seen_evidence:
                seen_evidence.add(key)
                evidence_refs.append({"source_id": source_id, "detail": detail})

        # 1. Brief & base request evidence
        brief = self.store.get_brief(campaign_id)
        tool_calls.append({"tool": "get_brief", "args": {"campaign_id": campaign_id}, "found": bool(brief)})
        add_ref(
            case_id,
            f"Objective {objective} on {success_event}; budget {_fmt_money(budget)}; "
            f"{sec_metric} {sec_op} {sec_limit:g}%; cutoff {as_of}.",
        )

        # 2. Retrieve scopes & active ad limits
        scopes = self.store.get_case_scopes(case_id)
        tool_calls.append({"tool": "get_case_scopes", "args": {"case_id": case_id}, "count": len(scopes)})

        all_limit_reasons: list[str] = []
        scope_map = {s["scope_id"]: s for s in scopes}
        for s in scopes:
            sid = s["scope_id"]
            if s["eligible"] == 1:
                cap = s["max_spend_usd"]
                add_ref(sid, f"Eligible placement in {s['region']} ({s['channel']}). Spend cap {_fmt_money(cap) if cap is not None else 'none'}.")
            else:
                add_ref(sid, f"Ineligible scope in {s['region']} ({s['audience']}); excluded from funding.")
            for lim in self.store.get_active_limits_for_scope(sid, as_of):
                if lim.get("reason"):
                    all_limit_reasons.append(lim["reason"])

        # 3. Parse structured constraints from question and active ad limits
        constraints = _parse_constraints(request, all_limit_reasons)

        # 4. Retrieve deliveries, outcomes, secondary metrics, and compute decision metrics
        decision_metrics: list[dict[str, Any]] = []
        candidates: list[dict[str, Any]] = []
        all_delivery_ids: set[str] = set()
        delivery_stats: dict[str, dict[str, Any]] = {}

        for s in scopes:
            sid = s["scope_id"]
            is_eligible_scope = (s["eligible"] == 1) and (s["max_spend_usd"] is not None) and (float(s["max_spend_usd"]) > 0)
            deliveries = self.store.get_deliveries(sid, as_of)
            tool_calls.append({"tool": "get_deliveries", "args": {"scope_id": sid, "as_of": as_of}, "count": len(deliveries)})

            # Group deliveries by ad_id within this scope (in case multiple deliveries exist)
            by_ad: dict[str, list[dict[str, Any]]] = {}
            for d in deliveries:
                all_delivery_ids.add(d["delivery_id"])
                by_ad.setdefault(d["ad_id"], []).append(d)

            for ad_id, dlist in sorted(by_ad.items()):
                # Compute per-delivery stats first for A/B lookups and citations
                total_spend = 0.0
                total_outcomes = 0
                any_outcome_pending = False
                any_outcome_missing = False
                outcome_settle_dates: list[str] = []

                total_num = 0
                total_den = 0
                any_sec_pending = False
                any_sec_missing = False
                sec_settle_dates: list[str] = []

                for d in dlist:
                    did = d["delivery_id"]
                    sp = float(d["spend_usd"])
                    total_spend += sp

                    out_row = self.store.get_latest_outcome(did, success_event, as_of)
                    sec_row = self.store.get_latest_secondary(did, sec_metric, as_of)

                    d_out_val = None
                    d_out_status = "unavailable"
                    if out_row is None:
                        any_outcome_missing = True
                    elif out_row["count"] is None:
                        any_outcome_pending = True
                        d_out_status = "pending"
                        if out_row.get("settles_on"):
                            outcome_settle_dates.append(out_row["settles_on"])
                        add_ref(out_row["report_id"], f"{s['region']} outcome report for {ad_id} pending (settles {out_row.get('settles_on')}).")
                    else:
                        d_out_val = int(out_row["count"])
                        d_out_status = "confirmed"
                        total_outcomes += d_out_val
                        add_ref(out_row["report_id"], f"{s['region']} outcome report for {ad_id}: {d_out_val} qualifying outcomes.")

                    d_sec_pct = None
                    d_sec_status = "unavailable"
                    d_sec_meets = None
                    if sec_row is None:
                        any_sec_missing = True
                    elif sec_row["numerator"] is None:
                        any_sec_pending = True
                        d_sec_status = "pending"
                        if sec_row.get("settles_on"):
                            sec_settle_dates.append(sec_row["settles_on"])
                        add_ref(sec_row["report_id"], f"{sec_metric} for {ad_id} in {s['region']} pending (settles {sec_row.get('settles_on')}).")
                    elif sec_row["denominator"] in (None, 0):
                        any_sec_missing = True
                        add_ref(sec_row["report_id"], f"{sec_metric} for {ad_id} in {s['region']} has zero denominator (unavailable).")
                    else:
                        num = int(sec_row["numerator"])
                        den = int(sec_row["denominator"])
                        total_num += num
                        total_den += den
                        d_sec_pct = _round2(100.0 * num / den)
                        d_sec_status = "confirmed"
                        d_sec_meets = _check_operator(d_sec_pct, sec_op, sec_limit)
                        add_ref(sec_row["report_id"], f"{sec_metric} was {num} of {den} ({d_sec_pct:g}%) over {sec_row['window_days']} days.")

                    delivery_stats[did] = {
                        "delivery_id": did,
                        "scope_id": sid,
                        "region": s["region"],
                        "ad_id": ad_id,
                        "delivery_date": d["delivery_date"],
                        "spend_usd": sp,
                        "impressions": d["impressions"],
                        "clicks": d["clicks"],
                        "video_starts": d.get("video_starts"),
                        "outcomes": d_out_val,
                        "outcome_status": d_out_status,
                        "sec_num": int(sec_row["numerator"]) if (sec_row and sec_row["numerator"] is not None) else None,
                        "sec_den": int(sec_row["denominator"]) if (sec_row and sec_row["denominator"] is not None) else None,
                        "sec_pct": d_sec_pct,
                        "sec_status": d_sec_status,
                        "sec_meets": d_sec_meets,
                    }

                # Determine aggregate primary status and value
                if any_outcome_pending:
                    out_status = "pending"
                    agg_outcomes: int | None = None
                elif any_outcome_missing:
                    out_status = "unavailable"
                    agg_outcomes = None
                else:
                    out_status = "confirmed"
                    agg_outcomes = total_outcomes

                # Determine aggregate secondary status and value
                if any_sec_pending:
                    sec_status = "pending"
                    sec_pct: float | None = None
                    sec_meets: bool | None = None
                elif any_sec_missing or total_den == 0:
                    sec_status = "unavailable"
                    sec_pct = None
                    sec_meets = None
                else:
                    sec_status = "confirmed"
                    sec_pct = _round2(100.0 * total_num / total_den)
                    sec_meets = _check_operator(sec_pct, sec_op, sec_limit)

                # Compute primary metric value
                primary_name = objective
                primary_unit = "USD"
                primary_val: float | None = None
                primary_status = out_status

                if objective == "cost_per_outcome":
                    primary_unit = "USD"
                    if out_status == "confirmed" and agg_outcomes is not None:
                        if agg_outcomes > 0:
                            primary_val = _round2(total_spend / agg_outcomes)
                        else:
                            primary_val = None
                            primary_status = "unavailable"
                elif objective == "max_confirmed_outcomes":
                    primary_unit = "count"
                    if out_status == "confirmed" and agg_outcomes is not None:
                        primary_val = agg_outcomes
                elif objective == "net_value":
                    primary_unit = "USD"
                    unit_val = constraints.per_ad_contribution.get(ad_id, outcome_val)
                    if out_status == "confirmed" and agg_outcomes is not None and unit_val is not None:
                        primary_val = _round2((unit_val - incentive_cost) * agg_outcomes - total_spend)
                    elif out_status == "confirmed" and unit_val is None:
                        primary_val = None
                        primary_status = "unavailable"

                dm_entry: dict[str, Any] = {
                    "ad_variant_id": ad_id,
                    "scope": {"scope_id": sid},
                    "spend_usd": _round2(total_spend),
                    "qualifying_outcomes": agg_outcomes,
                    "primary": {
                        "name": primary_name,
                        "value": primary_val,
                        "unit": primary_unit,
                        "status": primary_status,
                    },
                    "secondary": {
                        "name": sec_metric,
                        "value": sec_pct,
                        "unit": "percent",
                        "status": sec_status,
                        "operator": sec_op,
                        "limit": sec_limit,
                        "meets_limit": sec_meets,
                    },
                }
                decision_metrics.append(dm_entry)

                # Active ad limit check
                ad_limit = self.store.get_active_ad_limit(sid, ad_id, as_of)
                ad_cap = None
                ad_capacity_ok = True
                if ad_limit is not None:
                    if ad_limit.get("max_spend_usd") is not None:
                        ad_cap = float(ad_limit["max_spend_usd"])
                    if ad_limit.get("remaining_capacity") is not None and int(ad_limit["remaining_capacity"]) == 0:
                        ad_capacity_ok = False
                    if ad_cap is not None and ad_cap <= 0:
                        add_ref(ad_limit["limit_id"], f"{ad_id} in {s['region']} capped at $0: {ad_limit['reason'][:120]}")
                    elif ad_cap is not None:
                        add_ref(ad_limit["limit_id"], f"{ad_id} in {s['region']} ad limit {_fmt_money(ad_cap)}.")

                # Candidate qualification
                if not is_eligible_scope:
                    continue
                if not ad_capacity_ok or (ad_cap is not None and ad_cap <= 0):
                    continue
                if primary_status != "confirmed" or primary_val is None:
                    continue
                if sec_status != "confirmed" or sec_meets is not True:
                    continue
                if constraints.min_outcomes is not None and (agg_outcomes is None or agg_outcomes < constraints.min_outcomes):
                    continue
                if objective == "cost_per_outcome" and (agg_outcomes is None or agg_outcomes <= 0):
                    continue

                effective_cap = float(s["max_spend_usd"])
                if ad_cap is not None:
                    effective_cap = min(effective_cap, ad_cap)

                unit_val = constraints.per_ad_contribution.get(ad_id, outcome_val)
                net_per_dollar = (primary_val / total_spend) if (objective == "net_value" and total_spend > 0) else None
                candidates.append({
                    "scope_id": sid,
                    "region": s["region"],
                    "ad_id": ad_id,
                    "delivery_ids": [d["delivery_id"] for d in dlist],
                    "spend_usd": total_spend,
                    "qualifying_outcomes": agg_outcomes or 0,
                    "primary_val": primary_val,
                    "sec_pct": sec_pct if sec_pct is not None else 0.0,
                    "scope_cap": float(s["max_spend_usd"]),
                    "effective_cap": effective_cap,
                    "unit_val": unit_val,
                    "net_per_dollar": net_per_dollar,
                    "ad_limit_id": ad_limit["limit_id"] if ad_limit else None,
                })

        # 5. Rank candidates and allocate budget
        allocations: list[dict[str, Any]] = []
        remaining_budget = budget

        if constraints.full_budget_alternatives or constraints.single_complete_block:
            # Project whole outcomes at reservation price = effective_cap (or budget)
            scored_blocks: list[dict[str, Any]] = []
            for cand in candidates:
                res_price = min(cand["effective_cap"], budget)
                if cand["spend_usd"] <= 0 or res_price <= 0:
                    continue
                proj_out = math.floor(res_price * cand["qualifying_outcomes"] / cand["spend_usd"])
                if objective == "net_value" and cand["unit_val"] is not None:
                    proj_nv = _round2(proj_out * (cand["unit_val"] - incentive_cost) - res_price)
                    if proj_nv > 0:
                        scored_blocks.append({**cand, "res_price": res_price, "proj_out": proj_out, "proj_nv": proj_nv})
                else:
                    scored_blocks.append({**cand, "res_price": res_price, "proj_out": proj_out, "proj_nv": None})
            if objective == "net_value":
                scored_blocks.sort(key=lambda c: (-c["proj_nv"], -c["proj_out"], c["ad_id"]))
            else:
                scored_blocks.sort(key=lambda c: (-c["proj_out"], c["spend_usd"] / max(c["qualifying_outcomes"], 1), c["ad_id"]))
            if scored_blocks:
                best = scored_blocks[0]
                amt = _round2(best["res_price"])
                allocations.append({
                    "ad_variant_id": best["ad_id"],
                    "scope": {"scope_id": best["scope_id"]},
                    "allocation_usd": amt,
                })
                remaining_budget = _round2(budget - amt)
                for did in best["delivery_ids"]:
                    d = self.store.get_delivery(did)
                    if d:
                        add_ref(did, f"{best['ad_id']} ran in {best['region']} on {d['delivery_date']} and spent {_fmt_money(d['spend_usd'])}.")
        else:
            if objective == "cost_per_outcome":
                candidates.sort(key=lambda c: (c["primary_val"], -c["qualifying_outcomes"], c["sec_pct"] if sec_op.startswith("<") else -c["sec_pct"], c["ad_id"]))
            elif objective == "max_confirmed_outcomes":
                candidates.sort(key=lambda c: (-c["qualifying_outcomes"], c["spend_usd"] / max(c["qualifying_outcomes"], 1), c["ad_id"]))
            elif objective == "net_value":
                candidates = [c for c in candidates if c["primary_val"] > 0]
                candidates.sort(key=lambda c: (-(c["net_per_dollar"] or -1e9), -c["primary_val"], c["ad_id"]))

            remaining_scope_cap = {
                s["scope_id"]: float(s["max_spend_usd"])
                for s in scopes
                if s["eligible"] == 1 and s["max_spend_usd"] is not None
            }
            for cand in candidates:
                if remaining_budget <= 1e-6:
                    break
                sid = cand["scope_id"]
                sc_rem = remaining_scope_cap.get(sid, 0.0)
                if sc_rem <= 1e-6:
                    continue
                amt = min(remaining_budget, sc_rem, cand["effective_cap"])
                amt = _round2(amt)
                if amt <= 0:
                    continue
                allocations.append({
                    "ad_variant_id": cand["ad_id"],
                    "scope": {"scope_id": sid},
                    "allocation_usd": amt,
                })
                remaining_budget = _round2(remaining_budget - amt)
                remaining_scope_cap[sid] = _round2(sc_rem - amt)
                for did in cand["delivery_ids"]:
                    d = self.store.get_delivery(did)
                    if d:
                        add_ref(did, f"{cand['ad_id']} ran in {cand['region']} on {d['delivery_date']} and spent {_fmt_money(d['spend_usd'])}.")

        unallocated = _round2(max(0.0, budget - sum(a["allocation_usd"] for a in allocations)))

        # 6. Analyzed A/B comparisons
        comparisons: list[dict[str, Any]] = []
        ab_tests = self.store.get_ab_tests_for_deliveries(all_delivery_ids, as_of)
        tool_calls.append({"tool": "get_ab_tests", "args": {"deliveries": len(all_delivery_ids), "as_of": as_of}, "count": len(ab_tests)})

        for comp_id, rows in ab_tests.items():
            arm_map: dict[str, list[dict[str, Any]]] = {}
            for r in rows:
                arm_map.setdefault(r["arm_id"], []).append(r)
            arm_ids = sorted(arm_map.keys())
            arm_summaries: list[str] = []
            for aid in arm_ids:
                d_ids = [r["delivery_id"] for r in arm_map[aid]]
                sp_sum = 0.0
                out_sum = 0
                out_pending = False
                num_sum = 0
                den_sum = 0
                sec_pending = False
                ad_ids_in_arm = sorted({delivery_stats[d]["ad_id"] for d in d_ids if d in delivery_stats})
                for d in d_ids:
                    st = delivery_stats.get(d)
                    if not st:
                        continue
                    sp_sum += st["spend_usd"]
                    if st["outcome_status"] == "pending":
                        out_pending = True
                    elif st["outcomes"] is not None:
                        out_sum += st["outcomes"]
                    if st["sec_status"] == "pending":
                        sec_pending = True
                    elif st["sec_num"] is not None and st["sec_den"] is not None:
                        num_sum += st["sec_num"]
                        den_sum += st["sec_den"]
                ad_label = "/".join(ad_ids_in_arm) if ad_ids_in_arm else aid
                out_str = "pending" if out_pending else f"{out_sum} outcomes"
                cpo_str = f"{_fmt_money(sp_sum / out_sum)}/outcome" if (not out_pending and out_sum > 0) else "CPO unavailable"
                if sec_pending:
                    sec_str = f"{sec_metric} pending"
                elif den_sum > 0:
                    rate = _round2(100.0 * num_sum / den_sum)
                    ok = _check_operator(rate, sec_op, sec_limit)
                    sec_str = f"{rate:g}% ({num_sum}/{den_sum}, {'passes' if ok else 'fails'} {sec_op}{sec_limit:g}%)"
                else:
                    sec_str = f"{sec_metric} unavailable"
                arm_summaries.append(f"{aid} ({ad_label}, {','.join(d_ids)}): {_fmt_money(sp_sum)} spend, {out_str}, {cpo_str}, {sec_str}")

            sample_row = rows[0]
            varied_text = sample_row["changed_element"][:180]
            held_text = sample_row["held_fixed"][:180]
            comparisons.append({
                "status": "analyzed",
                "comparison_id": comp_id,
                "arms": arm_ids,
                "varied": [varied_text],
                "held_fixed": [held_text],
                "finding": "; ".join(arm_summaries) + ".",
            })
            add_ref(comp_id, f"Completed A/B comparison across {', '.join(arm_ids)} reported {sample_row['reported_on']}.")

        # 7. Video segment analysis & creative recommendations
        creative_recs: list[dict[str, Any]] = []
        best_video_rec: dict[str, Any] | None = None

        funded_deliveries: list[str] = []
        for a in allocations:
            for did, st in delivery_stats.items():
                if st["ad_id"] == a["ad_variant_id"] and st["scope_id"] == a["scope"]["scope_id"]:
                    funded_deliveries.append(did)

        for did in funded_deliveries:
            segs = self.store.get_video_segments(did, as_of)
            if len(segs) >= 2:
                tool_calls.append({"tool": "get_video_segments", "args": {"delivery_id": did, "as_of": as_of}, "count": len(segs)})
                opener = segs[0]
                op_rate = (100.0 * (opener["cta_clicks"] or 0) / opener["playbacks_at_start"]) if opener["playbacks_at_start"] > 0 else 0.0
                for seg in segs[1:]:
                    if seg["playbacks_at_start"] > 0 and seg.get("cta_clicks") is not None:
                        rate = 100.0 * seg["cta_clicks"] / seg["playbacks_at_start"]
                        if rate > op_rate + 1.0:
                            ts_ref = f"{_fmt_ts(seg['segment_start_ms'])}–{_fmt_ts(seg['segment_end_ms'])}"
                            st = delivery_stats[did]
                            rec = {
                                "ad_variant_id": st["ad_id"],
                                "element": "video opening",
                                "reference": ts_ref,
                                "proposed_change": f"Test opening with the {ts_ref} segment (CTA rate {rate:.2f}% vs {op_rate:.2f}% in the opening segment).",
                                "reason": f"{seg['cta_clicks']} CTA clicks across {seg['playbacks_at_start']} playbacks in {ts_ref} vs {opener['cta_clicks'] or 0}/{opener['playbacks_at_start']} at {_fmt_ts(opener['segment_start_ms'])}–{_fmt_ts(opener['segment_end_ms'])}.",
                                "source_id": seg["segment_report_id"],
                            }
                            if best_video_rec is None or rate > best_video_rec["_rate"]:
                                best_video_rec = {**rec, "_rate": rate}
                            add_ref(seg["segment_report_id"], f"Video segment {ts_ref} had {seg['cta_clicks']} CTA clicks from {seg['playbacks_at_start']} playbacks.")

        if best_video_rec is not None:
            best_video_rec.pop("_rate", None)
            creative_recs.append(best_video_rec)

        # Peer / archive reference extracts mentioned in question
        peer_ref_id: str | None = None
        for ref_did in constraints.reference_deliveries:
            d = self.store.get_delivery(ref_did)
            if d:
                ad = self.store.get_ad(d["ad_id"])
                src_type = ad["ad_source"] if ad else "unknown"
                brand = ad["brand"] if ad else "unknown"
                add_ref(
                    ref_did,
                    f"Referenced {src_type} extract ({brand}, {d['ad_id']}) on {d['delivery_date']}: "
                    f"{_fmt_money(d['spend_usd'])} spend, {d['impressions']} impressions, {d['clicks']} clicks. "
                    f"Use as idea/context only unless goal, audience, and window match.",
                )
                if src_type == "peer" and ad and constraints.requests_creative_edit:
                    peer_ref_id = d["ad_id"]
                    copy_snippet = (ad.get("ad_copy") or "").strip()[:100]
                    cta_txt = ad.get("cta") or "none"
                    creative_recs.append({
                        "ad_variant_id": allocations[0]["ad_variant_id"] if allocations else None,
                        "element": "peer-inspired opening copy/angle",
                        "reference": f"{ref_did} ({brand}, {d['ad_id']}, CTA: {cta_txt})",
                        "proposed_change": f"Test adapting the {brand} framing ('{copy_snippet}') for the client's qualifying offer in a controlled A/B test.",
                        "reason": f"Inspired by peer creative {d['ad_id']}; peer engagement is not a direct outcome benchmark without matching goal and window.",
                        "source_id": ref_did,
                    })

        # Placement approval creative requirement note
        if constraints.requires_creative_note and allocations:
            top_ad = self.store.get_ad(allocations[0]["ad_variant_id"])
            copy_txt = (top_ad.get("ad_copy") or "").strip()[:120] if top_ad else ""
            if not creative_recs:
                creative_recs.append({
                    "ad_variant_id": allocations[0]["ad_variant_id"],
                    "element": "placement approval element",
                    "reference": f"ad_copy: {copy_txt}" if copy_txt else "shipped creative",
                    "proposed_change": f"Keep required element visible: {constraints.requires_creative_note}.",
                    "reason": "Required by the placement approval note in the request.",
                    "source_id": case_id,
                })

        # 8. Proposed follow-up test when requested or when test quote is present
        if (constraints.test_quote is not None) or (best_video_rec is not None) or (constraints.requests_test and not ab_tests):
            prop_arms = ["current control creative", "single-element test variant"]
            varied = ["opening scene"] if best_video_rec is not None else ["single targeted creative element"]
            if peer_ref_id:
                prop_arms = ["current client creative", f"peer-inspired angle ({peer_ref_id})"]
                varied = ["opening copy/visual angle"]
            proposed: dict[str, Any] = {
                "status": "proposed",
                "comparison_id": None,
                "arms": prop_arms,
                "varied": varied,
                "held_fixed": ["eligible audience", "placement", "offer", "CTA", "destination", "equal arm spend"],
                "decision_rule": (
                    f"Switch only if the variant improves {objective} on {success_event} and "
                    f"{sec_metric} stays {sec_op} {sec_limit:g}% after both arms settle."
                ),
            }
            if constraints.test_quote is not None:
                tq = constraints.test_quote
                est_cost = tq["estimated_cost_usd"]
                fits_budget = (unallocated + 1e-6 >= est_cost) and tq["sample_feasible"]
                proposed["estimated_cost_usd"] = est_cost
                proposed["available_for_test_usd"] = unallocated
                proposed["fits_budget"] = bool(fits_budget)
                if constraints.test_deadline is not None and tq.get("result_date"):
                    res_dt = _parse_date(tq["result_date"])
                    if res_dt is not None:
                        proposed["fits_deadline"] = bool(res_dt <= constraints.test_deadline)
                        proposed["estimated_result_date"] = tq["result_date"]
                elif constraints.test_deadline is not None:
                    proposed["fits_deadline"] = None
            comparisons.append(proposed)

        # 9. Concise, grounded rationale
        rationale_parts: list[str] = []
        if allocations:
            parts = [
                f"{a['ad_variant_id']} in {scope_map[a['scope']['scope_id']]['region']} ({_fmt_money(a['allocation_usd'])})"
                for a in allocations
            ]
            rationale_parts.append(f"Funded {', '.join(parts)} within {sec_metric} {sec_op} {sec_limit:g}%.")
        else:
            rationale_parts.append(
                f"Allocated $0 because no eligible placement/ad had settled outcomes clearing {sec_metric} {sec_op} {sec_limit:g}% and active caps."
            )
        if unallocated > 0:
            rationale_parts.append(f"Left {_fmt_money(unallocated)} unallocated due to scope/ad caps or insufficient settled evidence.")
        else:
            rationale_parts.append("Full budget deployed within eligible caps.")
        if ab_tests:
            rationale_parts.append(f"Incorporated {len(ab_tests)} completed A/B comparison(s) available by {as_of}.")
        if constraints.test_quote is not None:
            tq = constraints.test_quote
            rationale_parts.append(
                f"Proposed test estimated at {_fmt_money(tq['estimated_cost_usd'])} vs {_fmt_money(unallocated)} remaining."
            )

        output_row = {
            "case_id": case_id,
            "allocations_json": allocations,
            "unallocated_budget_usd": unallocated,
            "decision_metrics_json": decision_metrics,
            "creative_recommendations_json": creative_recs,
            "comparisons_json": comparisons,
            "evidence_refs_json": evidence_refs,
            "rationale": " ".join(rationale_parts),
        }

        trace = {
            "case_id": case_id,
            "campaign_id": campaign_id,
            "as_of": as_of,
            "objective": objective,
            "budget_usd": budget,
            "allocated_usd": _round2(budget - unallocated),
            "unallocated_budget_usd": unallocated,
            "num_allocations": len(allocations),
            "num_decision_metrics": len(decision_metrics),
            "num_ab_tests": len(ab_tests),
            "num_creative_recs": len(creative_recs),
            "num_evidence_refs": len(evidence_refs),
            "tool_calls": tool_calls,
            "constraints_detected": {
                "min_outcomes": constraints.min_outcomes,
                "per_ad_contribution": constraints.per_ad_contribution,
                "full_budget_alternatives": constraints.full_budget_alternatives,
                "single_complete_block": constraints.single_complete_block,
                "reference_deliveries": constraints.reference_deliveries,
                "has_test_quote": constraints.test_quote is not None,
            },
            "model_usage": {
                "provider": "local-deterministic-engine",
                "model": "none (zero external LLM API calls)",
                "input_tokens": 0,
                "output_tokens": 0,
                "cost_usd": 0.0,
            },
        }

        return output_row, trace
