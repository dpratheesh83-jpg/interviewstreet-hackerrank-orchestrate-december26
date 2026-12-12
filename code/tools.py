"""Grounded retrieval tools over the campaign briefs and SQLite datasets."""

from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from typing import Any


class EvidenceStore:
    """Read-only indexed interface to all dataset SQLite databases and briefs."""

    def __init__(self, dataset_dir: str | Path):
        self.dataset_dir = Path(dataset_dir)
        self.briefs: dict[str, str] = {}
        self.ads: dict[str, dict[str, Any]] = {}
        self.ads_by_campaign: dict[str, list[dict[str, Any]]] = {}
        self.scopes: dict[str, dict[str, Any]] = {}
        self.scopes_by_case: dict[str, list[dict[str, Any]]] = {}
        self.deliveries: dict[str, dict[str, Any]] = {}
        self.deliveries_by_scope: dict[str, list[dict[str, Any]]] = {}
        self.outcomes_by_delivery: dict[str, list[dict[str, Any]]] = {}
        self.secondary_by_delivery: dict[str, list[dict[str, Any]]] = {}
        self.limits_by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self.limits_by_scope: dict[str, list[dict[str, Any]]] = {}
        self.ab_tests_by_comparison: dict[str, list[dict[str, Any]]] = {}
        self.ab_comparisons_by_delivery: dict[str, set[str]] = {}
        self.video_segments_by_delivery: dict[str, list[dict[str, Any]]] = {}
        self._load_all()

    def _query(self, db_name: str, sql: str) -> list[dict[str, Any]]:
        db_path = self.dataset_dir / db_name
        con = sqlite3.connect(str(db_path))
        con.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in con.execute(sql).fetchall()]
        finally:
            con.close()

    def _load_all(self) -> None:
        # Load campaign briefs
        briefs_dir = self.dataset_dir / "campaign_briefs"
        if briefs_dir.is_dir():
            for p in sorted(briefs_dir.glob("*.md")):
                text = p.read_text(encoding="utf-8", errors="replace")
                self.briefs[p.stem] = text
                # Also index by campaign_id mentioned in the brief if present
                for line in text.splitlines()[:15]:
                    if "campaign_" in line:
                        for token in line.replace(":", " ").replace("`", " ").split():
                            if token.startswith("campaign_") and token[9:].isdigit():
                                self.briefs[token] = text

        # Ads catalog
        for row in self._query("ads.sqlite", "SELECT * FROM ads"):
            self.ads[row["ad_id"]] = row
            self.ads_by_campaign.setdefault(row["campaign_id"], []).append(row)

        # Case scopes
        for row in self._query("case_scopes.sqlite", "SELECT * FROM case_scopes"):
            self.scopes[row["scope_id"]] = row
            if row["case_id"] is not None:
                self.scopes_by_case.setdefault(row["case_id"], []).append(row)

        # Deliveries
        for row in self._query("delivery_report.sqlite", "SELECT * FROM delivery_report"):
            self.deliveries[row["delivery_id"]] = row
            self.deliveries_by_scope.setdefault(row["scope_id"], []).append(row)

        # Outcome reports
        for row in self._query("outcome_reports.sqlite", "SELECT * FROM outcome_reports"):
            self.outcomes_by_delivery.setdefault(row["delivery_id"], []).append(row)

        # Secondary reports
        for row in self._query("secondary_reports.sqlite", "SELECT * FROM secondary_reports"):
            self.secondary_by_delivery.setdefault(row["delivery_id"], []).append(row)

        # Ad limits
        for row in self._query("ad_limits.sqlite", "SELECT * FROM ad_limits"):
            key = (row["scope_id"], row["ad_id"])
            self.limits_by_scope_ad.setdefault(key, []).append(row)
            self.limits_by_scope.setdefault(row["scope_id"], []).append(row)

        # A/B tests
        for row in self._query("ab_tests.sqlite", "SELECT * FROM ab_tests"):
            self.ab_tests_by_comparison.setdefault(row["comparison_id"], []).append(row)
            self.ab_comparisons_by_delivery.setdefault(row["delivery_id"], set()).add(row["comparison_id"])

        # Video segment metrics
        for row in self._query("video_segment_metrics.sqlite", "SELECT * FROM video_segment_metrics"):
            self.video_segments_by_delivery.setdefault(row["delivery_id"], []).append(row)

    def get_brief(self, campaign_id: str) -> str:
        return self.briefs.get(campaign_id, "")

    def get_case_scopes(self, case_id: str) -> list[dict[str, Any]]:
        return list(self.scopes_by_case.get(case_id, []))

    def get_scope(self, scope_id: str) -> dict[str, Any] | None:
        return self.scopes.get(scope_id)

    def get_deliveries(self, scope_id: str, as_of: str) -> list[dict[str, Any]]:
        return [
            d for d in self.deliveries_by_scope.get(scope_id, [])
            if d["delivery_date"] <= as_of
        ]

    def get_delivery(self, delivery_id: str) -> dict[str, Any] | None:
        return self.deliveries.get(delivery_id)

    def get_latest_outcome(self, delivery_id: str, event: str, as_of: str) -> dict[str, Any] | None:
        candidates = [
            r for r in self.outcomes_by_delivery.get(delivery_id, [])
            if r["event"] == event and r["stage"] == "outcome" and r["reported_on"] <= as_of
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda r: (r["reported_on"], r["report_id"]))
        return candidates[-1]

    def get_latest_funnel_events(self, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
        latest: dict[str, dict[str, Any]] = {}
        for r in self.outcomes_by_delivery.get(delivery_id, []):
            if r["stage"] != "funnel" or r["reported_on"] > as_of:
                continue
            prev = latest.get(r["event"])
            if prev is None or (r["reported_on"], r["report_id"]) > (prev["reported_on"], prev["report_id"]):
                latest[r["event"]] = r
        return list(latest.values())

    def get_latest_secondary(self, delivery_id: str, metric: str, as_of: str) -> dict[str, Any] | None:
        candidates = [
            r for r in self.secondary_by_delivery.get(delivery_id, [])
            if r["metric"] == metric and r["reported_on"] <= as_of
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda r: (r["reported_on"], r["report_id"]))
        return candidates[-1]

    def get_active_ad_limit(self, scope_id: str, ad_id: str, as_of: str) -> dict[str, Any] | None:
        candidates = [
            r for r in self.limits_by_scope_ad.get((scope_id, ad_id), [])
            if r["reported_on"] <= as_of and r["effective_on"] <= as_of
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda r: (r["effective_on"], r["reported_on"], r["limit_id"]))
        return candidates[-1]

    def get_active_limits_for_scope(self, scope_id: str, as_of: str) -> list[dict[str, Any]]:
        seen_ads: dict[str, dict[str, Any]] = {}
        for r in self.limits_by_scope.get(scope_id, []):
            if r["reported_on"] <= as_of and r["effective_on"] <= as_of:
                prev = seen_ads.get(r["ad_id"])
                key = (r["effective_on"], r["reported_on"], r["limit_id"])
                if prev is None or key > (prev["effective_on"], prev["reported_on"], prev["limit_id"]):
                    seen_ads[r["ad_id"]] = r
        return list(seen_ads.values())

    def get_ad(self, ad_id: str) -> dict[str, Any] | None:
        return self.ads.get(ad_id)

    def get_campaign_ads(self, campaign_id: str) -> list[dict[str, Any]]:
        return list(self.ads_by_campaign.get(campaign_id, []))

    def get_ab_tests_for_deliveries(self, delivery_ids: set[str], as_of: str) -> dict[str, list[dict[str, Any]]]:
        comp_ids: set[str] = set()
        for did in delivery_ids:
            comp_ids.update(self.ab_comparisons_by_delivery.get(did, set()))
        result: dict[str, list[dict[str, Any]]] = {}
        for cid in sorted(comp_ids):
            rows = [r for r in self.ab_tests_by_comparison.get(cid, []) if r["reported_on"] <= as_of]
            if rows:
                result[cid] = sorted(rows, key=lambda r: (r["arm_id"], r["delivery_id"]))
        return result

    def get_video_segments(self, delivery_id: str, as_of: str) -> list[dict[str, Any]]:
        segs = [
            r for r in self.video_segments_by_delivery.get(delivery_id, [])
            if r["reported_on"] <= as_of
        ]
        segs.sort(key=lambda r: (r["segment_start_ms"], r["segment_end_ms"]))
        return segs

    def media_exists(self, media_path: str) -> bool:
        if not media_path:
            return False
        return (self.dataset_dir / media_path).is_file()
