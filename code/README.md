# Campaign Strategist Agent & Evaluator

A grounded, deterministic Python (standard library only) agent and end-to-end evaluator for the **Are the Campaigns Working?** challenge (HackerRank Orchestrate, December 2026).

## Architecture

- `tools.py` — `EvidenceStore`: Read-only indexed retrieval layer over all 9 SQLite databases (`ads.sqlite`, `case_scopes.sqlite`, `delivery_report.sqlite`, `outcome_reports.sqlite`, `secondary_reports.sqlite`, `ad_limits.sqlite`, `ab_tests.sqlite`, `video_segment_metrics.sqlite`) and the 30 `campaign_briefs/*.md` files. Enforces `as_of` cutoffs on deliveries, outcomes, secondary reports, ad limits (`effective_on <= as_of` and `reported_on <= as_of`), A/B tests, and video segments.
- `agent.py` — `CampaignStrategistAgent`:
  - Retrieves brief, scopes, deliveries, outcomes, funnel counts, secondary metrics, active ad limits, creative catalog metadata, completed A/B comparisons, video segment engagement, and referenced `delivery_NNNN` extracts.
  - Parses request-level constraints from the question and active `ad_limits.reason` text (minimum confirmed outcome thresholds, signed per-ad contribution terms, single-block / full-budget alternative rules, placement approval creative requirements, and test slot quotes with sample size, daily assignment rate, and delivery/review timing).
  - Computes primary (`cost_per_outcome`, `max_confirmed_outcomes`, `net_value`) and secondary metrics with explicit `confirmed`, `pending`, and `unavailable` statuses and strict `<=` / `>=` guardrail checks.
  - Allocates budget across eligible scopes and qualifying ads respecting `budget_usd`, `scope.max_spend_usd`, and active `ad_limits`, leaving unsupported or capped spend in `unallocated_budget_usd`.
  - Analyzes completed A/B comparisons (`status: "analyzed"`) and designs proposed follow-up tests (`status: "proposed"`) with cost/budget/deadline feasibility when quotes are supplied.
  - Proposes timestamped video opening edits when later segments outperform the opening segment on CTA click rate.
- `main.py` — CLI entry point that runs the agent across `dataset/marketing_requests.csv`, writes `output.csv` at the repository root (UTF-8, LF line endings, compact single-line JSON), and records per-case traces at `code/traces/run_traces.jsonl`.
- `evaluation/main.py` — End-to-end evaluator reviewing **Evidence**, **Reasoning**, and **Decision** checks across all 500 scored requests plus exact allocation comparison against the 37 worked sample plans. Outputs `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Setup

No third-party packages or API keys are required. Uses Python 3.10+ standard library only.

## Reproduce `output.csv` and Evaluation Reports

From the repository root:

```bash
python3 code/main.py
python3 code/evaluation/main.py
```

On Windows, replace `python3` with the path to your Python 3 interpreter (e.g., `py` or `python`).

## How Comparisons Are Used

- Every completed A/B comparison (`ab_tests.sqlite`) whose `reported_on <= as_of` and whose deliveries belong to the case is aggregated per arm with spend, qualifying outcomes, cost per outcome, secondary rate, guardrail pass/fail, and pending state.
- Proposed tests (`status: "proposed"`) state `arms`, `varied`, `held_fixed`, and a metric-and-guardrail `decision_rule`. When test prices or dates appear in the request or active `ad_limits`, `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` are computed explicitly.

## How the Evaluator Reviews Decisions

1. **Evidence:** Schema header, case ID coverage, non-empty `evidence_refs_json`, and trace presence.
2. **Reasoning:** Valid JSON arrays, non-empty rationale, exact secondary guardrail operator consistency (`meets_limit`), and required fields on analyzed/proposed comparisons.
3. **Decision:** Budget reconciliation (`sum(allocations) + unallocated_budget_usd == budget_usd`), scope eligibility and caps, active `ad_limits` caps and capacity, primary confirmation status, and secondary guardrail compliance.

## Reproducibility & Nondeterminism

- Fully deterministic: zero LLM sampling, zero external network calls, zero API costs.
- Rerunning `code/main.py` on the same dataset produces byte-for-byte identical `output.csv`.
