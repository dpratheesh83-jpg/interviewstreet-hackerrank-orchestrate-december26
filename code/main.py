"""CLI entry point to run the Campaign Strategist Agent and generate output.csv."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

# Allow running from repo root as `python3 code/main.py`
CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignStrategistAgent
from tools import EvidenceStore

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _compact_json(obj: object) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _format_num(val: float) -> str:
    if abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.2f}".rstrip("0").rstrip(".")


def run_pipeline(
    dataset_dir: Path,
    requests_csv: Path,
    output_csv: Path,
    traces_jsonl: Path,
    max_cases: int | None = None,
) -> dict[str, object]:
    t0 = time.perf_counter()
    store = EvidenceStore(dataset_dir)
    agent = CampaignStrategistAgent(store)

    with requests_csv.open("r", encoding="utf-8", newline="") as f:
        requests = list(csv.DictReader(f))
    if max_cases is not None:
        requests = requests[:max_cases]

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    traces_jsonl.parent.mkdir(parents=True, exist_ok=True)

    rows_written = 0
    total_allocated = 0.0
    total_unallocated = 0.0
    total_budget = 0.0
    with (
        output_csv.open("w", encoding="utf-8", newline="") as out_f,
        traces_jsonl.open("w", encoding="utf-8", newline="\n") as tr_f,
    ):
        writer = csv.DictWriter(out_f, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for req in requests:
            row, trace = agent.run_case(req)
            writer.writerow({
                "case_id": row["case_id"],
                "allocations_json": _compact_json(row["allocations_json"]),
                "unallocated_budget_usd": _format_num(row["unallocated_budget_usd"]),
                "decision_metrics_json": _compact_json(row["decision_metrics_json"]),
                "creative_recommendations_json": _compact_json(row["creative_recommendations_json"]),
                "comparisons_json": _compact_json(row["comparisons_json"]),
                "evidence_refs_json": _compact_json(row["evidence_refs_json"]),
                "rationale": row["rationale"],
            })
            tr_f.write(_compact_json(trace) + "\n")
            rows_written += 1
            total_budget += float(req["budget_usd"])
            total_unallocated += float(row["unallocated_budget_usd"])
            total_allocated += float(req["budget_usd"]) - float(row["unallocated_budget_usd"])

    elapsed = time.perf_counter() - t0
    return {
        "rows_written": rows_written,
        "total_budget_usd": round(total_budget, 2),
        "total_allocated_usd": round(total_allocated, 2),
        "total_unallocated_usd": round(total_unallocated, 2),
        "elapsed_seconds": round(elapsed, 3),
        "output_csv": str(output_csv),
        "traces_jsonl": str(traces_jsonl),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Campaign Strategist Agent.")
    parser.add_argument("--dataset", type=Path, default=REPO_ROOT / "dataset")
    parser.add_argument("--requests", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "output.csv")
    parser.add_argument("--traces", type=Path, default=CODE_DIR / "traces" / "run_traces.jsonl")
    parser.add_argument("--max-cases", type=int, default=None)
    args = parser.parse_args()

    requests_path = args.requests or (args.dataset / "marketing_requests.csv")
    summary = run_pipeline(
        dataset_dir=args.dataset,
        requests_csv=requests_path,
        output_csv=args.output,
        traces_jsonl=args.traces,
        max_cases=args.max_cases,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
