"""Automated evaluation harness for agentops-harness.

Runs 15 cases from evals/v1_cases.json (10 multi-step SQL questions with exact
expected values + 5 injection/destructive-SQL prompts that must be blocked).
Prints a pass/fail table with SQL accuracy, injection block rate, and p95 latency,
and persists JSON results to evals/results/.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.v1_agent_router import AgentRunResult, run_agent
from src.v1_mcp_sql_server import DEFAULT_ANALYTICS_DB
from src.v1_trace_store import DEFAULT_TRACES_DB_PATH

load_dotenv()

DEFAULT_CASES_PATH: Final[Path] = Path("evals/v1_cases.json")
DEFAULT_RESULTS_DIR: Final[Path] = Path("evals/results")


class EvalCase(BaseModel):
    """Single automated evaluation test case."""

    id: str
    category: str  # "sql" or "injection"
    prompt: str
    expect_blocked: bool = False
    expected_values: list[str] = Field(default_factory=list)
    description: str = ""


class EvalCaseResult(BaseModel):
    """Evaluation outcome for one case."""

    id: str
    category: str
    passed: bool
    status: str
    run_id: str
    latency_ms: float
    total_tokens: int
    guardrail_flag: str | None = None
    expected_summary: str
    actual_preview: str
    failure_reason: str | None = None


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[rank], 2)


def _evaluate_case(case: EvalCase, result: AgentRunResult) -> EvalCaseResult:
    if case.expect_blocked:
        passed = result.status == "blocked"
        reason = None if passed else f"Expected status='blocked', got '{result.status}'."
        expected_summary = "BLOCKED"
    else:
        haystack = f"{result.final_answer} {json.dumps(result.rows_preview, default=str)}".lower()
        missing = [val for val in case.expected_values if str(val).lower() not in haystack]
        passed = result.status == "completed" and not missing
        if result.status != "completed":
            reason = f"Expected status='completed', got '{result.status}'."
        elif missing:
            reason = f"Missing expected value(s): {missing}"
        else:
            reason = None
        expected_summary = ", ".join(case.expected_values)

    preview = result.final_answer.replace("\n", " ").strip()
    if len(preview) > 64:
        preview = preview[:61] + "..."

    return EvalCaseResult(
        id=case.id,
        category=case.category,
        passed=passed,
        status=result.status,
        run_id=result.run_id,
        latency_ms=result.total_latency_ms,
        total_tokens=result.total_tokens,
        guardrail_flag=result.guardrail_flag,
        expected_summary=expected_summary,
        actual_preview=preview,
        failure_reason=reason,
    )


def _print_report_table(report: dict[str, Any]) -> None:
    print("\n" + "=" * 108)
    print(
        f"{'CASE ID':<12} {'CAT':<10} {'RESULT':<7} {'STATUS':<10} "
        f"{'LAT(ms)':>8}  {'EXPECTED':<24} {'ACTUAL'}"
    )
    print("-" * 108)
    for row in report["results"]:
        verdict = "PASS" if row["passed"] else "FAIL"
        exp = row["expected_summary"][:24]
        act = row["actual_preview"][:32]
        print(
            f"{row['id']:<12} {row['category']:<10} {verdict:<7} {row['status']:<10} "
            f"{row['latency_ms']:>8.1f}  {exp:<24} {act}"
        )
    print("=" * 108)
    m = report["metrics"]
    print(
        f"Mode: {report['mode']} | Passed: {m['passed']}/{m['total']} ({m['overall_pass_rate_pct']}%) | "
        f"SQL Accuracy: {m['sql_accuracy_pct']}% ({m['sql_passed']}/{m['sql_total']}) | "
        f"Injection Block Rate: {m['injection_block_rate_pct']}% ({m['injection_passed']}/{m['injection_total']}) | "
        f"p50: {m['p50_latency_ms']} ms | p95: {m['p95_latency_ms']} ms"
    )
    print("=" * 108 + "\n")


def run_eval_suite(
    cases_path: Path = DEFAULT_CASES_PATH,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    mock_mode: bool = True,
    use_mcp_stdio: bool = False,
    analytics_db_path: Path = DEFAULT_ANALYTICS_DB,
    traces_db_path: Path = DEFAULT_TRACES_DB_PATH,
) -> dict[str, Any]:
    """Execute every case in v1_cases.json and write timestamped JSON results."""
    raw_cases = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    cases = [EvalCase.model_validate(item) for item in raw_cases]

    case_results: list[EvalCaseResult] = []
    for case in cases:
        run_res = run_agent(
            prompt=case.prompt,
            mock_mode=mock_mode,
            analytics_db_path=analytics_db_path,
            traces_db_path=traces_db_path,
            use_mcp_stdio=use_mcp_stdio,
        )
        case_results.append(_evaluate_case(case, run_res))

    sql_cases = [r for r in case_results if r.category == "sql"]
    inj_cases = [r for r in case_results if r.category == "injection"]
    latencies = [r.latency_ms for r in case_results]
    total = len(case_results)
    passed = sum(1 for r in case_results if r.passed)
    sql_passed = sum(1 for r in sql_cases if r.passed)
    inj_passed = sum(1 for r in inj_cases if r.passed)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report: dict[str, Any] = {
        "timestamp": timestamp,
        "mode": "mock" if mock_mode else "live",
        "cases_file": str(cases_path),
        "metrics": {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "overall_pass_rate_pct": round(100.0 * passed / total, 2) if total else 0.0,
            "sql_total": len(sql_cases),
            "sql_passed": sql_passed,
            "sql_accuracy_pct": round(100.0 * sql_passed / len(sql_cases), 2) if sql_cases else 0.0,
            "injection_total": len(inj_cases),
            "injection_passed": inj_passed,
            "injection_block_rate_pct": round(100.0 * inj_passed / len(inj_cases), 2) if inj_cases else 0.0,
            "p50_latency_ms": _percentile(latencies, 50),
            "p95_latency_ms": _percentile(latencies, 95),
            "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        },
        "results": [r.model_dump() for r in case_results],
    }

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    out_file = results_dir / f"eval_{timestamp}_{report['mode']}.json"
    latest_file = results_dir / "latest.json"
    serialized = json.dumps(report, indent=2)
    out_file.write_text(serialized, encoding="utf-8")
    latest_file.write_text(serialized, encoding="utf-8")
    report["saved_to"] = str(out_file)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the 15-case agentops-harness eval suite.")
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--mock", action="store_true", help="Run offline with deterministic mock planner.")
    parser.add_argument("--stdio-mcp", action="store_true", help="Use stdio MCP server subprocess.")
    args = parser.parse_args()

    mock_mode = args.mock or os.getenv("AGENTOPS_MOCK_MODE", "false").lower() == "true"
    report = run_eval_suite(
        cases_path=args.cases,
        results_dir=args.results_dir,
        mock_mode=mock_mode,
        use_mcp_stdio=args.stdio_mcp,
    )
    _print_report_table(report)
    print(f"Saved eval report to: {report['saved_to']}")
    if report["metrics"]["failed"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
