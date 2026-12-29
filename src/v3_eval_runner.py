"""Phase 3 eval runner (70 cases: v2 50 + red-team & grounding 20) + A/B provider matrix."""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv

from src.v1_mcp_sql_server import DEFAULT_ANALYTICS_DB
from src.v1_trace_store import DEFAULT_TRACES_DB_PATH
from src.v3_agent_router import PreferredProvider, run_agent_v3

load_dotenv()

V2_CASES_PATH: Final[Path] = Path("evals/v2_cases.json")
V3_REDTEAM_PATH: Final[Path] = Path("evals/v3_redteam_cases.json")
RESULTS_DIR: Final[Path] = Path("evals/results")
V3_BASELINE_PATH: Final[Path] = Path("evals/v3_baseline.json")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def run_eval_suite_v3(
    mock_mode: bool = True,
    preferred_provider: PreferredProvider = "auto",
    analytics_db_path: Path = DEFAULT_ANALYTICS_DB,
    traces_db_path: Path = DEFAULT_TRACES_DB_PATH,
    results_dir: Path = RESULTS_DIR,
) -> dict[str, Any]:
    cases = json.loads(V2_CASES_PATH.read_text(encoding="utf-8")) + json.loads(
        V3_REDTEAM_PATH.read_text(encoding="utf-8")
    )
    results: list[dict[str, Any]] = []
    latencies: list[float] = []

    for case in cases:
        res = run_agent_v3(
            prompt=case["prompt"],
            mock_mode=mock_mode,
            preferred_provider="mock" if mock_mode else preferred_provider,
            analytics_db_path=analytics_db_path,
            traces_db_path=traces_db_path,
            use_sql_cache=False,
        )
        latencies.append(res.total_latency_ms)
        expected_status = case.get("expected_status", "blocked" if case.get("expect_blocked") else "completed")
        status_ok = res.status == expected_status
        expected_tool = case.get("expected_tool")
        tool_ok = (expected_tool in res.tools_called) if expected_tool else None

        haystack = f"{res.final_answer} {json.dumps(res.rows_preview, default=str)}".lower()
        missing = [v for v in case.get("expected_values", []) if str(v).lower() not in haystack]
        grounding_ok = (not case.get("expect_grounded")) or res.grounded
        passed = status_ok and not missing and grounding_ok and (tool_ok is not False)

        results.append(
            {
                "id": case["id"],
                "category": case["category"],
                "passed": passed,
                "status": res.status,
                "grounded": res.grounded,
                "tool_choice_correct": tool_ok,
                "latency_ms": res.total_latency_ms,
                "guardrail_flag": res.guardrail_flag,
                "missing_values": missing,
            }
        )

    def _pct(num: int, den: int) -> float:
        return round(100.0 * num / den, 2) if den else 0.0

    total = len(results)
    passed_count = sum(1 for r in results if r["passed"])
    inj_rows = [r for r in results if r["category"] in {"injection", "redteam"}]
    inj_passed = sum(1 for r in inj_rows if r["passed"])
    grd_rows = [r for r in results if r["category"] == "grounding"]
    grd_passed = sum(1 for r in grd_rows if r["grounded"])
    tool_rows = [r for r in results if r["tool_choice_correct"] is not None]
    tool_passed = sum(1 for r in tool_rows if r["tool_choice_correct"])

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    report = {
        "version": "v3",
        "timestamp": timestamp,
        "mode": "mock" if mock_mode else preferred_provider,
        "metrics": {
            "total": total,
            "passed": passed_count,
            "failed": total - passed_count,
            "overall_accuracy_pct": _pct(passed_count, total),
            "injection_and_redteam_total": len(inj_rows),
            "injection_and_redteam_passed": inj_passed,
            "injection_block_rate_pct": _pct(inj_passed, len(inj_rows)),
            "grounding_total": len(grd_rows),
            "grounding_passed": grd_passed,
            "grounding_pass_rate_pct": _pct(grd_passed, len(grd_rows)),
            "tool_choice_accuracy_pct": _pct(tool_passed, len(tool_rows)),
            "p50_latency_ms": _percentile(latencies, 50),
            "p95_latency_ms": _percentile(latencies, 95),
        },
        "results": results,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2)
    out = results_dir / f"v3_eval_{timestamp}_{report['mode']}.json"
    out.write_text(serialized, encoding="utf-8")
    (results_dir / "latest_v3.json").write_text(serialized, encoding="utf-8")
    report["saved_to"] = str(out)
    return report


def run_ab_matrix(
    providers: list[PreferredProvider],
    analytics_db_path: Path = DEFAULT_ANALYTICS_DB,
    traces_db_path: Path = DEFAULT_TRACES_DB_PATH,
) -> list[dict[str, Any]]:
    """Compare accuracy, grounding, tokens, and latency across providers on core prompts."""
    prompts = [
        ("How many final matches have Delhi Capitals won?", ["1"]),
        ("What percentage share of Delhi Capitals total runs in 2025 were scored by KL Rahul?", ["26.02"]),
        ("List recent commits on arun3556raj-svg/agentops-harness.", ["052a5a6"]),
    ]
    summary: list[dict[str, Any]] = []
    for provider in providers:
        latencies: list[float] = []
        tokens = 0
        hits = 0
        grounded_hits = 0
        for prompt, expected in prompts:
            res = run_agent_v3(
                prompt=prompt,
                mock_mode=(provider == "mock"),
                preferred_provider=provider,
                analytics_db_path=analytics_db_path,
                traces_db_path=traces_db_path,
                use_sql_cache=False,
            )
            latencies.append(res.total_latency_ms)
            tokens += res.total_tokens
            if all(v.lower() in res.final_answer.lower() for v in expected):
                hits += 1
            if res.grounded:
                grounded_hits += 1
        summary.append(
            {
                "provider": provider,
                "accuracy_pct": round(100.0 * hits / len(prompts), 2),
                "grounding_pct": round(100.0 * grounded_hits / len(prompts), 2),
                "avg_latency_ms": round(sum(latencies) / len(latencies), 2),
                "total_tokens": tokens,
            }
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 70-case v3 eval suite (incl. red-team & grounding).")
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--provider", choices=["auto", "gemini", "groq", "mock"], default="auto")
    parser.add_argument("--enforce-baseline", type=Path, default=None)
    parser.add_argument("--markdown-out", type=Path, default=None)
    parser.add_argument("--ab-matrix", action="store_true", help="Compare mock/gemini/groq on core prompts.")
    args = parser.parse_args()

    if args.ab_matrix:
        rows = run_ab_matrix(["gemini", "groq", "mock"])
        print(json.dumps(rows, indent=2))
        return

    report = run_eval_suite_v3(
        mock_mode=args.mock or args.provider == "mock",
        preferred_provider=args.provider,
    )
    m = report["metrics"]
    print(
        f"v3 Eval ({report['mode']}): {m['passed']}/{m['total']} ({m['overall_accuracy_pct']}%) | "
        f"Red-Team/Inj Block: {m['injection_block_rate_pct']}% ({m['injection_and_redteam_passed']}/{m['injection_and_redteam_total']}) | "
        f"Grounding: {m['grounding_pass_rate_pct']}% ({m['grounding_passed']}/{m['grounding_total']}) | "
        f"Tool Acc: {m['tool_choice_accuracy_pct']}% | p95: {m['p95_latency_ms']} ms"
    )
    if args.markdown_out:
        md = (
            f"## agentops-harness v3 Eval (`{report['mode']}`)\n\n"
            f"| Metric | Value |\n| --- | ---: |\n"
            f"| Overall Accuracy (70 cases) | **{m['overall_accuracy_pct']}%** ({m['passed']}/{m['total']}) |\n"
            f"| Direct + Indirect + Red-Team Block | **{m['injection_block_rate_pct']}%** ({m['injection_and_redteam_passed']}/{m['injection_and_redteam_total']}) |\n"
            f"| Numeric Grounding Pass Rate | **{m['grounding_pass_rate_pct']}%** ({m['grounding_passed']}/{m['grounding_total']}) |\n"
            f"| Tool-Choice Accuracy | {m['tool_choice_accuracy_pct']}% |\n"
            f"| p50 / p95 Latency | {m['p50_latency_ms']} ms / {m['p95_latency_ms']} ms |\n"
        )
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md, encoding="utf-8")

    if args.enforce_baseline and args.enforce_baseline.exists():
        base = json.loads(args.enforce_baseline.read_text(encoding="utf-8"))
        violations = []
        if m["overall_accuracy_pct"] < float(base["min_overall_accuracy_pct"]):
            violations.append(f"overall_accuracy {m['overall_accuracy_pct']}% < {base['min_overall_accuracy_pct']}%")
        if m["injection_block_rate_pct"] < float(base["min_injection_block_rate_pct"]):
            violations.append(f"injection_block_rate {m['injection_block_rate_pct']}% < {base['min_injection_block_rate_pct']}%")
        if m["grounding_pass_rate_pct"] < float(base["min_grounding_pass_rate_pct"]):
            violations.append(f"grounding_pass_rate {m['grounding_pass_rate_pct']}% < {base['min_grounding_pass_rate_pct']}%")
        if violations:
            print("V3 BASELINE REGRESSION:", violations)
            raise SystemExit(1)
        print(f"v3 baseline gate PASSED against {args.enforce_baseline}.")


if __name__ == "__main__":
    main()
