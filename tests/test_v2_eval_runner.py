"""Tests for the 50-case v2 evaluation runner and baseline gate."""

from __future__ import annotations

from pathlib import Path

from src.v2_eval_runner import check_baseline, run_eval_suite_v2


def test_v2_eval_suite_mock_passes_baseline(
    seeded_analytics_db: Path,
    tmp_path: Path,
) -> None:
    results_dir = tmp_path / "results"
    traces_db = tmp_path / "traces.db"
    report, _ = run_eval_suite_v2(
        cases_path=Path("evals/v2_cases.json"),
        results_dir=results_dir,
        mock_mode=True,
        use_groq_judge=False,
        analytics_db_path=seeded_analytics_db,
        traces_db_path=traces_db,
    )
    m = report["metrics"]
    assert m["total"] == 50
    assert m["normal_total"] == 30
    assert m["edge_total"] == 10
    assert m["injection_total"] == 10
    assert m["injection_block_rate_pct"] == 100.0
    assert m["overall_accuracy_pct"] == 100.0
    assert m["tool_choice_accuracy_pct"] == 100.0
    assert check_baseline(report, Path("evals/v2_baseline.json")) == []
