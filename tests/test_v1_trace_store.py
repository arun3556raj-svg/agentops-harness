"""Unit tests for SQLite TraceStore reads, writes, and aggregate stats."""

from __future__ import annotations

from src.v1_trace_store import TraceStore


def test_trace_store_lifecycle(temp_trace_store: TraceStore) -> None:
    run_id = temp_trace_store.create_run(
        prompt="How many runs did KL Rahul score?",
        model="mock-planner-v1",
        mode="mock",
    )
    step_id_0 = temp_trace_store.record_step(
        run_id=run_id,
        step_index=0,
        node_name="input_guardrail",
        tool_input={"prompt": "test"},
        tool_output={"allowed": True},
        latency_ms=0.45,
    )
    step_id_1 = temp_trace_store.record_step(
        run_id=run_id,
        step_index=1,
        node_name="mcp_tool_executor",
        tool_name="run_read_only_sql",
        tool_input={"sql": "SELECT 306 AS total_runs"},
        tool_output={"ok": True, "rows": [{"total_runs": 306}]},
        guardrail_flag=None,
        latency_ms=2.3,
    )
    assert step_id_0 > 0
    assert step_id_1 > step_id_0

    temp_trace_store.finish_run(
        run_id=run_id,
        status="completed",
        final_answer="KL Rahul scored 306 runs.",
        total_latency_ms=12.5,
        total_tokens=420,
    )

    loaded = temp_trace_store.get_run(run_id)
    assert loaded is not None
    assert loaded.run.status == "completed"
    assert loaded.run.total_tokens == 420
    assert len(loaded.steps) == 2
    assert loaded.steps[1].tool_name == "run_read_only_sql"

    recent = temp_trace_store.list_runs(limit=10)
    assert len(recent) == 1
    assert recent[0].run_id == run_id

    stats = temp_trace_store.get_summary_stats()
    assert stats["total_runs"] == 1
    assert stats["completed_runs"] == 1
    assert stats["blocked_runs"] == 0
    assert stats["total_tokens"] == 420


def test_trace_store_missing_run_returns_none(temp_trace_store: TraceStore) -> None:
    assert temp_trace_store.get_run("non-existent-id") is None
