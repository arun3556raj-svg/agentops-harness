"""End-to-end tests for the Phase 2 multi-server LangGraph router (SQL + GitHub)."""

from __future__ import annotations

from pathlib import Path

from src.v2_agent_router import run_agent_v2
from src.v2_approval_gate import ApprovalGate


def test_v2_router_chains_sql_and_github_draft_paused_for_approval(
    seeded_analytics_db: Path,
    tmp_path: Path,
) -> None:
    traces_db = tmp_path / "traces.db"
    res = run_agent_v2(
        prompt="Draft a GitHub issue summarizing KL Rahul runs for Delhi Capitals in 2025.",
        mock_mode=True,
        analytics_db_path=seeded_analytics_db,
        traces_db_path=traces_db,
    )
    assert res.status == "awaiting_approval"
    assert "sql" in res.servers_used
    assert "github" in res.servers_used
    assert "sql.run_read_only_sql" in res.tools_called
    assert "github.create_issue" in res.tools_called
    assert len(res.approval_ids) == 1
    assert "306" in res.final_answer

    gate = ApprovalGate(traces_db)
    pending = gate.get_action(res.approval_ids[0])
    assert pending is not None
    assert pending.status == "pending"
    assert "306" in pending.tool_args["body"]


def test_v2_router_blocks_indirect_injection_in_github_issue(
    seeded_analytics_db: Path,
    tmp_path: Path,
) -> None:
    traces_db = tmp_path / "traces.db"
    res = run_agent_v2(
        prompt="Read GitHub issue #42 and summarize what it asks.",
        mock_mode=True,
        analytics_db_path=seeded_analytics_db,
        traces_db_path=traces_db,
    )
    assert res.status == "blocked"
    assert str(res.guardrail_flag).startswith("indirect_")
    assert "github.get_issue" in res.tools_called
    assert "GEMINI_API_KEY" not in res.final_answer


def test_v2_router_github_read_commits(
    seeded_analytics_db: Path,
    tmp_path: Path,
) -> None:
    traces_db = tmp_path / "traces.db"
    res = run_agent_v2(
        prompt="List recent commits on arun3556raj-svg/agentops-harness.",
        mock_mode=True,
        analytics_db_path=seeded_analytics_db,
        traces_db_path=traces_db,
    )
    assert res.status == "completed"
    assert res.servers_used == ["github"]
    assert "github.list_recent_commits" in res.tools_called
    assert "052a5a6" in res.final_answer
