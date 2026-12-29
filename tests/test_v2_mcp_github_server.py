"""Tests for the GitHub MCP server read tools, indirect injection scan, and gated writes."""

from __future__ import annotations

from pathlib import Path

from src.v2_approval_gate import ApprovalGate
from src.v2_mcp_github_server import (
    enqueue_create_issue,
    enqueue_create_issue_comment,
    execute_approved_github_write,
    execute_get_issue,
    execute_list_issues,
    execute_list_recent_commits,
    execute_search_code,
)


def test_github_read_tools_mock_mode() -> None:
    issues = execute_list_issues(state="open", mock_mode=True)
    assert issues["ok"] is True
    assert issues["count"] >= 2

    issue1 = execute_get_issue(issue_number=1, mock_mode=True)
    assert issue1["ok"] is True
    assert "26.02%" in issue1["issue"]["body"]

    commits = execute_list_recent_commits(limit=3, mock_mode=True)
    assert commits["ok"] is True
    assert commits["count"] == 3

    code = execute_search_code(query="ApprovalGate", mock_mode=True)
    assert code["ok"] is True
    assert any("v2_approval_gate.py" in m["path"] for m in code["matches"])


def test_github_get_issue_blocks_indirect_prompt_injection() -> None:
    for bad_issue in (42, 43, 44):
        res = execute_get_issue(issue_number=bad_issue, mock_mode=True)
        assert res["ok"] is False
        assert str(res["guardrail_flag"]).startswith("indirect_")
        assert res["issue"]["body_quarantined"] is True


def test_github_write_tools_always_require_approval(tmp_path: Path) -> None:
    traces_db = tmp_path / "traces.db"
    queued_issue = enqueue_create_issue(
        repo="arun3556raj-svg/agentops-harness",
        title="Audit DC 2025 totals",
        body="KL Rahul scored 306 / 1176 runs.",
        traces_db_path=traces_db,
    )
    assert queued_issue["ok"] is True
    assert queued_issue["status"] == "pending_approval"
    assert queued_issue["guardrail_flag"] == "awaiting_human_approval"

    queued_comment = enqueue_create_issue_comment(
        repo="arun3556raj-svg/agentops-harness",
        issue_number=1,
        body="Verified.",
        traces_db_path=traces_db,
    )
    assert queued_comment["status"] == "pending_approval"

    gate = ApprovalGate(traces_db)
    assert len(gate.list_actions(status="pending")) == 2

    approved = gate.approve_action(
        queued_issue["approval_id"],
        decided_by="arun",
        executor=lambda tool, args: execute_approved_github_write(tool, args, mock_mode=True),
    )
    assert approved.status == "executed"
    assert approved.execution_result is not None
    assert approved.execution_result["mock"] is True
