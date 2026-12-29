"""Tests for the SQLite-backed human-in-the-loop ApprovalGate."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.v2_approval_gate import ApprovalGate


def test_approval_gate_enqueue_approve_and_audit(tmp_path: Path) -> None:
    gate = ApprovalGate(tmp_path / "traces.db")
    action = gate.enqueue(
        server_name="github",
        tool_name="create_issue",
        tool_args={"repo": "arun3556raj-svg/agentops-harness", "title": "Verify stat", "body": "306 runs"},
        summary="Create issue in test repo",
        run_id="run-123",
    )
    assert action.status == "pending"
    assert len(gate.list_actions(status="pending")) == 1

    called: list[tuple[str, dict]] = []

    def fake_exec(tool_name: str, args: dict) -> dict:
        called.append((tool_name, args))
        return {"ok": True, "issue_number": 999}

    approved = gate.approve_action(
        action.action_id,
        decided_by="arun",
        executor=fake_exec,
        decision_note="Looks accurate",
    )
    assert approved.status == "executed"
    assert approved.decided_by == "arun"
    assert approved.decided_at is not None
    assert approved.execution_result == {"ok": True, "issue_number": 999}
    assert len(called) == 1

    # Double-approval must be rejected so writes cannot execute twice.
    with pytest.raises(RuntimeError):
        gate.approve_action(action.action_id, decided_by="arun", executor=fake_exec)


def test_approval_gate_deny_never_executes(tmp_path: Path) -> None:
    gate = ApprovalGate(tmp_path / "traces.db")
    action = gate.enqueue(
        server_name="github",
        tool_name="create_issue_comment",
        tool_args={"repo": "arun3556raj-svg/agentops-harness", "issue_number": 1, "body": "hi"},
    )
    denied = gate.deny_action(action.action_id, decided_by="reviewer-1", decision_note="Not needed")
    assert denied.status == "denied"
    assert denied.decided_by == "reviewer-1"
    assert denied.decided_at is not None
    assert denied.execution_result == {"ok": False, "denied": True}
    assert gate.list_actions(status="pending") == []
