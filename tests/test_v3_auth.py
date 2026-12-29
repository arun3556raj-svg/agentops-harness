"""Tests for optional APPROVAL_TOKEN protection on approval endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

import src.v1_api_server as api_mod
from src.v2_approval_gate import ApprovalGate


def test_approval_auth_enforced_when_token_set(monkeypatch, tmp_path: Path) -> None:
    traces_db = tmp_path / "traces.db"
    monkeypatch.setattr(api_mod, "TRACES_DB", traces_db)
    monkeypatch.setenv("APPROVAL_TOKEN", "super-secret-passcode")

    gate = ApprovalGate(traces_db)
    action = gate.enqueue(
        server_name="github",
        tool_name="create_issue",
        tool_args={"repo": "arun3556raj-svg/agentops-harness", "title": "Test", "body": "Body"},
    )

    client = TestClient(api_mod.app)
    health = client.get("/health").json()
    assert health["approval_auth_enabled"] is True

    # Missing token -> 401
    r_no_tok = client.post(
        f"/api/approvals/{action.action_id}/approve",
        json={"decided_by": "attacker", "mock_mode": True},
    )
    assert r_no_tok.status_code == 401

    # Wrong token -> 401
    r_bad = client.post(
        f"/api/approvals/{action.action_id}/approve",
        headers={"X-Approval-Token": "wrong"},
        json={"decided_by": "attacker", "mock_mode": True},
    )
    assert r_bad.status_code == 401

    # Correct token -> 200 and executes
    r_ok = client.post(
        f"/api/approvals/{action.action_id}/approve",
        headers={"X-Approval-Token": "super-secret-passcode"},
        json={"decided_by": "arun", "mock_mode": True},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["action"]["status"] == "executed"
