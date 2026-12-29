"""Persistent human-in-the-loop approval gate backed by data/traces.db.

Every write tool (e.g. GitHub create_issue, create_issue_comment) enqueues a
PendingAction instead of executing directly. Only an explicit approve_action()
call triggers the real execution callback, recording who approved and when.
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Final, Literal

from pydantic import BaseModel, Field

DEFAULT_TRACES_DB_PATH: Final[Path] = Path("data/traces.db")

ApprovalStatus = Literal["pending", "approved", "executed", "failed", "denied"]
ActionExecutor = Callable[[str, dict[str, Any]], dict[str, Any]]


class PendingActionRecord(BaseModel):
    """Database representation of a gated write action."""

    action_id: str
    run_id: str | None = None
    server_name: str
    tool_name: str
    tool_args: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    status: str = "pending"
    requested_at: str = ""
    decided_by: str | None = None
    decided_at: str | None = None
    decision_note: str | None = None
    execution_result: dict[str, Any] | None = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class ApprovalGate:
    """SQLite-backed approval queue stored alongside traces in data/traces.db."""

    def __init__(self, db_path: Path = DEFAULT_TRACES_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def init_schema(self) -> None:
        """Create the pending_actions table if it does not already exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS pending_actions (
                    action_id TEXT PRIMARY KEY,
                    run_id TEXT,
                    server_name TEXT NOT NULL,
                    tool_name TEXT NOT NULL,
                    tool_args_json TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending',
                    requested_at TEXT NOT NULL,
                    decided_by TEXT,
                    decided_at TEXT,
                    decision_note TEXT,
                    execution_result_json TEXT
                );

                CREATE INDEX IF NOT EXISTS idx_pending_status
                    ON pending_actions(status, requested_at DESC);
                """
            )

    def _row_to_record(self, row: sqlite3.Row) -> PendingActionRecord:
        raw_args = row["tool_args_json"] or "{}"
        raw_exec = row["execution_result_json"]
        return PendingActionRecord(
            action_id=str(row["action_id"]),
            run_id=row["run_id"],
            server_name=str(row["server_name"]),
            tool_name=str(row["tool_name"]),
            tool_args=json.loads(raw_args),
            summary=str(row["summary"] or ""),
            status=str(row["status"]),
            requested_at=str(row["requested_at"]),
            decided_by=row["decided_by"],
            decided_at=row["decided_at"],
            decision_note=row["decision_note"],
            execution_result=json.loads(raw_exec) if raw_exec else None,
        )

    def enqueue(
        self,
        server_name: str,
        tool_name: str,
        tool_args: dict[str, Any],
        summary: str = "",
        run_id: str | None = None,
        action_id: str | None = None,
    ) -> PendingActionRecord:
        """Create a new pending write action and return the persisted record."""
        assigned_id = action_id or f"apr_{uuid.uuid4().hex[:12]}"
        requested_at = _utc_now_iso()
        serialized_args = json.dumps(tool_args, ensure_ascii=False, default=str)
        final_summary = summary.strip() or f"{server_name}.{tool_name}"
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO pending_actions (
                    action_id, run_id, server_name, tool_name, tool_args_json,
                    summary, status, requested_at
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
                """,
                (
                    assigned_id,
                    run_id,
                    server_name,
                    tool_name,
                    serialized_args,
                    final_summary,
                    requested_at,
                ),
            )
        return PendingActionRecord(
            action_id=assigned_id,
            run_id=run_id,
            server_name=server_name,
            tool_name=tool_name,
            tool_args=dict(tool_args),
            summary=final_summary,
            status="pending",
            requested_at=requested_at,
        )

    def get_action(self, action_id: str) -> PendingActionRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM pending_actions WHERE action_id = ?",
                (action_id,),
            ).fetchone()
        return self._row_to_record(row) if row else None

    def list_actions(
        self,
        status: str | None = None,
        limit: int = 50,
    ) -> list[PendingActionRecord]:
        safe_limit = max(1, min(int(limit), 200))
        with self._connect() as conn:
            if status:
                rows = conn.execute(
                    """
                    SELECT * FROM pending_actions
                    WHERE status = ?
                    ORDER BY requested_at DESC
                    LIMIT ?
                    """,
                    (status, safe_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM pending_actions
                    ORDER BY requested_at DESC
                    LIMIT ?
                    """,
                    (safe_limit,),
                ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def approve_action(
        self,
        action_id: str,
        decided_by: str,
        executor: ActionExecutor | None = None,
        decision_note: str = "",
    ) -> PendingActionRecord:
        """Approve a pending action, execute it once if executor supplied, and audit it."""
        approver = decided_by.strip()
        if not approver:
            raise ValueError("decided_by must be a non-empty reviewer identifier.")

        existing = self.get_action(action_id)
        if existing is None:
            raise LookupError(f"Approval action '{action_id}' not found.")
        if existing.status != "pending":
            raise RuntimeError(
                f"Action '{action_id}' is already '{existing.status}' and cannot be approved again."
            )

        decided_at = _utc_now_iso()
        new_status = "approved"
        exec_result: dict[str, Any] | None = None

        if executor is not None:
            try:
                exec_result = executor(existing.tool_name, existing.tool_args)
                new_status = "executed" if exec_result.get("ok", False) else "failed"
            except Exception as exc:
                exec_result = {"ok": False, "error": str(exc)}
                new_status = "failed"

        with self._connect() as conn:
            conn.execute(
                """
                UPDATE pending_actions
                SET status = ?, decided_by = ?, decided_at = ?,
                    decision_note = ?, execution_result_json = ?
                WHERE action_id = ? AND status = 'pending'
                """,
                (
                    new_status,
                    approver,
                    decided_at,
                    decision_note.strip() or None,
                    json.dumps(exec_result, ensure_ascii=False, default=str)
                    if exec_result is not None
                    else None,
                    action_id,
                ),
            )
        updated = self.get_action(action_id)
        assert updated is not None
        return updated

    def deny_action(
        self,
        action_id: str,
        decided_by: str,
        decision_note: str = "",
    ) -> PendingActionRecord:
        """Deny a pending action without executing it, recording who denied and when."""
        reviewer = decided_by.strip()
        if not reviewer:
            raise ValueError("decided_by must be a non-empty reviewer identifier.")

        existing = self.get_action(action_id)
        if existing is None:
            raise LookupError(f"Approval action '{action_id}' not found.")
        if existing.status != "pending":
            raise RuntimeError(
                f"Action '{action_id}' is already '{existing.status}' and cannot be denied."
            )

        decided_at = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE pending_actions
                SET status = 'denied', decided_by = ?, decided_at = ?,
                    decision_note = ?, execution_result_json = ?
                WHERE action_id = ? AND status = 'pending'
                """,
                (
                    reviewer,
                    decided_at,
                    decision_note.strip() or "Denied by human reviewer.",
                    json.dumps({"ok": False, "denied": True}),
                    action_id,
                ),
            )
        updated = self.get_action(action_id)
        assert updated is not None
        return updated
