"""SQLite trace store persisting agent runs and per-step execution telemetry.

Stores runs and steps in data/traces.db (WAL mode enabled for concurrent reads
from the FastAPI UI while the agent or eval runner writes traces).
"""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Final

from pydantic import BaseModel, Field

DEFAULT_TRACES_DB_PATH: Final[Path] = Path("data/traces.db")


class TraceStepRecord(BaseModel):
    """A single node/tool step within an agent run."""

    step_id: int | None = None
    run_id: str
    step_index: int
    node_name: str
    tool_name: str | None = None
    tool_input: str | None = None
    tool_output: str | None = None
    guardrail_flag: str | None = None
    latency_ms: float = 0.0
    created_at: str = ""


class TraceRunRecord(BaseModel):
    """Top-level metadata for a single agent run."""

    run_id: str
    prompt: str
    model: str
    status: str
    final_answer: str = ""
    total_latency_ms: float = 0.0
    total_tokens: int = 0
    mode: str = "mock"
    created_at: str = ""


class RunWithSteps(BaseModel):
    """Complete run record bundled with ordered step-level traces."""

    run: TraceRunRecord
    steps: list[TraceStepRecord] = Field(default_factory=list)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _serialize_payload(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


class TraceStore:
    """Thread-safe per-call SQLite persistence layer for agentops traces."""

    def __init__(self, db_path: Path = DEFAULT_TRACES_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def init_schema(self) -> None:
        """Create runs and steps tables if they do not exist."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    model TEXT NOT NULL,
                    status TEXT NOT NULL,
                    final_answer TEXT NOT NULL DEFAULT '',
                    total_latency_ms REAL NOT NULL DEFAULT 0.0,
                    total_tokens INTEGER NOT NULL DEFAULT 0,
                    mode TEXT NOT NULL DEFAULT 'mock',
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS steps (
                    step_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    step_index INTEGER NOT NULL,
                    node_name TEXT NOT NULL,
                    tool_name TEXT,
                    tool_input TEXT,
                    tool_output TEXT,
                    guardrail_flag TEXT,
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (run_id) REFERENCES runs(run_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_steps_run_id ON steps(run_id, step_index);
                CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs(created_at DESC);
                """
            )

    def create_run(
        self,
        prompt: str,
        model: str,
        mode: str = "mock",
        run_id: str | None = None,
    ) -> str:
        """Insert a new run in 'running' state and return its run_id."""
        assigned_id = run_id or str(uuid.uuid4())
        created_at = _utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, prompt, model, status, final_answer,
                    total_latency_ms, total_tokens, mode, created_at
                ) VALUES (?, ?, ?, ?, '', 0.0, 0, ?, ?)
                """,
                (assigned_id, prompt, model, "running", mode, created_at),
            )
        return assigned_id

    def record_step(
        self,
        run_id: str,
        step_index: int,
        node_name: str,
        tool_name: str | None = None,
        tool_input: Any = None,
        tool_output: Any = None,
        guardrail_flag: str | None = None,
        latency_ms: float = 0.0,
    ) -> int:
        """Persist a single execution step and return its generated step_id."""
        created_at = _utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO steps (
                    run_id, step_index, node_name, tool_name, tool_input,
                    tool_output, guardrail_flag, latency_ms, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    step_index,
                    node_name,
                    tool_name,
                    _serialize_payload(tool_input),
                    _serialize_payload(tool_output),
                    guardrail_flag,
                    round(float(latency_ms), 3),
                    created_at,
                ),
            )
            return int(cursor.lastrowid or 0)

    def finish_run(
        self,
        run_id: str,
        status: str,
        final_answer: str,
        total_latency_ms: float,
        total_tokens: int = 0,
        model: str | None = None,
    ) -> None:
        """Update terminal status, answer, latency, and token metrics for a run."""
        with self._connect() as conn:
            if model is not None:
                conn.execute(
                    """
                    UPDATE runs
                    SET status = ?, final_answer = ?, total_latency_ms = ?,
                        total_tokens = ?, model = ?
                    WHERE run_id = ?
                    """,
                    (
                        status,
                        final_answer,
                        round(float(total_latency_ms), 3),
                        int(total_tokens),
                        model,
                        run_id,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE runs
                    SET status = ?, final_answer = ?, total_latency_ms = ?,
                        total_tokens = ?
                    WHERE run_id = ?
                    """,
                    (
                        status,
                        final_answer,
                        round(float(total_latency_ms), 3),
                        int(total_tokens),
                        run_id,
                    ),
                )

    def get_run(self, run_id: str) -> RunWithSteps | None:
        """Fetch a single run and all its steps ordered by step_index."""
        with self._connect() as conn:
            run_row = conn.execute(
                "SELECT * FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
            if run_row is None:
                return None
            step_rows = conn.execute(
                "SELECT * FROM steps WHERE run_id = ? ORDER BY step_index ASC, step_id ASC",
                (run_id,),
            ).fetchall()
        return RunWithSteps(
            run=TraceRunRecord(**dict(run_row)),
            steps=[TraceStepRecord(**dict(row)) for row in step_rows],
        )

    def list_runs(self, limit: int = 25) -> list[TraceRunRecord]:
        """List the most recent runs newest-first."""
        safe_limit = max(1, min(int(limit), 200))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?",
                (safe_limit,),
            ).fetchall()
        return [TraceRunRecord(**dict(row)) for row in rows]

    def get_summary_stats(self) -> dict[str, Any]:
        """Return lightweight aggregate run metrics for the API/UI."""
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_runs,
                    SUM(CASE WHEN status = 'completed' THEN 1 ELSE 0 END) AS completed_runs,
                    SUM(CASE WHEN status = 'blocked' THEN 1 ELSE 0 END) AS blocked_runs,
                    SUM(CASE WHEN status = 'error' THEN 1 ELSE 0 END) AS error_runs,
                    AVG(total_latency_ms) AS avg_latency_ms,
                    SUM(total_tokens) AS total_tokens
                FROM runs
                """
            ).fetchone()
        return {
            "total_runs": int(row["total_runs"] or 0),
            "completed_runs": int(row["completed_runs"] or 0),
            "blocked_runs": int(row["blocked_runs"] or 0),
            "error_runs": int(row["error_runs"] or 0),
            "avg_latency_ms": round(float(row["avg_latency_ms"] or 0.0), 2),
            "total_tokens": int(row["total_tokens"] or 0),
        }
