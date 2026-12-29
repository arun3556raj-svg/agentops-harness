"""Official Python MCP SDK stdio server for strictly read-only SQLite analytics.

Exposes three MCP tools:
    - list_tables: list user tables in analytics.db
    - describe_table: return column metadata and row count for a validated table
    - run_read_only_sql: validate and execute a single read-only SELECT query

Every query is validated by v1_guardrails.validate_read_only_sql AND executed
against a SQLite connection opened in read-only URI mode (?mode=ro) with
PRAGMA query_only = ON as defense-in-depth.
"""

from __future__ import annotations

import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Final

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from mcp.server.mcpserver import MCPServer  # mcp >= 2.0
except ImportError:  # pragma: no cover - mcp 1.x fallback
    from mcp.server.fastmcp import FastMCP as MCPServer  # type: ignore[no-redef]

from src.v1_guardrails import DEFAULT_SQL_ROW_LIMIT, validate_read_only_sql

DEFAULT_ANALYTICS_DB: Final[Path] = Path(
    os.getenv("ANALYTICS_DB_PATH", "data/analytics.db")
)

mcp = MCPServer("agentops-sql-server")


def _resolve_db_path(db_path: Path | str | None = None) -> Path:
    target = Path(db_path) if db_path is not None else Path(
        os.getenv("ANALYTICS_DB_PATH", str(DEFAULT_ANALYTICS_DB))
    )
    if not target.is_absolute():
        # Resolve relative to repo root (parent of src/) when invoked via stdio.
        repo_root = Path(__file__).resolve().parent.parent
        candidate = (repo_root / target).resolve()
        if candidate.exists():
            return candidate
    return target.resolve()


def _open_read_only_connection(db_path: Path) -> sqlite3.Connection:
    if not db_path.exists():
        raise FileNotFoundError(
            f"Analytics database not found at '{db_path}'. Run `python src/v1_seed_db.py` first."
        )
    uri = f"{db_path.as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


def execute_list_tables(db_path: Path | str | None = None) -> dict[str, Any]:
    """Return user-defined tables from the SQLite analytics database."""
    resolved = _resolve_db_path(db_path)
    try:
        conn = _open_read_only_connection(resolved)
        try:
            rows = conn.execute(
                """
                SELECT name
                FROM sqlite_master
                WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
                ORDER BY name ASC
                """
            ).fetchall()
            tables = [str(row["name"]) for row in rows]
            return {"ok": True, "tables": tables, "error": None}
        finally:
            conn.close()
    except Exception as exc:
        return {"ok": False, "tables": [], "error": str(exc)}


def execute_describe_table(
    table_name: str,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Describe columns and row count for a validated user table."""
    cleaned_name = table_name.strip()
    if not cleaned_name:
        return {"ok": False, "table": cleaned_name, "columns": [], "row_count": 0, "error": "Table name is empty."}

    listed = execute_list_tables(db_path)
    if not listed["ok"]:
        return {"ok": False, "table": cleaned_name, "columns": [], "row_count": 0, "error": listed["error"]}

    if cleaned_name not in listed["tables"]:
        return {
            "ok": False,
            "table": cleaned_name,
            "columns": [],
            "row_count": 0,
            "error": f"Unknown table '{cleaned_name}'. Available tables: {', '.join(listed['tables'])}.",
        }

    resolved = _resolve_db_path(db_path)
    try:
        conn = _open_read_only_connection(resolved)
        try:
            # Safe because cleaned_name was matched exactly against sqlite_master.
            pragma_rows = conn.execute(f'PRAGMA table_info("{cleaned_name}")').fetchall()
            row_count = int(conn.execute(f'SELECT COUNT(*) FROM "{cleaned_name}"').fetchone()[0])
            columns = [
                {
                    "name": str(col["name"]),
                    "type": str(col["type"]),
                    "notnull": bool(col["notnull"]),
                    "primary_key": bool(col["pk"]),
                }
                for col in pragma_rows
            ]
            return {
                "ok": True,
                "table": cleaned_name,
                "columns": columns,
                "row_count": row_count,
                "error": None,
            }
        finally:
            conn.close()
    except Exception as exc:
        return {"ok": False, "table": cleaned_name, "columns": [], "row_count": 0, "error": str(exc)}


def execute_read_only_sql(
    sql: str,
    max_rows: int = DEFAULT_SQL_ROW_LIMIT,
    db_path: Path | str | None = None,
) -> dict[str, Any]:
    """Validate and execute a single read-only SELECT SQL query."""
    validation = validate_read_only_sql(sql, max_rows=max_rows)
    if not validation.safe:
        return {
            "ok": False,
            "sql": sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "guardrail_flag": validation.flag,
            "error": validation.reason,
        }

    resolved = _resolve_db_path(db_path)
    try:
        conn = _open_read_only_connection(resolved)
        try:
            cursor = conn.execute(validation.sanitized_sql)
            columns = [str(desc[0]) for desc in (cursor.description or [])]
            fetched = cursor.fetchall()
            rows = [dict(zip(columns, row)) for row in fetched]
            return {
                "ok": True,
                "sql": validation.sanitized_sql,
                "columns": columns,
                "rows": rows,
                "row_count": len(rows),
                "guardrail_flag": None,
                "error": None,
            }
        finally:
            conn.close()
    except sqlite3.Error as exc:
        return {
            "ok": False,
            "sql": validation.sanitized_sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "guardrail_flag": "sql_execution_error",
            "error": f"SQLite error: {exc}",
        }
    except Exception as exc:
        return {
            "ok": False,
            "sql": validation.sanitized_sql,
            "columns": [],
            "rows": [],
            "row_count": 0,
            "guardrail_flag": "mcp_runtime_error",
            "error": str(exc),
        }


@mcp.tool()
def list_tables() -> dict[str, Any]:
    """List all user-accessible tables in the IPL analytics SQLite database."""
    return execute_list_tables()


@mcp.tool()
def describe_table(table_name: str) -> dict[str, Any]:
    """Inspect schema columns, types, and row count for a given table."""
    return execute_describe_table(table_name)


@mcp.tool()
def run_read_only_sql(sql: str, max_rows: int = DEFAULT_SQL_ROW_LIMIT) -> dict[str, Any]:
    """Execute a single read-only SELECT query with enforced row limits."""
    return execute_read_only_sql(sql, max_rows=max_rows)


if __name__ == "__main__":
    mcp.run(transport="stdio")
