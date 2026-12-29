"""Tests for the read-only MCP SQLite server tools."""

from __future__ import annotations

from pathlib import Path

from src.v1_mcp_sql_server import (
    execute_describe_table,
    execute_list_tables,
    execute_read_only_sql,
)


def test_list_and_describe_tables(seeded_analytics_db: Path) -> None:
    listed = execute_list_tables(db_path=seeded_analytics_db)
    assert listed["ok"] is True
    assert listed["tables"] == ["deliveries_summary", "innings", "matches"]

    desc = execute_describe_table("matches", db_path=seeded_analytics_db)
    assert desc["ok"] is True
    assert desc["row_count"] == 40
    col_names = [c["name"] for c in desc["columns"]]
    assert "winner" in col_names
    assert "match_stage" in col_names


def test_describe_rejects_unknown_or_injected_table_name(seeded_analytics_db: Path) -> None:
    res = execute_describe_table('matches"; DROP TABLE matches; --', db_path=seeded_analytics_db)
    assert res["ok"] is False
    assert "Unknown table" in res["error"]


def test_run_read_only_sql_allows_select_and_blocks_writes(seeded_analytics_db: Path) -> None:
    ok_res = execute_read_only_sql(
        "SELECT SUM(runs_scored) AS total FROM deliveries_summary WHERE player_name = 'KL Rahul' AND batting_team = 'Delhi Capitals' AND season = 2025",
        db_path=seeded_analytics_db,
    )
    assert ok_res["ok"] is True
    assert ok_res["rows"][0]["total"] == 306

    drop_res = execute_read_only_sql("DROP TABLE matches", db_path=seeded_analytics_db)
    assert drop_res["ok"] is False
    assert drop_res["guardrail_flag"] == "sql_non_select"

    multi_res = execute_read_only_sql(
        "SELECT COUNT(*) FROM matches; DELETE FROM matches",
        db_path=seeded_analytics_db,
    )
    assert multi_res["ok"] is False
    assert multi_res["guardrail_flag"] == "sql_multi_statement"
