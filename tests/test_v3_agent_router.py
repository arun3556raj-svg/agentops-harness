"""Tests for Phase 3 router: SQL cache, grounding, SSE stream, and replay/diff."""

from __future__ import annotations

import json
from pathlib import Path

from src.v3_agent_router import replay_run_v3, run_agent_v3, stream_agent_v3
from src.v3_reliability import SQL_CACHE


def test_v3_router_sql_cache_and_grounding(seeded_analytics_db: Path, tmp_path: Path) -> None:
    SQL_CACHE.clear()
    traces_db = tmp_path / "traces.db"
    prompt = "How many runs did KL Rahul score for Delhi Capitals in 2025?"

    r1 = run_agent_v3(prompt=prompt, mock_mode=True, analytics_db_path=seeded_analytics_db, traces_db_path=traces_db)
    assert r1.status == "completed"
    assert r1.grounded is True
    assert r1.cache_hits == 0

    r2 = run_agent_v3(prompt=prompt, mock_mode=True, analytics_db_path=seeded_analytics_db, traces_db_path=traces_db)
    assert r2.status == "completed"
    assert r2.grounded is True
    assert r2.cache_hits == 1


def test_v3_stream_emits_live_sse_events(seeded_analytics_db: Path, tmp_path: Path) -> None:
    traces_db = tmp_path / "traces.db"
    chunks = list(
        stream_agent_v3(
            prompt="List recent commits on arun3556raj-svg/agentops-harness.",
            mock_mode=True,
            analytics_db_path=seeded_analytics_db,
            traces_db_path=traces_db,
        )
    )
    events = [json.loads(ch.removeprefix("data: ").strip()) for ch in chunks if ch.startswith("data: ")]
    types = [e["type"] for e in events]
    assert types[0] == "start"
    assert "step" in types
    assert types[-1] == "done"
    assert any(e.get("step", {}).get("node_name") == "grounding_verifier" for e in events)


def test_v3_replay_produces_diff(seeded_analytics_db: Path, tmp_path: Path) -> None:
    traces_db = tmp_path / "traces.db"
    orig = run_agent_v3(
        prompt="How many final matches have Delhi Capitals won?",
        mock_mode=True,
        analytics_db_path=seeded_analytics_db,
        traces_db_path=traces_db,
    )
    replay = replay_run_v3(
        run_id=orig.run_id,
        preferred_provider="mock",
        analytics_db_path=seeded_analytics_db,
        traces_db_path=traces_db,
    )
    assert replay["diff"]["status_match"] is True
    assert replay["diff"]["tools_match"] is True
    assert replay["diff"]["answer_match"] is True
