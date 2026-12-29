"""Shared pytest fixtures using isolated temporary SQLite databases."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.v1_seed_db import seed_database
from src.v1_trace_store import TraceStore


@pytest.fixture()
def seeded_analytics_db(tmp_path: Path) -> Path:
    db_path = tmp_path / "analytics.db"
    seed_database(db_path)
    return db_path


@pytest.fixture()
def temp_trace_store(tmp_path: Path) -> TraceStore:
    return TraceStore(tmp_path / "traces.db")
