"""FastAPI server exposing trace viewer UI and agentops-harness REST endpoints.

Endpoints:
    GET  /                  -> dark single-page UI (static/index.html)
    GET  /health            -> readiness check (DB existence, mode availability)
    GET  /api/runs          -> recent runs list + aggregate summary stats
    GET  /api/runs/{run_id} -> single run + ordered step-level trace timeline
    POST /api/query         -> execute a guarded agent query and return its trace
    GET  /api/evals/latest  -> latest evaluation JSON summary from evals/results/
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Final

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.v1_agent_router import run_agent
from src.v1_eval_runner import DEFAULT_RESULTS_DIR
from src.v1_mcp_sql_server import DEFAULT_ANALYTICS_DB
from src.v1_trace_store import DEFAULT_TRACES_DB_PATH, TraceStore

load_dotenv()

REPO_ROOT: Final[Path] = Path(__file__).resolve().parent.parent
STATIC_DIR: Final[Path] = REPO_ROOT / "static"
ANALYTICS_DB: Final[Path] = Path(os.getenv("ANALYTICS_DB_PATH", str(DEFAULT_ANALYTICS_DB)))
TRACES_DB: Final[Path] = Path(os.getenv("TRACES_DB_PATH", str(DEFAULT_TRACES_DB_PATH)))
RESULTS_DIR: Final[Path] = REPO_ROOT / DEFAULT_RESULTS_DIR


def _resolve_repo_path(path: Path) -> Path:
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def _has_live_api_key() -> bool:
    gemini = os.getenv("GEMINI_API_KEY", "").strip()
    groq = os.getenv("GROQ_API_KEY", "").strip()
    valid_gemini = bool(gemini) and gemini != "your_gemini_api_key_here"
    valid_groq = bool(groq) and groq != "your_groq_api_key_here"
    return valid_gemini or valid_groq


class QueryRequest(BaseModel):
    """Payload for POST /api/query."""

    prompt: str = Field(..., min_length=1, max_length=2000)
    mock_mode: bool | None = None
    use_mcp_stdio: bool = False
    simulate_malformed_sql: bool = False


app = FastAPI(
    title="agentops-harness API",
    version="0.1.0",
    description="Guardrailed multi-agent runtime with MCP SQL tools and step-level tracing.",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_trace_store() -> TraceStore:
    return TraceStore(_resolve_repo_path(TRACES_DB))


@app.get("/", response_model=None)
def serve_ui() -> Any:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return JSONResponse({"message": "static/index.html not found"}, status_code=404)
    return FileResponse(index_path)


@app.get("/health")
def health_check() -> dict[str, Any]:
    analytics_path = _resolve_repo_path(ANALYTICS_DB)
    traces_path = _resolve_repo_path(TRACES_DB)
    return {
        "status": "ok",
        "service": "agentops-harness",
        "version": "0.1.0",
        "analytics_db_exists": analytics_path.exists(),
        "traces_db_exists": traces_path.exists(),
        "live_key_configured": _has_live_api_key(),
    }


@app.get("/api/runs")
def list_runs(limit: int = Query(default=25, ge=1, le=200)) -> dict[str, Any]:
    store = _get_trace_store()
    runs = store.list_runs(limit=limit)
    summary = store.get_summary_stats()
    return {
        "summary": summary,
        "runs": [run.model_dump() for run in runs],
    }


@app.get("/api/runs/{run_id}")
def get_run_detail(run_id: str) -> dict[str, Any]:
    store = _get_trace_store()
    record = store.get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return record.model_dump()


@app.post("/api/query")
async def execute_query(payload: QueryRequest) -> dict[str, Any]:
    use_mock = (
        payload.mock_mode
        if payload.mock_mode is not None
        else (os.getenv("AGENTOPS_MOCK_MODE", "false").lower() == "true" or not _has_live_api_key())
    )
    analytics_path = _resolve_repo_path(ANALYTICS_DB)
    traces_path = _resolve_repo_path(TRACES_DB)

    result = await asyncio.to_thread(
        run_agent,
        prompt=payload.prompt,
        mock_mode=use_mock,
        analytics_db_path=analytics_path,
        traces_db_path=traces_path,
        use_mcp_stdio=payload.use_mcp_stdio,
        simulate_malformed_sql=payload.simulate_malformed_sql,
    )
    store = TraceStore(traces_path)
    full_trace = store.get_run(result.run_id)
    return {
        "result": result.model_dump(),
        "trace": full_trace.model_dump() if full_trace else None,
    }


@app.get("/api/evals/latest")
def get_latest_eval() -> dict[str, Any]:
    latest_path = RESULTS_DIR / "latest.json"
    if latest_path.exists():
        return json.loads(latest_path.read_text(encoding="utf-8"))

    candidates = sorted(RESULTS_DIR.glob("eval_*.json"), reverse=True)
    if candidates:
        return json.loads(candidates[0].read_text(encoding="utf-8"))

    return {
        "timestamp": None,
        "mode": None,
        "metrics": None,
        "results": [],
        "message": "No eval results found yet. Run `python src/v1_eval_runner.py --mock`.",
    }
