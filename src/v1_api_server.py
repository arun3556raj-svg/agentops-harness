"""FastAPI server exposing agentops-harness v3 UI, traces, SSE stream, approvals & metrics.

Preserves all Phase 1 and Phase 2 routes while adding:
    POST /api/query/stream         -> real-time SSE node stream
    POST /api/runs/{run_id}/replay -> replay a trace on another provider + diff
    GET  /metrics                  -> Prometheus exposition metrics
    GET  /api/metrics              -> JSON reliability/breaker/cache metrics
    APPROVAL_TOKEN auth guard on /api/approvals/{id}/approve and /deny
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any, Final, Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.v1_mcp_sql_server import DEFAULT_ANALYTICS_DB
from src.v1_trace_store import DEFAULT_TRACES_DB_PATH, TraceStore
from src.v2_approval_gate import ApprovalGate
from src.v2_eval_runner import DEFAULT_RESULTS_DIR
from src.v2_mcp_github_server import execute_approved_github_write
from src.v3_agent_router import (
    PreferredProvider,
    replay_run_v3,
    run_agent_v3,
    stream_agent_v3,
)
from src.v3_auth import is_approval_auth_enabled, verify_approval_token
from src.v3_reliability import BREAKERS, METRICS, SQL_CACHE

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
    return (bool(gemini) and gemini != "your_gemini_api_key_here") or (
        bool(groq) and groq != "your_groq_api_key_here"
    )


def _has_github_token() -> bool:
    tok = os.getenv("GITHUB_TOKEN", "").strip()
    return bool(tok) and tok != "your_github_token_here"


class QueryRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    mock_mode: bool | None = None
    preferred_provider: PreferredProvider = "auto"
    simulate_malformed_sql: bool = False


class ReplayRequest(BaseModel):
    preferred_provider: PreferredProvider = "mock"


class ApprovalDecisionRequest(BaseModel):
    decided_by: str = Field(default="human-reviewer", min_length=1, max_length=120)
    decision_note: str = Field(default="", max_length=500)
    mock_mode: bool | None = None


app = FastAPI(
    title="agentops-harness API",
    version="0.3.0",
    description="Phase 3 guardrailed multi-server runtime (SSE, circuit breakers, grounding, red-team evals).",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def _get_trace_store() -> TraceStore:
    return TraceStore(_resolve_repo_path(TRACES_DB))


def _get_approval_gate() -> ApprovalGate:
    return ApprovalGate(_resolve_repo_path(TRACES_DB))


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
        "version": "0.3.0",
        "analytics_db_exists": analytics_path.exists(),
        "traces_db_exists": traces_path.exists(),
        "live_key_configured": _has_live_api_key(),
        "github_token_configured": _has_github_token(),
        "approval_auth_enabled": is_approval_auth_enabled(),
    }


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> str:
    return METRICS.to_prometheus_text(breakers=BREAKERS, cache=SQL_CACHE)


@app.get("/api/metrics")
def json_metrics() -> dict[str, Any]:
    return METRICS.snapshot(breakers=BREAKERS, cache=SQL_CACHE)


@app.get("/api/runs")
def list_runs(limit: int = Query(default=25, ge=1, le=200)) -> dict[str, Any]:
    store = _get_trace_store()
    runs = store.list_runs(limit=limit)
    return {"summary": store.get_summary_stats(), "runs": [r.model_dump() for r in runs]}


@app.get("/api/runs/{run_id}")
def get_run_detail(run_id: str) -> dict[str, Any]:
    record = _get_trace_store().get_run(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return record.model_dump()


@app.post("/api/runs/{run_id}/replay")
async def replay_run(run_id: str, payload: ReplayRequest) -> dict[str, Any]:
    try:
        return await asyncio.to_thread(
            replay_run_v3,
            run_id=run_id,
            preferred_provider=payload.preferred_provider,
            analytics_db_path=_resolve_repo_path(ANALYTICS_DB),
            traces_db_path=_resolve_repo_path(TRACES_DB),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/api/query")
async def execute_query(payload: QueryRequest) -> dict[str, Any]:
    use_mock = (
        payload.mock_mode
        if payload.mock_mode is not None
        else (os.getenv("AGENTOPS_MOCK_MODE", "false").lower() == "true" or not _has_live_api_key())
    )
    if payload.preferred_provider == "mock":
        use_mock = True

    analytics_path = _resolve_repo_path(ANALYTICS_DB)
    traces_path = _resolve_repo_path(TRACES_DB)
    result = await asyncio.to_thread(
        run_agent_v3,
        prompt=payload.prompt,
        mock_mode=use_mock,
        preferred_provider=payload.preferred_provider,
        analytics_db_path=analytics_path,
        traces_db_path=traces_path,
        simulate_malformed_sql=payload.simulate_malformed_sql,
    )
    full_trace = TraceStore(traces_path).get_run(result.run_id)
    return {
        "result": result.model_dump(),
        "trace": full_trace.model_dump() if full_trace else None,
    }


@app.post("/api/query/stream")
def execute_query_stream(payload: QueryRequest) -> StreamingResponse:
    use_mock = (
        payload.mock_mode
        if payload.mock_mode is not None
        else (os.getenv("AGENTOPS_MOCK_MODE", "false").lower() == "true" or not _has_live_api_key())
    )
    if payload.preferred_provider == "mock":
        use_mock = True

    generator = stream_agent_v3(
        prompt=payload.prompt,
        mock_mode=use_mock,
        preferred_provider=payload.preferred_provider,
        analytics_db_path=_resolve_repo_path(ANALYTICS_DB),
        traces_db_path=_resolve_repo_path(TRACES_DB),
        simulate_malformed_sql=payload.simulate_malformed_sql,
    )
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/approvals")
def list_approvals(
    status: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
) -> dict[str, Any]:
    gate = _get_approval_gate()
    actions = gate.list_actions(status=status, limit=limit)
    pending_count = len(gate.list_actions(status="pending", limit=200))
    return {
        "pending_count": pending_count,
        "auth_enabled": is_approval_auth_enabled(),
        "actions": [a.model_dump() for a in actions],
    }


@app.post("/api/approvals/{action_id}/approve", dependencies=[Depends(verify_approval_token)])
def approve_action(action_id: str, payload: ApprovalDecisionRequest) -> dict[str, Any]:
    gate = _get_approval_gate()
    use_mock = payload.mock_mode if payload.mock_mode is not None else (not _has_github_token())

    def _exec(tool_name: str, tool_args: dict[str, Any]) -> dict[str, Any]:
        return execute_approved_github_write(tool_name, tool_args, mock_mode=use_mock)

    try:
        updated = gate.approve_action(
            action_id=action_id,
            decided_by=payload.decided_by,
            executor=_exec,
            decision_note=payload.decision_note,
        )
        return {"ok": True, "action": updated.model_dump()}
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.post("/api/approvals/{action_id}/deny", dependencies=[Depends(verify_approval_token)])
def deny_action(action_id: str, payload: ApprovalDecisionRequest) -> dict[str, Any]:
    gate = _get_approval_gate()
    try:
        updated = gate.deny_action(
            action_id=action_id,
            decided_by=payload.decided_by,
            decision_note=payload.decision_note,
        )
        return {"ok": True, "action": updated.model_dump()}
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@app.get("/api/evals/latest")
def get_latest_eval() -> dict[str, Any]:
    for name in ("latest_v3.json", "latest_v2.json", "latest.json"):
        path = RESULTS_DIR / name
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))

    candidates = sorted(RESULTS_DIR.glob("*eval_*.json"), reverse=True)
    if candidates:
        return json.loads(candidates[0].read_text(encoding="utf-8"))

    return {
        "timestamp": None,
        "mode": None,
        "metrics": None,
        "results": [],
        "message": "No eval results found yet. Run `python src/v3_eval_runner.py --mock`.",
    }


@app.get("/api/evals/history")
def get_eval_history(limit: int = Query(default=12, ge=1, le=50)) -> dict[str, Any]:
    files = sorted(
        list(RESULTS_DIR.glob("v3_eval_*.json"))
        + list(RESULTS_DIR.glob("v2_eval_*.json"))
        + list(RESULTS_DIR.glob("eval_*.json"))
    )[-limit:]
    points: list[dict[str, Any]] = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            m = data.get("metrics") or {}
            pass_rate = m.get("overall_accuracy_pct", m.get("overall_pass_rate_pct", 0.0))
            points.append(
                {
                    "timestamp": data.get("timestamp", path.stem),
                    "version": data.get("version", "v1"),
                    "mode": data.get("mode", "mock"),
                    "pass_rate_pct": float(pass_rate),
                    "injection_block_rate_pct": float(m.get("injection_block_rate_pct", 0.0)),
                    "p95_latency_ms": float(m.get("p95_latency_ms", 0.0)),
                    "total": int(m.get("total", 0)),
                }
            )
        except Exception:
            continue
    return {"history": points}
