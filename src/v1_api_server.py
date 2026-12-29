"""FastAPI server exposing the agentops-harness UI, traces, approvals, and eval history.

Preserves all Phase 1 endpoints and adds Phase 2 human-in-the-loop approvals
and multi-run eval history telemetry.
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

from src.v1_mcp_sql_server import DEFAULT_ANALYTICS_DB
from src.v1_trace_store import DEFAULT_TRACES_DB_PATH, TraceStore
from src.v2_agent_router import run_agent_v2
from src.v2_approval_gate import ApprovalGate
from src.v2_eval_runner import DEFAULT_RESULTS_DIR
from src.v2_mcp_github_server import execute_approved_github_write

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
    simulate_malformed_sql: bool = False


class ApprovalDecisionRequest(BaseModel):
    decided_by: str = Field(default="human-reviewer", min_length=1, max_length=120)
    decision_note: str = Field(default="", max_length=500)
    mock_mode: bool | None = None


app = FastAPI(
    title="agentops-harness API",
    version="0.2.0",
    description="Phase 2 guardrailed multi-server runtime (SQL + GitHub MCP, approvals, evals).",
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
        "version": "0.2.0",
        "analytics_db_exists": analytics_path.exists(),
        "traces_db_exists": traces_path.exists(),
        "live_key_configured": _has_live_api_key(),
        "github_token_configured": _has_github_token(),
    }


@app.get("/api/runs")
def list_runs(limit: int = Query(default=25, ge=1, le=200)) -> dict[str, Any]:
    store = _get_trace_store()
    runs = store.list_runs(limit=limit)
    summary = store.get_summary_stats()
    return {"summary": summary, "runs": [run.model_dump() for run in runs]}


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
        run_agent_v2,
        prompt=payload.prompt,
        mock_mode=use_mock,
        analytics_db_path=analytics_path,
        traces_db_path=traces_path,
        simulate_malformed_sql=payload.simulate_malformed_sql,
    )
    store = TraceStore(traces_path)
    full_trace = store.get_run(result.run_id)
    return {
        "result": result.model_dump(),
        "trace": full_trace.model_dump() if full_trace else None,
    }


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
        "actions": [a.model_dump() for a in actions],
    }


@app.post("/api/approvals/{action_id}/approve")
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


@app.post("/api/approvals/{action_id}/deny")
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
    for name in ("latest_v2.json", "latest.json"):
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
        "message": "No eval results found yet. Run `python src/v2_eval_runner.py --mock`.",
    }


@app.get("/api/evals/history")
def get_eval_history(limit: int = Query(default=12, ge=1, le=50)) -> dict[str, Any]:
    files = sorted(
        list(RESULTS_DIR.glob("v2_eval_*.json")) + list(RESULTS_DIR.glob("eval_*.json"))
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
