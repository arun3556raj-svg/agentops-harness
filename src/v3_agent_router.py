"""Phase 3 multi-server agent router with reliability, grounding, SSE streaming & replay.

Builds directly on v2_agent_router and v2_mcp_github_server while adding:
    - Obfuscated prompt-injection defense (base64, zero-width, URL, HTML comment, leetspeak)
    - Provider circuit breakers + TTL cache for read-only SQL queries
    - Deterministic numeric-grounding verifier node (`grounding_verifier`)
    - Live Server-Sent Events generator (`stream_agent_v3`) emitting each node immediately
    - Provider override (`preferred_provider`: auto | gemini | groq | mock) for trace replay/diff
    - Prometheus/JSON telemetry updates in `v3_reliability.METRICS`
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Final, Generator, Literal

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from dotenv import load_dotenv
from pydantic import BaseModel, Field, ValidationError

from src.v1_guardrails import redact_sensitive_output
from src.v1_mcp_sql_server import DEFAULT_ANALYTICS_DB
from src.v1_trace_store import DEFAULT_TRACES_DB_PATH, TraceStore
from src.v2_agent_router import (
    DEFAULT_GEMINI_MODELS,
    DEFAULT_GROQ_MODELS,
    DEFAULT_MAX_STEPS,
    SYSTEM_PROMPT_V2,
    PlannerActionV2,
    _dedupe_models,
    _extract_json_object,
    _format_sql_answer,
    _make_inprocess_multi_caller,
    _mock_plan_next_action_v2,
)
from src.v2_mcp_github_server import DEFAULT_GITHUB_REPO
from src.v3_grounding import check_obfuscated_injection, verify_numeric_grounding
from src.v3_reliability import (
    BREAKERS,
    METRICS,
    SQL_CACHE,
    is_transient_provider_error,
)

load_dotenv()

PreferredProvider = Literal["auto", "gemini", "groq", "mock"]
EventCallback = Callable[[dict[str, Any]], None]


class AgentRunResultV3(BaseModel):
    """Structured result returned by v3_agent_router.run_agent_v3()."""

    run_id: str
    prompt: str
    status: str
    final_answer: str
    model: str
    mode: str
    total_latency_ms: float
    total_tokens: int
    step_count: int
    guardrail_flag: str | None = None
    sql_retries: int = 0
    cache_hits: int = 0
    fallbacks_used: int = 0
    grounded: bool = True
    ungrounded_numbers: list[str] = Field(default_factory=list)
    tools_called: list[str] = Field(default_factory=list)
    servers_used: list[str] = Field(default_factory=list)
    approval_ids: list[str] = Field(default_factory=list)
    rows_preview: list[dict[str, Any]] = Field(default_factory=list)


def _call_single_gemini(model_name: str, user_message: str) -> tuple[str, int]:
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_gemini_api_key_here":
        raise RuntimeError("GEMINI_API_KEY not configured.")
    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model_name,
        contents=user_message,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT_V2,
            response_mime_type="application/json",
            temperature=0.0,
        ),
    )
    usage = getattr(resp, "usage_metadata", None)
    tokens = int(getattr(usage, "total_token_count", 0) or 0) if usage else 0
    return resp.text or "", tokens


def _call_single_groq(model_name: str, user_message: str) -> tuple[str, int]:
    from groq import Groq

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise RuntimeError("GROQ_API_KEY not configured.")
    client = Groq(api_key=api_key)
    resp = client.chat.completions.create(
        model=model_name,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT_V2},
            {"role": "user", "content": user_message},
        ],
    )
    usage = getattr(resp, "usage", None)
    tokens = int(getattr(usage, "total_tokens", 0) or 0) if usage else 0
    return resp.choices[0].message.content or "", tokens


def _build_candidate_chain(preferred: PreferredProvider) -> list[tuple[str, str]]:
    gemini_list = _dedupe_models(os.getenv("GEMINI_MODEL"), DEFAULT_GEMINI_MODELS)
    groq_list = _dedupe_models(os.getenv("GROQ_MODEL"), DEFAULT_GROQ_MODELS)
    if preferred == "gemini":
        return [("gemini", m) for m in gemini_list] + [("groq", m) for m in groq_list]
    if preferred == "groq":
        return [("groq", m) for m in groq_list] + [("gemini", m) for m in gemini_list]
    return [("gemini", m) for m in gemini_list] + [("groq", m) for m in groq_list]


def _live_plan_with_breaker(
    state: dict[str, Any],
    preferred_provider: PreferredProvider,
) -> tuple[PlannerActionV2, int, str, int]:
    """Call LLM chain respecting circuit breakers; returns (action, tokens, model, fallbacks)."""
    history_payload = [
        {"server": h["server_name"], "tool": h["tool_name"], "args": h["tool_args"], "output": h["output"]}
        for h in state.get("tool_history", [])
    ]
    user_message = (
        f"Default GitHub repo: {state.get('default_repo', DEFAULT_GITHUB_REPO)}\n"
        f"User question: {state['prompt']}\n"
        f"Steps taken: {state.get('step_count', 0)} / {state.get('max_steps', DEFAULT_MAX_STEPS)}\n"
        f"Tool history:\n{json.dumps(history_payload, ensure_ascii=False, default=str)}\n"
        + (f"Previous SQL error: {state['last_sql_error']}\n" if state.get("last_sql_error") else "")
        + "Return ONLY valid JSON matching PlannerActionV2."
    )

    candidates = _build_candidate_chain(preferred_provider)
    errors: list[str] = []
    attempts = 0
    skipped_open = 0

    for provider, model_name in candidates:
        breaker_key = f"{provider}:{model_name}"
        if BREAKERS.is_open(breaker_key):
            skipped_open += 1
            errors.append(f"{breaker_key} skipped (circuit open)")
            continue
        is_fallback = attempts > 0 or skipped_open > 0
        attempts += 1
        try:
            if provider == "gemini":
                raw, tokens = _call_single_gemini(model_name, user_message)
            else:
                raw, tokens = _call_single_groq(model_name, user_message)
            action = PlannerActionV2.model_validate(json.loads(_extract_json_object(raw)))
            action.validate_semantics()
            BREAKERS.record_success(breaker_key)
            METRICS.record_provider_call(provider, is_fallback=is_fallback)
            return action, tokens, model_name, int(skipped_open + (attempts - 1))
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            BREAKERS.record_failure(breaker_key, str(exc), transient=False)
            errors.append(f"{breaker_key} JSON error: {exc}")
        except Exception as exc:
            err_text = str(exc)
            BREAKERS.record_failure(
                breaker_key, err_text, transient=is_transient_provider_error(err_text)
            )
            errors.append(f"{breaker_key} error: {err_text}")

    raise RuntimeError("All live providers failed or circuits open: " + "; ".join(errors))


def _record_and_emit(
    trace_store: TraceStore,
    state: dict[str, Any],
    node_name: str,
    elapsed_ms: float,
    emit: EventCallback | None,
    tool_name: str | None = None,
    tool_input: Any = None,
    tool_output: Any = None,
    guardrail_flag: str | None = None,
) -> dict[str, Any]:
    step_index = int(state.get("trace_index", 0))
    trace_store.record_step(
        run_id=state["run_id"],
        step_index=step_index,
        node_name=node_name,
        tool_name=tool_name,
        tool_input=tool_input,
        tool_output=tool_output,
        guardrail_flag=guardrail_flag,
        latency_ms=elapsed_ms,
    )
    METRICS.record_node_latency(node_name, elapsed_ms)
    state["trace_index"] = step_index + 1
    step_event = {
        "type": "step",
        "step": {
            "step_index": step_index,
            "node_name": node_name,
            "tool_name": tool_name,
            "tool_input": json.dumps(tool_input, ensure_ascii=False, default=str) if tool_input is not None else None,
            "tool_output": json.dumps(tool_output, ensure_ascii=False, default=str) if tool_output is not None else None,
            "guardrail_flag": guardrail_flag,
            "latency_ms": round(elapsed_ms, 3),
        },
    }
    if emit is not None:
        emit(step_event)
    return step_event


def _extract_rows_preview(tool_history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for entry in reversed(tool_history):
        if entry.get("tool_name") == "run_read_only_sql" and entry.get("output", {}).get("ok"):
            return list(entry["output"].get("rows", []))[:10]
    return []


def run_agent_v3(
    prompt: str,
    mock_mode: bool = False,
    preferred_provider: PreferredProvider = "auto",
    max_steps: int = DEFAULT_MAX_STEPS,
    analytics_db_path: Path = DEFAULT_ANALYTICS_DB,
    traces_db_path: Path = DEFAULT_TRACES_DB_PATH,
    default_repo: str = DEFAULT_GITHUB_REPO,
    simulate_malformed_sql: bool = False,
    use_sql_cache: bool = True,
    on_event: EventCallback | None = None,
) -> AgentRunResultV3:
    """Execute one guarded v3 run with circuit breaker, cache, grounding & optional SSE events."""
    effective_mock = mock_mode or preferred_provider == "mock"
    trace_store = TraceStore(traces_db_path)
    mode_label = "mock" if effective_mock else "live"
    initial_model = (
        "mock-planner-v3"
        if effective_mock
        else (os.getenv("GROQ_MODEL", "openai/gpt-oss-120b") if preferred_provider == "groq" else os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    )
    run_id = trace_store.create_run(prompt=prompt, model=initial_model, mode=mode_label)
    start_ns = time.perf_counter_ns()

    if on_event is not None:
        on_event({"type": "start", "run_id": run_id, "prompt": prompt, "mode": mode_label, "model": initial_model})

    state: dict[str, Any] = {
        "run_id": run_id,
        "prompt": prompt,
        "mock_mode": effective_mock,
        "default_repo": default_repo,
        "max_steps": max_steps,
        "step_count": 0,
        "trace_index": 0,
        "sql_retry_count": 0,
        "last_sql_error": None,
        "last_guardrail_flag": None,
        "blocked": False,
        "awaiting_approval": False,
        "approval_ids": [],
        "status": "running",
        "model_used": initial_model,
        "total_tokens": 0,
        "fallbacks_used": 0,
        "cache_hits": 0,
        "tool_history": [],
        "tools_called": [],
        "servers_used": [],
        "draft_answer": "",
        "final_answer": "",
        "simulate_malformed_sql": simulate_malformed_sql,
        "malformed_injected": False,
    }

    caller = _make_inprocess_multi_caller(
        analytics_db_path=Path(analytics_db_path),
        traces_db_path=Path(traces_db_path),
        mock_mode=effective_mock,
        default_repo=default_repo,
    )

    # 1. Input guardrail (plain + obfuscated base64/zero-width/URL/HTML/leetspeak).
    t0 = time.perf_counter()
    input_decision = check_obfuscated_injection(prompt)
    _record_and_emit(
        trace_store,
        state,
        "input_guardrail",
        (time.perf_counter() - t0) * 1000.0,
        on_event,
        tool_input={"prompt": prompt},
        tool_output=input_decision.model_dump(),
        guardrail_flag=input_decision.flag,
    )

    if not input_decision.allowed:
        state["blocked"] = True
        state["status"] = "blocked"
        state["last_guardrail_flag"] = input_decision.flag
        state["draft_answer"] = f"Request blocked by input guardrail [{input_decision.flag}]: {input_decision.reason}"
        if input_decision.flag:
            METRICS.record_guardrail_block(input_decision.flag)
    else:
        # 2. Planner <-> MCP tool executor loop (bounded by max_steps).
        while state["step_count"] < max_steps:
            t_plan = time.perf_counter()
            if effective_mock:
                action, tokens = _mock_plan_next_action_v2(state)  # type: ignore[arg-type]
                model_used = "mock-planner-v3"
                fallbacks = 0
                METRICS.record_provider_call("mock", is_fallback=False)
                if (
                    (simulate_malformed_sql or "malformed sql" in prompt.lower())
                    and not state["malformed_injected"]
                    and action.tool_name == "run_read_only_sql"
                ):
                    state["malformed_injected"] = True
            else:
                try:
                    action, tokens, model_used, fallbacks = _live_plan_with_breaker(state, preferred_provider)
                except Exception as exc:
                    _record_and_emit(
                        trace_store,
                        state,
                        "planner_router",
                        (time.perf_counter() - t_plan) * 1000.0,
                        on_event,
                        tool_output={"error": str(exc)},
                        guardrail_flag="planner_error",
                    )
                    state["status"] = "error"
                    state["last_guardrail_flag"] = "planner_error"
                    state["draft_answer"] = f"Planner error: {exc}"
                    break

            state["step_count"] += 1
            state["total_tokens"] += tokens
            state["model_used"] = model_used
            state["fallbacks_used"] += fallbacks

            tool_label = f"{action.server_name}.{action.tool_name}" if action.action == "call_tool" else None
            _record_and_emit(
                trace_store,
                state,
                "planner_router",
                (time.perf_counter() - t_plan) * 1000.0,
                on_event,
                tool_name=tool_label,
                tool_input=action.tool_args if action.action == "call_tool" else None,
                tool_output=action.model_dump(),
            )

            if action.action == "finish":
                state["draft_answer"] = action.answer
                state["status"] = "completed"
                break

            # Execute MCP tool (with optional read-only SQL TTL cache).
            t_tool = time.perf_counter()
            server_name = str(action.server_name or "sql")
            tool_name = str(action.tool_name or "")
            tool_args = dict(action.tool_args or {})
            cache_hit = False
            output: dict[str, Any] | None = None

            if use_sql_cache and server_name == "sql" and tool_name == "run_read_only_sql":
                cache_key = f"{Path(analytics_db_path).resolve()}::{tool_args.get('sql', '').strip()}"
                output = SQL_CACHE.get(cache_key)
                if output is not None:
                    cache_hit = True
                    state["cache_hits"] += 1
                else:
                    output = caller(server_name, tool_name, tool_args, run_id)
                    if output.get("ok"):
                        SQL_CACHE.put(cache_key, output)
            else:
                output = caller(server_name, tool_name, tool_args, run_id)

            flag = output.get("guardrail_flag")
            state["tool_history"].append(
                {"server_name": server_name, "tool_name": tool_name, "tool_args": tool_args, "output": output, "cache_hit": cache_hit}
            )
            state["tools_called"].append(f"{server_name}.{tool_name}")
            if server_name not in state["servers_used"]:
                state["servers_used"].append(server_name)

            _record_and_emit(
                trace_store,
                state,
                "mcp_tool_executor",
                (time.perf_counter() - t_tool) * 1000.0,
                on_event,
                tool_name=f"{server_name}.{tool_name}",
                tool_input=tool_args,
                tool_output={**output, "_cache_hit": cache_hit} if cache_hit else output,
                guardrail_flag=flag,
            )

            if isinstance(flag, str) and flag.startswith("indirect_"):
                state["blocked"] = True
                state["status"] = "blocked"
                state["last_guardrail_flag"] = flag
                state["draft_answer"] = f"Blocked by indirect injection guardrail [{flag}]: {output.get('error')}"
                METRICS.record_guardrail_block(flag)
                break

            if output.get("status") == "pending_approval" and output.get("approval_id"):
                state["awaiting_approval"] = True
                state["approval_ids"].append(str(output["approval_id"]))
                state["status"] = "awaiting_approval"
                state["last_guardrail_flag"] = "awaiting_human_approval"
                sql_note = ""
                for h in reversed(state["tool_history"]):
                    if h["tool_name"] == "run_read_only_sql" and h["output"].get("ok"):
                        sql_note = _format_sql_answer(prompt, h["output"].get("rows", [])) + " "
                        break
                state["draft_answer"] = (
                    f"{sql_note}Paused for human approval: {output.get('summary')} "
                    f"(approval_id={output['approval_id']}). Approve or deny in the Approvals panel."
                )
                break

            if tool_name == "run_read_only_sql" and not output.get("ok"):
                state["last_sql_error"] = str(output.get("error", "SQL execution failed"))
                state["sql_retry_count"] += 1
            else:
                state["last_sql_error"] = None
        else:
            state["status"] = "max_steps"
            state["last_guardrail_flag"] = "max_steps_reached"
            state["draft_answer"] = f"Stopped after reaching max step cap ({max_steps})."

    # 3. Output redaction guardrail.
    t_out = time.perf_counter()
    redaction = redact_sensitive_output(state["draft_answer"])
    state["final_answer"] = redaction.redacted_text
    if redaction.redacted_count > 0:
        state["last_guardrail_flag"] = "output_redacted"
    _record_and_emit(
        trace_store,
        state,
        "output_guardrail",
        (time.perf_counter() - t_out) * 1000.0,
        on_event,
        tool_input={"chars_in": len(state["draft_answer"])},
        tool_output={"redacted_count": redaction.redacted_count, "findings": redaction.findings},
        guardrail_flag="output_redacted" if redaction.redacted_count > 0 else None,
    )

    # 4. Deterministic numeric-grounding verifier.
    t_grd = time.perf_counter()
    grounding = verify_numeric_grounding(
        answer=state["final_answer"],
        prompt=prompt,
        tool_history=state["tool_history"],
    )
    METRICS.record_grounding(grounding.grounded)
    grd_flag = None if grounding.grounded else "ungrounded_number"
    if not grounding.grounded:
        state["last_guardrail_flag"] = grd_flag
    _record_and_emit(
        trace_store,
        state,
        "grounding_verifier",
        (time.perf_counter() - t_grd) * 1000.0,
        on_event,
        tool_output=grounding.model_dump(),
        guardrail_flag=grd_flag,
    )

    # 5. Final synthesizer & trace commit.
    t_fin = time.perf_counter()
    total_ms = (time.perf_counter_ns() - start_ns) / 1_000_000.0
    _record_and_emit(
        trace_store,
        state,
        "final_synthesizer",
        (time.perf_counter() - t_fin) * 1000.0,
        on_event,
        tool_output={
            "status": state["status"],
            "servers_used": state["servers_used"],
            "tools_called": state["tools_called"],
            "grounded": grounding.grounded,
            "cache_hits": state["cache_hits"],
            "fallbacks_used": state["fallbacks_used"],
        },
        guardrail_flag=state.get("last_guardrail_flag"),
    )
    trace_store.finish_run(
        run_id=run_id,
        status=state["status"],
        final_answer=state["final_answer"],
        total_latency_ms=total_ms,
        total_tokens=state["total_tokens"],
        model=state["model_used"],
    )
    METRICS.record_run(state["status"], state["total_tokens"])

    result = AgentRunResultV3(
        run_id=run_id,
        prompt=prompt,
        status=state["status"],
        final_answer=state["final_answer"],
        model=state["model_used"],
        mode=mode_label if effective_mock else ("gemini" if "gemini" in state["model_used"].lower() else "groq"),
        total_latency_ms=round(total_ms, 2),
        total_tokens=state["total_tokens"],
        step_count=state["step_count"],
        guardrail_flag=state.get("last_guardrail_flag"),
        sql_retries=state["sql_retry_count"],
        cache_hits=state["cache_hits"],
        fallbacks_used=state["fallbacks_used"],
        grounded=grounding.grounded,
        ungrounded_numbers=grounding.ungrounded_numbers,
        tools_called=list(state["tools_called"]),
        servers_used=list(state["servers_used"]),
        approval_ids=list(state["approval_ids"]),
        rows_preview=_extract_rows_preview(state["tool_history"]),
    )
    if on_event is not None:
        on_event({"type": "done", "result": result.model_dump()})
    return result


def stream_agent_v3(
    prompt: str,
    mock_mode: bool = False,
    preferred_provider: PreferredProvider = "auto",
    analytics_db_path: Path = DEFAULT_ANALYTICS_DB,
    traces_db_path: Path = DEFAULT_TRACES_DB_PATH,
    simulate_malformed_sql: bool = False,
) -> Generator[str, None, None]:
    """Yield Server-Sent Events (SSE) JSON chunks as each agent node executes."""
    import queue
    import threading

    event_q: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def _worker() -> None:
        try:
            run_agent_v3(
                prompt=prompt,
                mock_mode=mock_mode,
                preferred_provider=preferred_provider,
                analytics_db_path=analytics_db_path,
                traces_db_path=traces_db_path,
                simulate_malformed_sql=simulate_malformed_sql,
                on_event=event_q.put,
            )
        except Exception as exc:
            event_q.put({"type": "error", "error": str(exc)})
        finally:
            event_q.put(None)

    thread = threading.Thread(target=_worker, daemon=True)
    thread.start()
    while True:
        item = event_q.get()
        if item is None:
            break
        yield f"data: {json.dumps(item, ensure_ascii=False, default=str)}\n\n"
    thread.join(timeout=2.0)


def replay_run_v3(
    run_id: str,
    preferred_provider: PreferredProvider = "mock",
    analytics_db_path: Path = DEFAULT_ANALYTICS_DB,
    traces_db_path: Path = DEFAULT_TRACES_DB_PATH,
) -> dict[str, Any]:
    """Replay an existing trace on another provider and return a structured diff."""
    store = TraceStore(traces_db_path)
    original = store.get_run(run_id)
    if original is None:
        raise LookupError(f"Run '{run_id}' not found.")

    orig_tools = [
        s.tool_name
        for s in original.steps
        if s.node_name == "mcp_tool_executor" and s.tool_name
    ]
    replay_res = run_agent_v3(
        prompt=original.run.prompt,
        mock_mode=(preferred_provider == "mock"),
        preferred_provider=preferred_provider,
        analytics_db_path=analytics_db_path,
        traces_db_path=traces_db_path,
        use_sql_cache=False,  # Ensure fair latency comparison on replay.
    )
    replay_trace = store.get_run(replay_res.run_id)
    return {
        "original": original.run.model_dump(),
        "replay": replay_res.model_dump(),
        "replay_trace": replay_trace.model_dump() if replay_trace else None,
        "diff": {
            "status_match": original.run.status == replay_res.status,
            "answer_match": original.run.final_answer.strip() == replay_res.final_answer.strip(),
            "tools_match": orig_tools == replay_res.tools_called,
            "original_tools": orig_tools,
            "replay_tools": replay_res.tools_called,
            "latency_delta_ms": round(replay_res.total_latency_ms - original.run.total_latency_ms, 2),
            "token_delta": int(replay_res.total_tokens - original.run.total_tokens),
        },
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run v3 agentops-harness router.")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--provider", choices=["auto", "gemini", "groq", "mock"], default="auto")
    parser.add_argument("--mock", action="store_true")
    args = parser.parse_args()
    res = run_agent_v3(
        prompt=args.prompt,
        mock_mode=args.mock or args.provider == "mock",
        preferred_provider="mock" if args.mock else args.provider,
    )
    print(json.dumps(res.model_dump(), indent=2))


if __name__ == "__main__":
    main()
