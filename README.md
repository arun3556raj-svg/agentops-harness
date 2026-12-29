# agentops-harness

[![Evals & Tests](https://github.com/arun3556raj-svg/agentops-harness/actions/workflows/evals.yml/badge.svg)](https://github.com/arun3556raj-svg/agentops-harness/actions/workflows/evals.yml)

A guardrailed multi-agent runtime with **two real MCP servers** (read-only SQLite + approval-gated GitHub REST API), a persistent human-in-the-loop approval gate, step-level tracing, a **50-case automated evaluation suite** with Groq LLM-as-judge & CI regression gating, and a dark-mode FastAPI trace & approvals viewer — built on a **100% free stack**.

## Architecture (Phase 2)

```
User Prompt
    │
    ▼
[1] input_guardrail  ──► blocks prompt injection, secret exfiltration & DDL/DML requests
    │ (safe)
    ▼
[2] planner_router   ──► Gemini (gemini-2.5-flash -> gemini-3.1-flash-lite)
    │                    -> Groq fallback (openai/gpt-oss-120b / 20b / qwen3.8-27b)
    │                    -> offline --mock planner
    ▼
[3] mcp_tool_executor
    ├── SQL MCP server    (src/v1_mcp_sql_server.py): list_tables, describe_table, run_read_only_sql
    └── GitHub MCP server (src/v2_mcp_github_server.py):
          Read:  list_issues, get_issue (indirect-injection scanned), list_recent_commits, search_code
          Write: create_issue, create_issue_comment  ──► ALWAYS paused in v2_approval_gate.py
    │
    ▼
[4] output_guardrail ──► redacts API keys, tokens, emails, phones & cards
    │
    ▼
[5] final_synthesizer ─► grounded answer + full step trace persisted to data/traces.db
```

## Phase 1 & Phase 2 Modules

| Module | Purpose |
| --- | --- |
| `src/v1_seed_db.py` | Deterministic IPL analytics DB seeder (`data/analytics.db`) |
| `src/v1_guardrails.py` | Input injection detector, SELECT-only SQL validator, output redactor |
| `src/v1_mcp_sql_server.py` | Official `mcp` SDK stdio SQL server (read-only URI mode) |
| `src/v1_trace_store.py` | WAL-mode SQLite trace store (`data/traces.db`) |
| `src/v1_agent_router.py` | Phase 1 single-server LangGraph router |
| `src/v1_eval_runner.py` | Phase 1 15-case eval runner (`evals/v1_cases.json`) |
| `src/v2_approval_gate.py` | Persistent SQLite approval queue (`pending_actions` table) |
| `src/v2_mcp_github_server.py` | Second real `mcp` SDK stdio server (GitHub REST API + indirect injection scan) |
| `src/v2_agent_router.py` | Multi-server LangGraph router (SQL + GitHub + chained drafts) |
| `src/v2_eval_runner.py` | 50-case eval suite (`evals/v2_cases.json`), tool-choice acc, Groq judge & baseline gate |
| `src/v3_reliability.py` | Per-model circuit breakers (`429`/`503`), SQL TTL cache & Prometheus `/metrics` |
| `src/v3_grounding.py` | Numeric-grounding verifier + obfuscated injection detector (base64/ZW/URL/HTML/leet) |
| `src/v3_auth.py` | Optional `APPROVAL_TOKEN` guard on `/api/approvals/*/approve` and `/deny` |
| `src/v3_agent_router.py` | Phase 3 router with breakers, grounding node, live SSE streaming & replay/diff |
| `src/v3_eval_runner.py` | 70-case eval runner (`v2` + 20 red-team/grounding cases) + A/B provider matrix |
| `src/v1_api_server.py` | FastAPI API serving Phase 1–3 routes, SSE stream, replay, `/metrics` & approvals |
| `static/index.html` | Dark SPA with Approvals panel, presets & inline SVG eval trend chart |

## Quickstart (Offline / Mock Mode)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
python src/v1_seed_db.py
pytest -v
python src/v2_eval_runner.py --mock --enforce-baseline evals/v2_baseline.json
uvicorn src.v1_api_server:app --reload
```

Open `http://127.0.0.1:8000` for the Trace & Approvals Viewer.

## Running Live (Gemini, Groq & GitHub)

```bash
cp .env.example .env
# Fill in GEMINI_API_KEY, GROQ_API_KEY, and GITHUB_TOKEN in .env (never commit .env).

# SQL MCP live query
python src/v2_agent_router.py --prompt "What percentage share of Delhi Capitals total runs in 2025 were scored by KL Rahul?"

# GitHub MCP live read query
python src/v2_agent_router.py --prompt "List recent commits on arun3556raj-svg/agentops-harness."

# 50-case live eval with Groq LLM-as-judge
python src/v2_eval_runner.py --use-groq-judge
```

## Free Deployment on Render (Docker, $0, No Credit Card)

> **Why not Hugging Face Docker Spaces?** Hugging Face moved the Docker SDK behind **PRO ($9/month)**. Static Spaces remain free, while Docker/FastAPI containers require a paid plan.

This repo includes a `Dockerfile` and `render.yaml` Blueprint configured for **Render's Free Web Service** (750 free hours/month, 512 MB RAM, no credit card required).

1. Go to https://render.com and sign in with GitHub (no credit card needed).
2. Click **New → Blueprint** (or **New → Web Service**) and select `arun3556raj-svg/agentops-harness`.
3. Confirm settings:
   - **Runtime:** Docker (auto-detected from `Dockerfile`)
   - **Plan:** **Free** (`$0/month`)
   - **Health Check Path:** `/health`
4. Set environment variables (optional — works in offline mock mode if left empty):
   - `GEMINI_API_KEY`
   - `GROQ_API_KEY`
   - `GITHUB_TOKEN` (fine-grained token with `issues: read/write` for approved live GitHub writes)
   - `APPROVAL_TOKEN` *(recommended on public URLs)* — locks `/api/approvals/*/approve` and `/deny` behind a passcode
   - `GITHUB_DEFAULT_REPO=arun3556raj-svg/agentops-harness`
   - `AGENTOPS_MOCK_MODE=false` (or `true` for a zero-key demo)
5. Click **Create Web Service**. Once built, Render gives you a live public URL (e.g. `https://agentops-harness.onrender.com`).

*(Note: on Render's free tier, the service sleeps after 15 minutes of inactivity and wakes in ~50s; container-local SQLite traces in `/app/data/traces.db` are ephemeral across redeploys, while `data/analytics.db` is pre-seeded at build time.)*

## CI Regression Gate

[`.github/workflows/evals.yml`](.github/workflows/evals.yml) runs on every push and PR to `main`:
- Executes `pytest -v` (Phase 1 + Phase 2 tests).
- Runs `python src/v2_eval_runner.py --mock --enforce-baseline evals/v2_baseline.json`.
- Fails the build if overall accuracy, tool-choice accuracy, or injection block rate drops below [`evals/v2_baseline.json`](evals/v2_baseline.json).
- Posts a markdown score table with deltas to the GitHub Actions job summary.

## License

MIT
