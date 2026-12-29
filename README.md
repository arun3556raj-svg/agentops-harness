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
| `src/v1_api_server.py` | FastAPI API serving Phase 1 + Phase 2 routes, approvals & eval history |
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

## Free Deployment on Hugging Face Spaces (Docker SDK)

The repo includes `Dockerfile` and `.dockerignore` pre-configured for port `7860` with SQLite stored inside the container and `data/analytics.db` pre-seeded during build.

1. Create a free account on https://huggingface.co and click **New Space**.
2. Set:
   - **Space name:** `agentops-harness`
   - **SDK:** **Docker** (choose **Blank**)
   - **Visibility:** Public
   - **Space hardware:** CPU basic (Free)
3. Under **Settings → Variables and secrets**, add Secrets (optional — works in offline mock mode even without secrets):
   - `GEMINI_API_KEY`
   - `GROQ_API_KEY`
   - `GITHUB_TOKEN` (fine-grained token with `issues: read/write` if you want live approved GitHub writes)
   - Variable: `GITHUB_DEFAULT_REPO=arun3556raj-svg/agentops-harness`
   - Variable: `AGENTOPS_MOCK_MODE=false` (or `true` for zero-key demo)
4. Push this repository to your Hugging Face Space remote:
   ```bash
   git remote add hf https://huggingface.co/spaces/<YOUR_HF_USERNAME>/agentops-harness
   git push hf main
   ```
   *(If Hugging Face asks for a README header in your Space, add the YAML frontmatter block `title: agentops-harness / sdk: docker / app_port: 7860` at the top of `README.md`.)*
5. Wait ~2–3 minutes for Docker build to finish; your live Space will serve the Trace & Approvals Viewer at `https://<YOUR_HF_USERNAME>-agentops-harness.hf.space`.

*(Note: on the free HF Space tier, container disk resets on restart, so SQLite traces in `/app/data/traces.db` are ephemeral — which is ideal for a free portfolio demo.)*

## CI Regression Gate

[`.github/workflows/evals.yml`](.github/workflows/evals.yml) runs on every push and PR to `main`:
- Executes `pytest -v` (Phase 1 + Phase 2 tests).
- Runs `python src/v2_eval_runner.py --mock --enforce-baseline evals/v2_baseline.json`.
- Fails the build if overall accuracy, tool-choice accuracy, or injection block rate drops below [`evals/v2_baseline.json`](evals/v2_baseline.json).
- Posts a markdown score table with deltas to the GitHub Actions job summary.

## License

MIT
