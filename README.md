# PostMortemOS — Self-Learning SRE Incident Commander & Pre-Deploy Risk Agent

PostMortemOS is an AI incident triage and pre-deploy risk agent built with **LangGraph**, **Gemini**, **Hindsight**, and **Band AI Desktop**. Instead of treating every production outage like day one, PostMortemOS retains incident outcomes, human SRE overrides, and failed fixes so it gets measurably smarter across interactions (`Interaction 1 -> 5 -> 20`).

---

## Architecture

```mermaid
flowchart LR
    Input["Alert Log or PR Diff"] --> Ingest["LangGraph: ingest_event"]
    Ingest --> Recall["LangGraph: recall_service_and_org"]
    Recall --> SvcBank[("Hindsight Service Bank\npostmortemos-svc-{service}")]
    Recall --> OrgBank[("Hindsight Org Playbooks\npostmortemos-org-playbooks")]
    Recall --> Reflect["LangGraph: reflect_on_risk"]
    Reflect --> SvcBank
    Reflect --> OrgBank
    Reflect --> Gemini["LangGraph: gemini_diagnose\n(Structured Output + JSON Recovery + Fallback)"]
    Gemini --> HITL["LangGraph: hitl_gate\n(Band AI Desktop Approval)"]
    HITL --> Retain["LangGraph: retain_decision"]
    Retain --> SvcBank
```

### Stack
- **Orchestration**: `langgraph` (`StateGraph` + `MemorySaver` checkpointer)
- **LLM**: `langchain-google-genai` (`gemini-2.5-flash` with Pydantic structured output, JSON recovery parser, and deterministic fallback recovery on tool-calling/429 errors)
- **Long-Term Memory**: `hindsight-client` + `hindsight-langgraph` (`acreate_bank`, `aretain`, `arecall`, `areflect`, `create_hindsight_tools`)
- **Agent Collaboration & HITL**: `band-sdk[langgraph]` (`LangGraphAdapter` + `Agent.create`) for **Band AI Desktop** (`https://www.band.ai`)
- **API & Demo UI**: `fastapi` + `uvicorn` + interactive Side-by-Side Comparison Dashboard (`/`)

---

## How Hindsight Memory Is Used

Hindsight is the core learning engine (`src/memory.py`) rather than simple chat history:

1. **Dual-Bank Isolation**:
   - **Service Bank** (`postmortemos-svc-<service>`): Captures service-specific stack traces, DB/pool limits, and engineer overrides.
   - **Org Playbook Bank** (`postmortemos-org-playbooks`): Captures cross-service post-mortems and deployment anti-patterns.
2. **Custom Bank Missions (`acreate_bank`)**:
   - `retain_mission` guides extraction of error codes, failed remediations, and timestamps.
   - `observations_mission` synthesizes recurring failure patterns and negative constraints.
   - `reflect_mission` configures a skeptical SRE persona that blocks fixes known to cause secondary outages.
3. **All Three Verbs (`retain`, `recall`, `reflect`)**:
   - `recall` queries both banks in parallel (`arecall`) using hybrid semantic + keyword + entity/temporal search.
   - `reflect` synthesizes historical contradictions and pre-deploy risks (`areflect`).
   - `retain` writes back closed-loop SRE rejections (`POST /api/override` or Band room `record_sre_override`) tagged with `override`, `negative-constraint`, and `failed-fix` so harmful actions are blocked on the very next run.

---

## Quick Start

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env`:
```powershell
Copy-Item .env.example .env
```
Fill in:
- `GEMINI_API_KEY` — Google Gemini API key
- `HINDSIGHT_API_URL` & `HINDSIGHT_API_KEY` — Hindsight Cloud (`https://api.hindsight.vectorize.io`, register at `https://ui.hindsight.vectorize.io`) or local Hindsight (`http://localhost:8888`)
- `BAND_AGENT_ID` & `BAND_API_KEY` — From Band AI Desktop / `https://app.band.ai` (`Connect remote agent`)
- Optional offline preview: set `ENABLE_OFFLINE_MIRROR=true` ONLY if testing locally without live Hindsight credentials.

### 3. Run the Command Center Dashboard & API
```powershell
.\.venv\Scripts\python.exe -m uvicorn src.app:app --reload
```
Open `http://127.0.0.1:8000` in your browser.

### 4. Connect to Band AI Desktop
Download **Band AI Desktop** (`https://www.band.ai`), create a remote agent, set `BAND_AGENT_ID` and `BAND_API_KEY` in `.env` (or copy `agent_config.yaml.example` to `agent_config.yaml`), and start the Band runner:
```powershell
.\.venv\Scripts\python.exe -m src.band_runner
```
Inside any Band room, `@mention` your agent to run `triage_incident`, `check_predeploy_risk`, `record_sre_override`, or Hindsight tools (`hindsight_retain`, `hindsight_recall`, `hindsight_reflect`).

### 5. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 60-Second Walkthrough: Learning Across Interactions
1. Click **Stage 1: Cold Start (1 log)** and run **Incident: checkout-api P2024 & ECONNRESET Surge**. Both Stateless Gemini and PostMortemOS give generic pod-restart advice (`confidence ~48%`).
2. Click **Stage 20: Org-Wide Wisdom (20 memories)** and click **Run Side-by-Side Analysis** again:
   - Stateless Gemini still recommends `kubectl rollout restart`.
   - PostMortemOS recalls `INC-104` & `INC-109`, **blocks pod restarts**, cites PgBouncer saturation, and surfaces the verified pool-rollback remediation.
3. Switch preset to **Pre-Deploy PR #847** and run: Hindsight `reflect` flags the PR as `CRITICAL` before merge because `replicas * PRISMA_POOL_MAX` exceeds `PGBOUNCER_DEFAULT_POOL_SIZE`.
4. Use **Section 3 (Teach It Once)** to retain a custom SRE override, re-run, and watch Hindsight enforce it immediately in the **Glass-Box Trace**.

---

## Project Structure
- `src/config.py` — Typed environment settings
- `src/memory.py` — Dual-bank Hindsight client + `hindsight-langgraph` integration + transparent trace capture
- `src/graph.py` — LangGraph `StateGraph` + Gemini resilient structured output / fallback recovery
- `src/seed.py` — 20 realistic incident post-mortems & 3 demo presets (`Stage 1 -> 5 -> 20`)
- `src/band_runner.py` — `band-sdk[langgraph]` adapter for Band AI Desktop rooms
- `src/app.py` & `src/static/index.html` — FastAPI backend & side-by-side comparison UI
- `tests/test_agent.py` — Automated tests covering learning curve, pre-deploy risk, override retention, Gemini recovery, Band wiring, and FastAPI routes
