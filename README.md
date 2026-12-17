# PostMortemOS — Self-Learning SRE Incident Commander & Pre-Deploy Risk Agent

PostMortemOS is an AI incident triage and pre-deploy risk agent built with **LangGraph**, **Gemini**, **Hindsight**, and **Band AI Desktop**. Instead of treating every production outage like day one, PostMortemOS retains incident outcomes, human SRE overrides, and failed fixes so it gets measurably smarter across interactions (`Interaction 1 -> 5 -> 20`).

---

## Architecture, Agent Security & System Design

```mermaid
flowchart TB
    subgraph Boundary["1. Untrusted Input & Security Boundary (src/security.py)"]
        Raw["Alert Log / Stack Trace / PR Diff"] --> Guard["security_guard\n• Redact Secrets/URIs/Keys\n• Quarantine Prompt Injections\n• Cap Payload (12k chars)"]
    end

    subgraph Orchestration["2. LangGraph Multi-Agent Orchestration (src/graph.py)"]
        Guard --> Recall["recall_service_and_org\n(Parallel Async Retrieval)"]
        Recall --> Reflect["reflect_on_risk\n(Negative-Constraint Synthesis)"]
        Reflect --> Router{"route_specialist\n(Conditional Edge)"}
        Router -- "mode=incident" --> IncidentAgent["incident_triage_specialist\n(Gemini + 3-Tier Recovery)"]
        Router -- "mode=predeploy" --> PreDeployAgent["predeploy_auditor_specialist\n(Gemini + Capacity Math)"]
        IncidentAgent --> PolicyGate["policy_and_hitl_gate\n• Block DROP/FLUSHALL/ns delete\n• Enforce Negative Constraints\n• Trigger Band HITL on High Risk"]
        PreDeployAgent --> PolicyGate
        PolicyGate --> Retain["retain_decision\n(Sanitized Writeback Only)"]
    end

    subgraph Memory["3. Dual-Bank Hindsight Memory (src/memory.py)"]
        SvcBank[("Service Bank\npostmortemos-svc-{service}")]
        OrgBank[("Org Playbook Bank\npostmortemos-org-playbooks")]
        Recall <--> SvcBank
        Recall <--> OrgBank
        Reflect <--> SvcBank
        Reflect <--> OrgBank
        Retain --> SvcBank
    end

    subgraph Collab["4. Human-in-the-Loop & Observability"]
        PolicyGate --> Band["Band AI Desktop Room\n(band-sdk LangGraphAdapter)"]
        Band -- "SRE Override / Rejection" --> Retain
        Orchestration --> UI["FastAPI Side-by-Side UI\n(Stateless vs Memory + Glass-Box Trace)"]
    end
```

### Key Agent Security Controls
- **Zero-Secret Leakage Before LLM & Memory**: `sanitize_untrusted_input()` scrubs Postgres/Redis/Mongo URIs, Bearer tokens, Google (`AIza...`) & AWS (`AKIA...`) keys, and inline secret key-values into `[REDACTED_SECRET]` *before* any Gemini call or Hindsight `retain`.
- **Indirect Prompt-Injection Defense**: Malicious directives hidden in logs or PR comments (`ignore previous instructions`, `bypass approval`, `system prompt`) are quarantined into `[QUARANTINED_INJECTION_DIRECTIVE]` and automatically escalate the run to human approval.
- **Deterministic Action Policy Guardrail**: `verify_action_policy()` intercepts destructive commands (`DROP TABLE`, `FLUSHALL`, `rm -rf /`, `kubectl delete namespace`) and actions conflicting with Hindsight negative constraints, stripping them from `recommended_actions` and placing them in `blocked_actions`.
- **Service-Scoped Memory Isolation**: Each microservice reads/writes its own isolated Hindsight `bank_id`, preventing cross-service memory poisoning; cross-cutting rules live in a dedicated org playbook bank.
- **Token-DoS Bounding**: Inputs are clamped to `MAX_INPUT_CHARS` (`12,000`) at ingress before entering the graph.

### Key System Design & Orchestration Patterns
- **Supervisor + Conditional Specialist Routing**: A single LangGraph `StateGraph` separates deterministic security/memory stages from mode-routed specialist reasoning (`incident_triage_specialist` vs `predeploy_auditor_specialist`).
- **3-Tier LLM Fault Tolerance**: Native Gemini `with_structured_output(IncidentDiagnosis)` → strict JSON extraction retry on schema/tool-call errors → deterministic Hindsight-grounded fallback so outages never crash triage.
- **Parallel Dual-Bank Fan-Out**: `recall_dual_bank` and `reflect_dual_bank` execute concurrent `asyncio.gather` calls across service and org memory banks to keep retrieval latency low.
- **A/B Stateless Baseline Evaluation**: Runs a parallel memory-free baseline alongside the orchestrated graph so every recommendation change is auditable.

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
- `src/security.py` — Untrusted input sanitizer (secret/PII redaction, prompt-injection quarantine) and deterministic action policy guardrail
- `src/memory.py` — Dual-bank Hindsight client + `hindsight-langgraph` integration + transparent trace capture
- `src/graph.py` — Multi-agent LangGraph `StateGraph` (security boundary, specialist routing, Gemini resilient structured output, policy/HITL gate)
- `src/seed.py` — 20 realistic incident post-mortems & 3 demo presets (`Stage 1 -> 5 -> 20`)
- `src/band_runner.py` — `band-sdk[langgraph]` adapter for Band AI Desktop rooms
- `src/app.py` & `src/static/index.html` — FastAPI backend & side-by-side comparison UI
- `tests/test_agent.py` — Automated tests covering learning curve, pre-deploy risk, override retention, Gemini recovery, Band wiring, and FastAPI routes
