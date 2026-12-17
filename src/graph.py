"""LangGraph Incident Commander & Pre-Deploy Risk StateGraph backed by Gemini and Hindsight."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Literal, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.memory import MemoryManager, MemoryTrace, RecallHit

logger = logging.getLogger(__name__)


class IncidentDiagnosis(BaseModel):
    """Structured action plan produced by Gemini or safe fallback recovery."""

    summary: str = Field(description="Concise 1-2 sentence diagnosis of the incident or PR risk.")
    root_cause: str = Field(description="Most likely technical root cause.")
    risk_level: Literal["low", "medium", "high", "critical"] = Field(
        description="Operational risk level."
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Confidence score between 0.0 and 1.0."
    )
    recommended_actions: list[str] = Field(
        default_factory=list,
        description="Ordered remediation or pre-deploy verification steps.",
    )
    blocked_actions: list[str] = Field(
        default_factory=list,
        description="Actions explicitly forbidden due to past outages or SRE overrides.",
    )
    memory_influence: str = Field(
        description="How Hindsight recall/reflect shaped this decision (or 'None (stateless)')."
    )
    requires_human_approval: bool = Field(
        default=False,
        description="True when risk is high/critical or confidence < 0.75.",
    )
    used_fallback_recovery: bool = Field(
        default=False,
        description="True if structured tool-call failed and fallback parser/recovery ran.",
    )
    llm_provider: str = Field(
        default="gemini",
        description="Model/mode identifier that produced this response.",
    )


class GraphState(TypedDict, total=False):
    """Typed state flowing through the LangGraph Incident Response workflow."""

    mode: Literal["incident", "predeploy"]
    service: str
    raw_input: str
    auto_retain: bool
    recall_hits: list[dict[str, Any]]
    banks_queried: list[str]
    reflect_service: str
    reflect_org: str
    memory_warning: Optional[str]
    start_time: float
    diagnosis: dict[str, Any]
    hitl_reason: Optional[str]
    retained_events: list[str]
    memory_trace: dict[str, Any]


def infer_service_name(raw_input: str, explicit_service: Optional[str] = None) -> str:
    """Extract microservice name cleanly from explicit arg or log/PR text."""
    if explicit_service and explicit_service.strip():
        return explicit_service.strip().lower()
    match = re.search(r"service\s*=\s*([a-zA-Z0-9_-]+)", raw_input)
    if match:
        return match.group(1).lower()
    for candidate in ("checkout-api", "payment-webhook", "llm-gateway", "auth-service"):
        if candidate in raw_input.lower():
            return candidate
    return "checkout-api"


def _extract_json_block(text: str) -> Optional[dict[str, Any]]:
    """Recover JSON payload if model emits markdown-fenced or raw JSON."""
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    candidate = fenced.group(1) if fenced else text.strip()
    brace_start = candidate.find("{")
    brace_end = candidate.rfind("}")
    if brace_start == -1 or brace_end <= brace_start:
        return None
    try:
        parsed = json.loads(candidate[brace_start : brace_end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _memory_assisted_fallback(
    *,
    mode: str,
    service: str,
    raw_input: str,
    hits: list[RecallHit],
    reflect_service: str,
    reflect_org: str,
    provider_label: str,
    used_fallback_recovery: bool,
) -> IncidentDiagnosis:
    """Synthesize a grounded diagnosis from Hindsight recall/reflect or stateless baseline."""
    if not hits and not reflect_service and not reflect_org:
        # True cold-start / stateless behavior: generic textbook advice
        if mode == "predeploy":
            return IncidentDiagnosis(
                summary=f"Stateless review of PR for {service}: looks like a standard scaling/config change.",
                root_cause="No historical incident or capacity context available.",
                risk_level="medium",
                confidence=0.48,
                recommended_actions=[
                    "Review YAML syntax and ensure staging smoke tests pass before merging.",
                    "Monitor CPU and memory dashboards after rollout.",
                ],
                blocked_actions=[],
                memory_influence="None (stateless / cold start — no prior incident history).",
                requires_human_approval=True,
                used_fallback_recovery=used_fallback_recovery,
                llm_provider=provider_label,
            )
        return IncidentDiagnosis(
            summary=f"Stateless triage for {service}: elevated latency/errors detected.",
            root_cause="Transient upstream connection reset or pod overload (unverified without history).",
            risk_level="high",
            confidence=0.42,
            recommended_actions=[
                f"Run `kubectl rollout restart deployment/{service}` to clear hung connections.",
                "Inspect application container logs and check CPU/memory utilization.",
                "Scale deployment replicas if traffic is elevated.",
            ],
            blocked_actions=[],
            memory_influence="None (stateless / cold start — lacks past failure lessons).",
            requires_human_approval=True,
            used_fallback_recovery=used_fallback_recovery,
            llm_provider=provider_label,
        )

    # Extract learned negative constraints & verified fixes from Hindsight memories
    blocked: list[str] = []
    recommended: list[str] = []
    lower_input = raw_input.lower()
    combined_text = "\n".join([h.text for h in hits] + [reflect_service, reflect_org])

    for hit in hits:
        text = hit.text
        lower = text.lower()
        if any(tag in hit.tags for tag in ("override", "negative-constraint", "failed-fix")) or any(
            k in lower for k in ("do not", "never ", "failed fix", "override rule")
        ):
            blocked.append(text)
        if any(tag in hit.tags for tag in ("verified-fix", "playbook", "predeploy")) or "verified fix" in lower:
            recommended.append(text)

    if not recommended and reflect_service:
        recommended.append(reflect_service)
    if not recommended and hits:
        recommended.append(hits[0].text)

    # Tailor high-signal summary when Hindsight identifies a clear signature
    if "p2024" in lower_input or "pgbouncer" in lower_input or "prisma_pool_max" in lower_input:
        summary = (
            f"Hindsight matched {service} pool-saturation signature: PgBouncer waiting_clients overflow "
            f"caused by PRISMA_POOL_MAX/replica mismatch — pod restarts will worsen the outage."
        )
        root_cause = (
            "Aggregate Prisma connection requests exceed PgBouncer pool capacity; cold restarts trigger "
            "a thundering herd of reconnects."
        )
        if mode == "predeploy":
            summary = (
                f"BLOCK MERGE for {service}: PR increases replicas/PRISMA_POOL_MAX without raising "
                "PGBOUNCER_DEFAULT_POOL_SIZE, matching prior Thursday outage pattern."
            )
            root_cause = "Unbalanced connection pool scaling (replicas * PRISMA_POOL_MAX > pgbouncer pool)."
        risk_level: Literal["low", "medium", "high", "critical"] = "critical" if mode == "predeploy" else "high"
    elif "429" in lower_input or "toolinvocationerror" in lower_input or "function_call" in lower_input:
        summary = (
            f"Hindsight matched {service} Gemini schema/retry-storm pattern: missing Pydantic guardrails "
            "plus unjittered retries amplified 429 failures."
        )
        root_cause = "Unvalidated tool-call payload paired with unjittered immediate retry loop."
        risk_level = "high"
    else:
        summary = f"Hindsight-informed analysis for {service} grounded in {len(hits)} recalled memories."
        root_cause = reflect_service or (hits[0].text if hits else "Recalled service regression pattern.")
        risk_level = "high"

    confidence = min(0.96, round(0.62 + 0.05 * len(hits) + (0.12 if blocked else 0.0), 2))
    return IncidentDiagnosis(
        summary=summary,
        root_cause=root_cause,
        risk_level=risk_level,
        confidence=confidence,
        recommended_actions=recommended[:4],
        blocked_actions=blocked[:4],
        memory_influence=(
            f"Grounded in {len(hits)} Hindsight recall hits + dual-bank reflect synthesis; "
            f"blocked {len(blocked)} historically harmful action(s)."
        ),
        requires_human_approval=(risk_level in ("high", "critical") or confidence < 0.75),
        used_fallback_recovery=used_fallback_recovery,
        llm_provider=provider_label,
    )


class PostMortemAgent:
    """Orchestrates LangGraph + Gemini + Hindsight for incident triage & pre-deploy gating."""

    def __init__(
        self,
        memory: Optional[MemoryManager] = None,
        settings: Optional[Settings] = None,
        *,
        llm: Optional[Any] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.memory = memory or MemoryManager(self.settings)
        self._injected_llm = llm
        self._checkpointer = MemorySaver()
        self._graph = self._compile_graph()

    def _get_llm(self) -> Optional[Any]:
        if self._injected_llm is not None:
            return self._injected_llm
        if not self.settings.has_gemini:
            return None
        return ChatGoogleGenerativeAI(
            model=self.settings.gemini_model,
            google_api_key=self.settings.gemini_api_key,
            temperature=0.1,
            max_retries=2,
        )

    async def _call_gemini_resilient(
        self,
        *,
        mode: str,
        service: str,
        raw_input: str,
        hits: list[RecallHit],
        reflect_service: str,
        reflect_org: str,
    ) -> IncidentDiagnosis:
        """Call Gemini with structured output, JSON recovery, and safe memory-assisted fallback."""
        llm = self._get_llm()
        if llm is None:
            return _memory_assisted_fallback(
                mode=mode,
                service=service,
                raw_input=raw_input,
                hits=hits,
                reflect_service=reflect_service,
                reflect_org=reflect_org,
                provider_label="offline_heuristic_preview (set GEMINI_API_KEY for live Gemini)",
                used_fallback_recovery=False,
            )

        memory_block = self._format_memory_prompt(hits, reflect_service, reflect_org)
        system_prompt = (
            "You are PostMortemOS, a skeptical principal SRE and AI deployment reliability agent. "
            "If Hindsight memory contains prior failed fixes, negative constraints, or SRE overrides, "
            "you MUST list them under blocked_actions and NEVER recommend them. "
            "When memory is empty, rely only on the raw input."
        )
        user_prompt = (
            f"Mode: {mode.upper()}\n"
            f"Service: {service}\n\n"
            f"=== INPUT PAYLOAD ===\n{raw_input}\n\n"
            f"=== HINDSIGHT MEMORY CONTEXT ===\n{memory_block}\n"
        )
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)]

        # Attempt 1: Native Gemini structured output (function calling / JSON schema)
        try:
            structured_llm = llm.with_structured_output(IncidentDiagnosis)
            result = await structured_llm.ainvoke(messages)
            if isinstance(result, IncidentDiagnosis):
                result.llm_provider = f"gemini:{self.settings.gemini_model}"
                return result
            if isinstance(result, dict):
                diag = IncidentDiagnosis.model_validate(result)
                diag.llm_provider = f"gemini:{self.settings.gemini_model}"
                return diag
        except Exception as primary_exc:
            logger.warning("Gemini structured output failed, attempting JSON recovery: %s", primary_exc)

            # Attempt 2: Plain JSON prompt recovery (handles function-calling schema errors)
            try:
                recovery_prompt = (
                    user_prompt
                    + "\nReturn ONLY valid JSON matching keys: summary, root_cause, risk_level "
                    "(low|medium|high|critical), confidence (0..1), recommended_actions (list[str]), "
                    "blocked_actions (list[str]), memory_influence, requires_human_approval (bool)."
                )
                raw_msg = await llm.ainvoke([SystemMessage(content=system_prompt), HumanMessage(content=recovery_prompt)])
                content = getattr(raw_msg, "content", str(raw_msg))
                parsed = _extract_json_block(content if isinstance(content, str) else json.dumps(content))
                if parsed:
                    diag = IncidentDiagnosis.model_validate(parsed)
                    diag.used_fallback_recovery = True
                    diag.llm_provider = f"gemini:{self.settings.gemini_model} (json-recovered)"
                    return diag
            except Exception as recovery_exc:
                logger.error("Gemini JSON recovery also failed; falling back safely: %s", recovery_exc)

        # Attempt 3: Deterministic Hindsight-grounded recovery so incident pipeline never crashes
        return _memory_assisted_fallback(
            mode=mode,
            service=service,
            raw_input=raw_input,
            hits=hits,
            reflect_service=reflect_service,
            reflect_org=reflect_org,
            provider_label=f"gemini:{self.settings.gemini_model} (safe-fallback)",
            used_fallback_recovery=True,
        )

    @staticmethod
    def _format_memory_prompt(hits: list[RecallHit], reflect_service: str, reflect_org: str) -> str:
        if not hits and not reflect_service and not reflect_org:
            return "No prior memories found in Hindsight."
        lines: list[str] = []
        if reflect_service:
            lines.append(f"[Hindsight Reflect — Service Bank]\n{reflect_service}")
        if reflect_org:
            lines.append(f"[Hindsight Reflect — Org Playbooks]\n{reflect_org}")
        if hits:
            lines.append("[Hindsight Recall Hits]")
            for idx, hit in enumerate(hits, 1):
                tag_str = ", ".join(hit.tags) if hit.tags else hit.memory_type
                lines.append(f"{idx}. ({hit.bank_id} | {tag_str}) {hit.text}")
        return "\n\n".join(lines)

    def _compile_graph(self):
        builder = StateGraph(GraphState)

        async def ingest_event(state: GraphState) -> GraphState:
            service = infer_service_name(state["raw_input"], state.get("service"))
            return {
                "service": service,
                "start_time": time.perf_counter(),
                "retained_events": [],
            }

        async def recall_service_and_org(state: GraphState) -> GraphState:
            service = state["service"]
            query = f"{state.get('mode', 'incident')} {service}: {state['raw_input'][:500]}"
            hits, banks, warning = await self.memory.recall_dual_bank(
                service=service,
                query=query,
                limit_per_bank=5,
            )
            return {
                "recall_hits": [h.model_dump() for h in hits],
                "banks_queried": banks,
                "memory_warning": warning,
            }

        async def reflect_on_risk(state: GraphState) -> GraphState:
            service = state["service"]
            mode = state.get("mode", "incident")
            query = (
                f"For {service} in {mode} mode, what root causes, failed fixes to avoid, "
                f"and verified remediations apply to:\n{state['raw_input'][:500]}"
            )
            svc_ref, org_ref = await self.memory.reflect_dual_bank(
                service=service,
                query=query,
                context=f"mode={mode}, service={service}",
            )
            return {
                "reflect_service": svc_ref,
                "reflect_org": org_ref,
            }

        async def gemini_diagnose(state: GraphState) -> GraphState:
            hits = [RecallHit.model_validate(h) for h in state.get("recall_hits", [])]
            diag = await self._call_gemini_resilient(
                mode=state.get("mode", "incident"),
                service=state["service"],
                raw_input=state["raw_input"],
                hits=hits,
                reflect_service=state.get("reflect_service", ""),
                reflect_org=state.get("reflect_org", ""),
            )
            return {"diagnosis": diag.model_dump()}

        async def hitl_gate(state: GraphState) -> GraphState:
            diag = IncidentDiagnosis.model_validate(state["diagnosis"])
            if diag.requires_human_approval:
                reason = (
                    f"Approval gate triggered ({diag.risk_level.upper()} risk, "
                    f"confidence={diag.confidence:.2f}). Route to SRE / Band AI Desktop room."
                )
            else:
                reason = None
            return {"hitl_reason": reason}

        async def retain_decision(state: GraphState) -> GraphState:
            retained: list[str] = []
            if state.get("auto_retain", False):
                diag = IncidentDiagnosis.model_validate(state["diagnosis"])
                note = (
                    f"Analyzed {state.get('mode', 'incident')} for {state['service']}: "
                    f"{diag.summary} Root cause: {diag.root_cause}"
                )
                retained = await self.memory.retain(
                    service=state["service"],
                    content=note,
                    context=f"{state.get('mode', 'incident')}-analysis",
                    tags=[state.get("mode", "incident"), f"risk:{diag.risk_level}"],
                    promote_to_org=False,
                )

            hits = [RecallHit.model_validate(h) for h in state.get("recall_hits", [])]
            trace = self.memory.timed_trace(
                start_time=state.get("start_time", time.perf_counter()),
                banks_queried=state.get("banks_queried", []),
                recall_hits=hits,
                reflect_service_summary=state.get("reflect_service", ""),
                reflect_org_summary=state.get("reflect_org", ""),
                retained_events=retained,
                warning=state.get("memory_warning"),
            )
            return {
                "retained_events": retained,
                "memory_trace": trace.model_dump(),
            }

        builder.add_node("ingest_event", ingest_event)
        builder.add_node("recall_service_and_org", recall_service_and_org)
        builder.add_node("reflect_on_risk", reflect_on_risk)
        builder.add_node("gemini_diagnose", gemini_diagnose)
        builder.add_node("hitl_gate", hitl_gate)
        builder.add_node("retain_decision", retain_decision)

        builder.add_edge(START, "ingest_event")
        builder.add_edge("ingest_event", "recall_service_and_org")
        builder.add_edge("recall_service_and_org", "reflect_on_risk")
        builder.add_edge("reflect_on_risk", "gemini_diagnose")
        builder.add_edge("gemini_diagnose", "hitl_gate")
        builder.add_edge("hitl_gate", "retain_decision")
        builder.add_edge("retain_decision", END)

        return builder.compile(checkpointer=self._checkpointer)

    async def run_with_memory(
        self,
        *,
        raw_input: str,
        mode: Literal["incident", "predeploy"] = "incident",
        service: Optional[str] = None,
        auto_retain: bool = False,
        thread_id: str = "default-session",
    ) -> dict[str, Any]:
        """Run full LangGraph + Hindsight pipeline."""
        final_state = await self._graph.ainvoke(
            {
                "mode": mode,
                "service": service or "",
                "raw_input": raw_input,
                "auto_retain": auto_retain,
            },
            config={"configurable": {"thread_id": thread_id}},
        )
        return {
            "service": final_state["service"],
            "mode": mode,
            "diagnosis": final_state["diagnosis"],
            "hitl_reason": final_state.get("hitl_reason"),
            "memory_trace": final_state["memory_trace"],
        }

    async def run_stateless_baseline(
        self,
        *,
        raw_input: str,
        mode: Literal["incident", "predeploy"] = "incident",
        service: Optional[str] = None,
    ) -> dict[str, Any]:
        """Run Gemini without Hindsight memory for side-by-side judge comparison."""
        resolved_service = infer_service_name(raw_input, service)
        diag = await self._call_gemini_resilient(
            mode=mode,
            service=resolved_service,
            raw_input=raw_input,
            hits=[],
            reflect_service="",
            reflect_org="",
        )
        return {
            "service": resolved_service,
            "mode": mode,
            "diagnosis": diag.model_dump(),
        }

    async def record_override(
        self,
        *,
        service: str,
        bad_action: str,
        correct_fix: str,
        author: str = "oncall-sre",
    ) -> dict[str, Any]:
        """Persist human SRE rejection/override into Hindsight so future runs block bad_action."""
        lesson = (
            f"SRE Override by {author} ({service}): DO NOT execute `{bad_action}` — "
            f"rejected as harmful/ineffective. VERIFIED FIX: {correct_fix}"
        )
        retained = await self.memory.retain(
            service=service,
            content=lesson,
            context="sre-override",
            tags=["override", "negative-constraint", "failed-fix", "verified-fix"],
            metadata={"author": author},
            promote_to_org=True,
        )
        return {
            "service": service,
            "lesson": lesson,
            "retained_events": retained,
            "backend_mode": self.memory.backend_mode,
        }
