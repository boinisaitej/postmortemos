"""Realistic historical incident dataset and 1-click demo presets."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from src.memory import MemoryManager


class SeedIncident(BaseModel):
    """Single historical incident, PR post-mortem, or SRE override to retain."""

    stage: int
    service: str
    timestamp: str
    context: str
    tags: list[str]
    content: str
    promote_to_org: bool = True


class DemoPreset(BaseModel):
    """1-click live demo scenario for judges and engineers."""

    id: str
    title: str
    mode: Literal["incident", "predeploy"]
    service: str
    summary: str
    payload: str


DEMO_PRESETS: list[DemoPreset] = [
    DemoPreset(
        id="checkout-incident",
        title="Incident: checkout-api P2024 & ECONNRESET Surge",
        mode="incident",
        service="checkout-api",
        summary="Production checkout latency > 8s with Prisma pool timeouts immediately after deploy v2.14.3.",
        payload=(
            "ALERT [SEV-1] service=checkout-api env=prod-ap-south-1 release=v2.14.3\n"
            "2026-12-17T19:42:11Z ERROR PrismaClientKnownRequestError P2024: Timed out fetching a new connection from the connection pool (connection_limit=45, pool_timeout=10s)\n"
            "2026-12-17T19:42:14Z ERROR upstream pgbouncer-02: ECONNRESET client checkout-api-7f9b8c-xk29q waiting_clients=142\n"
            "Recent deploy diff: bumped PRISMA_POOL_MAX from 15 to 45 for flash-sale checkout workers; kubectl get pods shows 12/12 Running, CPU 38%, Mem 61%."
        ),
    ),
    DemoPreset(
        id="predeploy-pr-risk",
        title="Pre-Deploy PR #847: Config Bump in checkout-api",
        mode="predeploy",
        service="checkout-api",
        summary="PR #847 increases container replicas and DB connection pool size ahead of weekend sale.",
        payload=(
            "PR #847 (author: @arjun-sre) target=main service=checkout-api\n"
            "--- a/deploy/k8s/checkout-api-env.yaml\n"
            "+++ b/deploy/k8s/checkout-api-env.yaml\n"
            "- replicas: 8\n"
            "+ replicas: 16\n"
            "- PRISMA_POOL_MAX: \"15\"\n"
            "+ PRISMA_POOL_MAX: \"40\"\n"
            "- PGBOUNCER_DEFAULT_POOL_SIZE: \"25\"  # unchanged\n"
            "Commit note: 'Scale checkout pods & DB connections for Friday 8PM peak.'"
        ),
    ),
    DemoPreset(
        id="llm-gateway-outage",
        title="Incident: llm-gateway Tool Schema 502 Spike",
        mode="incident",
        service="llm-gateway",
        summary="Agent orchestrator returning 502s due to malformed function-call JSON and retry storms.",
        payload=(
            "ALERT [SEV-2] service=llm-gateway env=prod-ap-south-1 release=v1.9.0\n"
            "2026-12-17T19:51:03Z ERROR ToolInvocationError: Gemini function_call 'dispatch_refund' missing required field 'currency' (got null); fallback raised KeyError\n"
            "2026-12-17T19:51:09Z WARN RetryStorm: 429 RESOURCE_EXHAUSTED on gemini-2.5-flash after unjittered 5x immediate retries across 18 workers."
        ),
    ),
]


SEED_INCIDENTS: list[SeedIncident] = [
    # --- Stage 1: Minimal baseline (before useful lessons exist) ---
    SeedIncident(
        stage=1,
        service="checkout-api",
        timestamp="2026-11-12T10:15:00Z",
        context="baseline-log",
        tags=["baseline", "telemetry"],
        promote_to_org=False,
        content=(
            "2026-11-12 checkout-api healthcheck baseline: normal latency p95=110ms, "
            "PRISMA_POOL_MAX=15, pgbouncer default_pool_size=25 across 8 replicas."
        ),
    ),
    # --- Stage 5: Learned service incidents + critical human SRE overrides ---
    SeedIncident(
        stage=2,
        service="checkout-api",
        timestamp="2026-11-18T14:20:00Z",
        context="incident-postmortem",
        tags=["incident", "prisma", "failed-fix", "override", "negative-constraint"],
        content=(
            "INC-104 (checkout-api, 2026-11-18): P2024 pool timeout + ECONNRESET on pgbouncer-02 during sale surge. "
            "FAILED FIX: On-call ran `kubectl rollout restart deployment/checkout-api`. Restarting pods caused a "
            "thundering herd of cold Prisma connections, pinning pgbouncer waiting_clients > 200 and extending outage by 18 minutes. "
            "OVERRIDE RULE: DO NOT restart checkout-api pods when CPU < 70% and pgbouncer waiting_clients > 50."
        ),
    ),
    SeedIncident(
        stage=3,
        service="checkout-api",
        timestamp="2026-11-22T18:05:00Z",
        context="verified-remediation",
        tags=["verified-fix", "pgbouncer", "prisma"],
        content=(
            "INC-109 (checkout-api, 2026-11-22): Resolved P2024 + ECONNRESET in 90 seconds. "
            "Root cause: PRISMA_POOL_MAX * replicas exceeded pgbouncer default_pool_size. "
            "VERIFIED FIX: 1) Revert PRISMA_POOL_MAX to 12-15 per pod, 2) Run `PAUSE checkout_db; RELOAD;` on pgbouncer or raise "
            "pgbouncer reserve_pool_size=15, 3) Drain stale sockets without killing healthy pods."
        ),
    ),
    SeedIncident(
        stage=4,
        service="checkout-api",
        timestamp="2026-11-27T20:10:00Z",
        context="sre-override",
        tags=["override", "negative-constraint", "k8s"],
        content=(
            "SRE Override by @priya-staff-sre (2026-11-27): Never auto-scale replicas above 12 for checkout-api "
            "unless PGBOUNCER_DEFAULT_POOL_SIZE >= replicas * PRISMA_POOL_MAX * 0.8, otherwise extra pods starve DB connections."
        ),
    ),
    SeedIncident(
        stage=5,
        service="checkout-api",
        timestamp="2026-12-01T11:30:00Z",
        context="postmortem-review",
        tags=["postmortem", "redis", "cache-stampede"],
        content=(
            "INC-114 (checkout-api, 2026-12-01): Redis flash-sale key expiry triggered 502 spike. "
            "VERIFIED FIX: Enable request coalescing (singleflight) and jittered TTL +/- 20% instead of flushing Redis."
        ),
    ),
    # --- Stage 20: Full cross-service engineering wisdom & predictive pre-deploy traps ---
    SeedIncident(
        stage=6,
        service="payment-webhook",
        timestamp="2026-12-02T09:40:00Z",
        context="incident-postmortem",
        tags=["incident", "razorpay", "idempotency", "failed-fix"],
        content=(
            "INC-118 (payment-webhook, 2026-12-02): Duplicate ledger writes after Razorpay webhook timeout (>5s). "
            "FAILED FIX: Increasing Gunicorn timeout alone caused duplicate charges. "
            "VERIFIED FIX: Persist `event_id` idempotency key in Redis with SETNX before enqueueing async Celery job."
        ),
    ),
    SeedIncident(
        stage=7,
        service="payment-webhook",
        timestamp="2026-12-03T16:15:00Z",
        context="verified-remediation",
        tags=["verified-fix", "dlq", "webhook"],
        content=(
            "INC-121 (payment-webhook, 2026-12-03): HMAC verification failures after key rotation. "
            "VERIFIED FIX: Support dual active webhook secrets (`PRIMARY_SECRET`, `SECONDARY_SECRET`) for 48h during rotation."
        ),
    ),
    SeedIncident(
        stage=8,
        service="llm-gateway",
        timestamp="2026-12-04T13:00:00Z",
        context="incident-postmortem",
        tags=["incident", "gemini", "tool-calling", "override", "negative-constraint"],
        content=(
            "INC-124 (llm-gateway, 2026-12-04): Gemini structured tool call `dispatch_refund` emitted null `currency`, causing 502s. "
            "FAILED FIX: Blind immediate retries (5x without backoff) triggered 429 RESOURCE_EXHAUSTED across all workers. "
            "OVERRIDE RULE: DO NOT use unjittered retry loops on LLM 429 or schema errors; validate with Pydantic and route to deterministic fallback."
        ),
    ),
    SeedIncident(
        stage=9,
        service="llm-gateway",
        timestamp="2026-12-05T17:45:00Z",
        context="verified-remediation",
        tags=["verified-fix", "gemini", "structured-output"],
        content=(
            "INC-127 (llm-gateway, 2026-12-05): Resolved Gemini function-calling schema failures by adding strict Pydantic validator, "
            "exponential backoff with full jitter on 429s, and automatic model downgrade fallback (`gemini-2.5-flash` -> JSON mode)."
        ),
    ),
    SeedIncident(
        stage=10,
        service="auth-service",
        timestamp="2026-12-06T08:12:00Z",
        context="incident-postmortem",
        tags=["incident", "jwt", "jwks"],
        content=(
            "INC-130 (auth-service, 2026-12-06): 401 spike after OAuth provider rotated JWKS kid. "
            "VERIFIED FIX: Refresh JWKS cache on unknown `kid` miss with 30s singleflight lock instead of static 24h TTL."
        ),
    ),
    SeedIncident(
        stage=11,
        service="checkout-api",
        timestamp="2026-12-07T19:50:00Z",
        context="pr-postmortem",
        tags=["predeploy", "prisma", "pgbouncer", "negative-constraint"],
        content=(
            "PR-792 Incident Link (checkout-api, 2026-12-07): Merging `PRISMA_POOL_MAX=35` without raising `pgbouncer` "
            "`default_pool_size` broke Thursday evening checkout within 4 minutes of deploy. Block any PR altering pool size without pgbouncer parity."
        ),
    ),
    SeedIncident(
        stage=12,
        service="checkout-api",
        timestamp="2026-12-08T12:25:00Z",
        context="verified-remediation",
        tags=["verified-fix", "migration", "lock-timeout"],
        content=(
            "INC-133 (checkout-api, 2026-12-08): Postgres `ACCESS EXCLUSIVE` lock during Prisma `ADD COLUMN DEFAULT` stalled orders. "
            "VERIFIED FIX: Enforce `SET lock_timeout = '2s'` in migration runner and backfill nullable columns in batches."
        ),
    ),
    SeedIncident(
        stage=13,
        service="payment-webhook",
        timestamp="2026-12-09T15:10:00Z",
        context="sre-override",
        tags=["override", "negative-constraint", "postgres"],
        content=(
            "SRE Override (payment-webhook, 2026-12-09): NEVER run `DELETE FROM webhook_events` without `LIMIT` during peak hours; "
            "table bloat caused autovacuum wraparound freeze. Archive via partition drop only."
        ),
    ),
    SeedIncident(
        stage=14,
        service="llm-gateway",
        timestamp="2026-12-10T21:00:00Z",
        context="verified-remediation",
        tags=["verified-fix", "context-window", "truncation"],
        content=(
            "INC-139 (llm-gateway, 2026-12-10): Oversized log payloads (>250k tokens) caused silent latency spikes. "
            "VERIFIED FIX: Deduplicate stack frames and cap log payload before LLM invocation; offload raw history to Hindsight `recall`."
        ),
    ),
    SeedIncident(
        stage=15,
        service="auth-service",
        timestamp="2026-12-11T10:30:00Z",
        context="failed-fix",
        tags=["failed-fix", "negative-constraint", "redis"],
        content=(
            "INC-142 (auth-service, 2026-12-11): Flushed session Redis cluster during token latency alert—logged out 48,000 active users. "
            "OVERRIDE RULE: NEVER flush Redis session store for latency; inspect slow `KEYS *` commands first."
        ),
    ),
    SeedIncident(
        stage=16,
        service="checkout-api",
        timestamp="2026-12-12T19:18:00Z",
        context="incident-postmortem",
        tags=["incident", "k8s", "hpa", "pgbouncer"],
        content=(
            "INC-145 (checkout-api, 2026-12-12): HorizontalPodAutoscaler scaled replicas from 8 -> 18 during sale; "
            "aggregate DB connections hit 18 * 20 = 360 against pgbouncer max_client_conn=250. "
            "VERIFIED FIX: Cap HPA maxReplicas at 12 until pgbouncer pool_size and max_client_conn are scaled proportionally."
        ),
    ),
    SeedIncident(
        stage=17,
        service="payment-webhook",
        timestamp="2026-12-13T11:45:00Z",
        context="verified-remediation",
        tags=["verified-fix", "circuit-breaker"],
        content=(
            "INC-148 (payment-webhook, 2026-12-13): Downstream bank UPI gateway degradation cascaded into worker exhaustion. "
            "VERIFIED FIX: Open circuit breaker at 30% 5xx rate over 20s and queue retries into SQS/DLQ."
        ),
    ),
    SeedIncident(
        stage=18,
        service="llm-gateway",
        timestamp="2026-12-14T16:50:00Z",
        context="pr-postmortem",
        tags=["predeploy", "gemini", "schema"],
        content=(
            "PR-819 Lesson (llm-gateway, 2026-12-14): Changing Pydantic tool schemas without updating system prompt examples "
            "increased Gemini `ValidationError` rate from 0.2% to 14%. Add schema contract test before deploy."
        ),
    ),
    SeedIncident(
        stage=19,
        service="checkout-api",
        timestamp="2026-12-15T18:30:00Z",
        context="sre-override",
        tags=["override", "negative-constraint", "dns"],
        content=(
            "INC-152 (checkout-api, 2026-12-15): Transient `ECONNRESET` paired with `P2024` during peak hours is 90% pool saturation, "
            "NOT a pod crash. Always inspect `pgbouncer SHOW POOLS` before touching Kubernetes deployments."
        ),
    ),
    SeedIncident(
        stage=20,
        service="checkout-api",
        timestamp="2026-12-16T20:05:00Z",
        context="org-playbook",
        tags=["playbook", "predeploy", "pgbouncer", "prisma"],
        content=(
            "Golden Rule (checkout-api & all DB-backed services, 2026-12-16): Before approving any PR modifying `replicas` or "
            "`PRISMA_POOL_MAX`, verify `replicas * PRISMA_POOL_MAX <= pgbouncer default_pool_size * 2` and `max_client_conn` headroom."
        ),
    ),
]


async def seed_stage(memory: MemoryManager, stage: int = 20, *, clear_mirror: bool = True) -> dict[str, Any]:
    """Seed historical incidents up to stage (1, 5, or 20) into Hindsight."""
    clamped = max(1, min(stage, len(SEED_INCIDENTS)))
    if clear_mirror:
        memory.clear_mirror()

    selected = [item for item in SEED_INCIDENTS if item.stage <= clamped]
    retained_count = 0
    errors: list[str] = []

    for item in selected:
        try:
            await memory.retain(
                service=item.service,
                content=item.content,
                context=item.context,
                tags=item.tags,
                timestamp=item.timestamp,
                metadata={"seed_stage": str(item.stage)},
                promote_to_org=item.promote_to_org,
            )
            retained_count += 1
        except Exception as exc:
            errors.append(f"stage-{item.stage}: {exc}")

    return {
        "stage": clamped,
        "seeded_records": retained_count,
        "backend_mode": memory.backend_mode,
        "errors": errors,
    }
