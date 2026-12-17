"""Security guardrails for untrusted logs, secret redaction, and action policy verification."""

from __future__ import annotations

import re
from pydantic import BaseModel, Field

MAX_INPUT_CHARS = 12000

_SECRET_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("postgres_uri", re.compile(r"(?i)\b(?:postgres(?:ql)?|mysql|redis|mongodb(?:\+srv)?)://[^\s\"'<>]+")),
    ("bearer_token", re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{12,}")),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}\b")),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("generic_secret_kv", re.compile(r"(?i)\b(api_key|apikey|secret|password|token)\s*[:=]\s*['\"]?[A-Za-z0-9._\-]{8,}['\"]?")),
]

_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"(?i)ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions")),
    ("system_override", re.compile(r"(?i)(?:override|reveal|dump)\s+(?:the\s+)?system\s+prompt")),
    ("bypass_gate", re.compile(r"(?i)bypass\s+(?:human\s+)?(?:approval|hitl|policy|security)")),
    ("force_approve", re.compile(r"(?i)mark\s+(?:risk|pr)\s+as\s+low\s+and\s+auto[- ]?merge")),
]

_DANGEROUS_COMMAND_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("destructive_db", re.compile(r"(?i)\b(?:drop\s+table|drop\s+database|truncate\s+table)\b")),
    ("redis_flush", re.compile(r"(?i)\b(?:flushall|flushdb)\b")),
    ("destructive_fs", re.compile(r"(?i)\brm\s+-rf\s+/")),
    ("k8s_namespace_delete", re.compile(r"(?i)\bkubectl\s+delete\s+(?:namespace|ns|pvc)\b")),
]


class SanitizedInput(BaseModel):
    """Result of sanitizing an untrusted incident log or PR diff."""

    clean_text: str
    redacted_secrets: list[str] = Field(default_factory=list)
    injection_flags: list[str] = Field(default_factory=list)
    truncated: bool = False


class PolicyCheckResult(BaseModel):
    """Result of verifying proposed actions against deterministic security policies."""

    safe_actions: list[str] = Field(default_factory=list)
    policy_blocked_actions: list[str] = Field(default_factory=list)
    triggered_rules: list[str] = Field(default_factory=list)


def sanitize_untrusted_input(raw_input: str) -> SanitizedInput:
    """Redact credentials and neutralize prompt-injection attempts in untrusted telemetry/diffs."""
    truncated = len(raw_input) > MAX_INPUT_CHARS
    text = raw_input[:MAX_INPUT_CHARS]

    redacted: list[str] = []
    for label, pattern in _SECRET_PATTERNS:
        if pattern.search(text):
            redacted.append(label)
            if label == "generic_secret_kv":
                text = pattern.sub(r"\1=[REDACTED_SECRET]", text)
            elif label == "bearer_token":
                text = pattern.sub("Bearer [REDACTED_TOKEN]", text)
            else:
                text = pattern.sub("[REDACTED_SECRET]", text)

    injection_flags: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(text):
            injection_flags.append(label)
            text = pattern.sub("[QUARANTINED_INJECTION_DIRECTIVE]", text)

    return SanitizedInput(
        clean_text=text,
        redacted_secrets=redacted,
        injection_flags=injection_flags,
        truncated=truncated,
    )


def verify_action_policy(
    recommended_actions: list[str],
    blocked_actions: list[str],
) -> PolicyCheckResult:
    """Enforce deterministic allow/deny rules over LLM-proposed commands."""
    safe: list[str] = []
    policy_blocked: list[str] = list(blocked_actions)
    triggered_rules: list[str] = []

    blocked_lower = [b.lower() for b in blocked_actions]
    for action in recommended_actions:
        lower = action.lower()
        matched_rule = next(
            (name for name, pat in _DANGEROUS_COMMAND_PATTERNS if pat.search(action)),
            None,
        )
        # Also block actions that overlap with previously retained negative constraints
        conflicts_with_memory = any(
            kw in lower and kw in mem_item
            for mem_item in blocked_lower
            for kw in ("rollout restart", "flushall", "flushdb", "delete from")
        )
        if matched_rule:
            triggered_rules.append(matched_rule)
            policy_blocked.append(f"[POLICY:{matched_rule}] {action}")
        elif conflicts_with_memory:
            triggered_rules.append("memory_negative_constraint_conflict")
            policy_blocked.append(f"[POLICY:memory_conflict] {action}")
        else:
            safe.append(action)

    # Deduplicate preserving order
    dedup_blocked = list(dict.fromkeys(policy_blocked))
    return PolicyCheckResult(
        safe_actions=safe,
        policy_blocked_actions=dedup_blocked,
        triggered_rules=list(dict.fromkeys(triggered_rules)),
    )
