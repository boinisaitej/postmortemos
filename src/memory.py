"""Dual-bank Hindsight memory manager with LangGraph integration."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from datetime import datetime, timezone
from typing import Any, Literal, Optional

from hindsight_client import Hindsight
from hindsight_langgraph import (
    create_hindsight_tools,
    create_recall_node,
    create_retain_node,
)
from pydantic import BaseModel, Field

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

MemoryBackendMode = Literal["hindsight_live", "offline_mirror", "unconfigured"]


class RecallHit(BaseModel):
    """Normalized memory hit returned to the graph and glass-box UI."""

    bank_id: str
    text: str
    memory_type: str = "experience"
    tags: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    timestamp: Optional[str] = None
    score: Optional[float] = None


class MemoryTrace(BaseModel):
    """Full audit trace of Hindsight retain/recall/reflect calls for one run."""

    backend_mode: MemoryBackendMode
    banks_queried: list[str] = Field(default_factory=list)
    recall_hits: list[RecallHit] = Field(default_factory=list)
    reflect_service_summary: str = ""
    reflect_org_summary: str = ""
    retained_events: list[str] = Field(default_factory=list)
    latency_ms: float = 0.0
    warning: Optional[str] = None


class _MirrorRecord(BaseModel):
    bank_id: str
    content: str
    context: str = "incident"
    timestamp: str
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, str] = Field(default_factory=dict)


class OfflineMemoryMirror:
    """Deterministic in-memory mirror used ONLY when ENABLE_OFFLINE_MIRROR=true or in offline tests."""

    def __init__(self) -> None:
        self._records: dict[str, list[_MirrorRecord]] = {}

    def clear(self) -> None:
        self._records.clear()

    def retain(
        self,
        bank_id: str,
        content: str,
        *,
        context: str = "incident",
        timestamp: Optional[str] = None,
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, str]] = None,
    ) -> _MirrorRecord:
        ts = timestamp or datetime.now(timezone.utc).isoformat()
        rec = _MirrorRecord(
            bank_id=bank_id,
            content=content,
            context=context,
            timestamp=ts,
            tags=list(tags or []),
            metadata=dict(metadata or {}),
        )
        bucket = self._records.setdefault(bank_id, [])
        if not any(existing.content == rec.content for existing in bucket):
            bucket.append(rec)
        return rec

    @staticmethod
    def _tokenize(text: str) -> set[str]:
        return {tok for tok in re.findall(r"[a-zA-Z0-9_:-]{3,}", text.lower())}

    def recall(
        self,
        bank_id: str,
        query: str,
        *,
        limit: int = 8,
        tags: Optional[list[str]] = None,
    ) -> list[RecallHit]:
        records = self._records.get(bank_id, [])
        if not records:
            return []

        q_tokens = self._tokenize(query)
        scored: list[tuple[float, _MirrorRecord]] = []
        for idx, rec in enumerate(records):
            if tags and not set(tags).intersection(rec.tags):
                continue
            r_tokens = self._tokenize(rec.content + " " + " ".join(rec.tags))
            overlap = len(q_tokens & r_tokens)
            recency_boost = (idx + 1) / max(len(records), 1) * 0.25
            override_boost = 1.5 if any(
                tag in rec.tags for tag in ("override", "negative-constraint", "failed-fix")
            ) else 0.0
            score = overlap + recency_boost + override_boost
            if overlap > 0 or override_boost > 0 or not q_tokens:
                scored.append((score, rec))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        hits: list[RecallHit] = []
        for score, rec in scored[:limit]:
            mem_type = "observation" if "override" in rec.tags else "experience"
            hits.append(
                RecallHit(
                    bank_id=bank_id,
                    text=rec.content,
                    memory_type=mem_type,
                    tags=rec.tags,
                    timestamp=rec.timestamp,
                    score=round(min(score / 6.0, 0.99), 2),
                )
            )
        return hits

    def reflect(self, bank_id: str, query: str) -> str:
        hits = self.recall(bank_id, query, limit=6)
        if not hits:
            return "No prior retained history in this memory bank."

        warnings: list[str] = []
        verified_fixes: list[str] = []
        other: list[str] = []
        for hit in hits:
            lower = hit.text.lower()
            if any(k in lower for k in ("do not", "never ", "worsened", "failed", "override")):
                warnings.append(hit.text)
            elif any(k in lower for k in ("verified fix", "resolved", "root cause", "rollback")):
                verified_fixes.append(hit.text)
            else:
                other.append(hit.text)

        sections: list[str] = []
        if warnings:
            sections.append("Blocked / Failed Actions: " + " | ".join(warnings[:2]))
        if verified_fixes:
            sections.append("Proven Remediations: " + " | ".join(verified_fixes[:2]))
        if not sections and other:
            sections.append("Historical Context: " + " | ".join(other[:2]))
        return "\n".join(sections)

    def list_records(self, bank_id: str) -> list[dict[str, Any]]:
        return [r.model_dump() for r in self._records.get(bank_id, [])]


class MemoryManager:
    """Dual-bank Hindsight memory orchestrator for PostMortemOS."""

    def __init__(
        self,
        settings: Optional[Settings] = None,
        *,
        client: Optional[Hindsight] = None,
        force_offline_mirror: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self._mirror = OfflineMemoryMirror()
        self._initialized_banks: set[str] = set()
        self._force_offline = force_offline_mirror
        self._live_error: Optional[str] = None

        if client is not None:
            self._client: Optional[Hindsight] = client
        elif not force_offline_mirror and (
            self.settings.has_hindsight_cloud_key or self.settings.is_local_hindsight
        ):
            self._client = Hindsight(
                base_url=self.settings.hindsight_api_url,
                api_key=self.settings.hindsight_api_key if self.settings.has_hindsight_cloud_key else None,
                timeout=30.0,
            )
        else:
            self._client = None

    @property
    def backend_mode(self) -> MemoryBackendMode:
        if self._client is not None and not self._force_offline and self._live_error is None:
            return "hindsight_live"
        if self._force_offline or self.settings.enable_offline_mirror:
            return "offline_mirror"
        return "unconfigured"

    def service_bank_id(self, service: str) -> str:
        slug = re.sub(r"[^a-z0-9-]+", "-", service.strip().lower()).strip("-") or "general"
        return f"{self.settings.hindsight_bank_prefix}-svc-{slug}"

    def org_bank_id(self) -> str:
        return f"{self.settings.hindsight_bank_prefix}-org-playbooks"

    @property
    def client(self) -> Optional[Hindsight]:
        return self._client

    def create_langgraph_recall_node(self, bank_id: str, output_key: str = "hindsight_node_context"):
        """Return an official hindsight-langgraph recall node for the given bank."""
        if self._client is None:
            return None
        return create_recall_node(
            client=self._client,
            bank_id=bank_id,
            budget="mid",
            max_tokens=2048,
            output_key=output_key,
        )

    def create_langgraph_retain_node(self, bank_id: str, tags: Optional[list[str]] = None):
        """Return an official hindsight-langgraph retain node for the given bank."""
        if self._client is None:
            return None
        return create_retain_node(
            client=self._client,
            bank_id=bank_id,
            tags=tags,
            retain_human=True,
            retain_ai=True,
        )

    def create_band_tools(self, service: str = "general") -> list[Any]:
        """Expose native Hindsight retain/recall/reflect LangChain tools when live client is available."""
        if self._client is None:
            return []
        return create_hindsight_tools(
            client=self._client,
            bank_id=self.service_bank_id(service),
            budget="mid",
            max_tokens=2048,
            recall_include_entities=True,
        )

    async def ensure_bank(self, bank_id: str, *, is_org_playbook: bool = False) -> None:
        """Configure Hindsight extraction and reflection missions once per bank."""
        if bank_id in self._initialized_banks or self.backend_mode != "hindsight_live" or self._client is None:
            return

        retain_mission = (
            "Extract exact microservice names, error codes, PR diff risks, failed fixes that "
            "worsened outages, verified root-cause fixes, and human SRE overrides with timestamps."
        )
        observations_mission = (
            "Synthesize recurring failure patterns, cross-service dependency traps, and explicit "
            "negative constraints (actions engineers warned must NOT be repeated)."
        )
        reflect_mission = (
            "Act as a skeptical principal SRE. Prioritize proven historical remediations and call out "
            "actions that caused secondary outages before suggesting generic restarts."
            if not is_org_playbook
            else "Identify cross-service architectural failure patterns, deployment traps, and repeatable runbooks."
        )
        try:
            await self._client.acreate_bank(
                bank_id=bank_id,
                retain_mission=retain_mission,
                observations_mission=observations_mission,
                reflect_mission=reflect_mission,
                enable_observations=True,
            )
            self._initialized_banks.add(bank_id)
        except Exception as exc:
            logger.warning("Hindsight bank configuration skipped for %s: %s", bank_id, exc)
            self._initialized_banks.add(bank_id)

    async def retain(
        self,
        *,
        service: str,
        content: str,
        context: str = "incident",
        tags: Optional[list[str]] = None,
        metadata: Optional[dict[str, str]] = None,
        timestamp: Optional[str] = None,
        promote_to_org: bool = True,
    ) -> list[str]:
        """Store an incident event, post-mortem, or SRE override in service and org banks."""
        svc_bank = self.service_bank_id(service)
        org_bank = self.org_bank_id()
        target_banks = [svc_bank, org_bank] if promote_to_org else [svc_bank]
        clean_tags = list(dict.fromkeys([*(tags or []), f"service:{service}"]))
        clean_meta = {"service": service, "context": context, **(metadata or {})}

        if self.backend_mode == "unconfigured":
            raise RuntimeError(
                "Hindsight is not configured. Set HINDSIGHT_API_KEY (Cloud) or run local Hindsight on "
                "http://localhost:8888, or set ENABLE_OFFLINE_MIRROR=true for offline testing."
            )

        retained: list[str] = []
        if self.backend_mode == "hindsight_live" and self._client is not None:
            try:
                await asyncio.gather(
                    *(
                        self.ensure_bank(bank, is_org_playbook=(bank == org_bank))
                        for bank in target_banks
                    )
                )
                await asyncio.gather(
                    *(
                        self._client.aretain(
                            bank_id=bank,
                            content=content,
                            context=context,
                            timestamp=timestamp,
                            tags=clean_tags,
                            metadata=clean_meta,
                        )
                        for bank in target_banks
                    )
                )
                return [f"{bank}: {content[:90]}..." for bank in target_banks]
            except Exception as exc:
                logger.error("Live Hindsight retain failed: %s", exc)
                if not self.settings.enable_offline_mirror:
                    raise
                self._live_error = str(exc)

        for bank in target_banks:
            self._mirror.retain(
                bank_id=bank,
                content=content,
                context=context,
                timestamp=timestamp,
                tags=clean_tags,
                metadata=clean_meta,
            )
            retained.append(f"{bank}: {content[:90]}...")
        return retained

    async def recall_dual_bank(
        self,
        *,
        service: str,
        query: str,
        limit_per_bank: int = 5,
    ) -> tuple[list[RecallHit], list[str], Optional[str]]:
        """Query both the service-specific bank and org-wide playbook bank in parallel."""
        svc_bank = self.service_bank_id(service)
        org_bank = self.org_bank_id()
        banks = [svc_bank, org_bank]

        if self.backend_mode == "unconfigured":
            return [], banks, (
                "Hindsight not configured: set HINDSIGHT_API_KEY or ENABLE_OFFLINE_MIRROR=true."
            )

        if self.backend_mode == "hindsight_live" and self._client is not None:
            try:
                await asyncio.gather(
                    self.ensure_bank(svc_bank, is_org_playbook=False),
                    self.ensure_bank(org_bank, is_org_playbook=True),
                )
                svc_resp, org_resp = await asyncio.gather(
                    self._client.arecall(
                        bank_id=svc_bank,
                        query=query,
                        budget="mid",
                        max_tokens=2048,
                        include_entities=True,
                        trace=True,
                    ),
                    self._client.arecall(
                        bank_id=org_bank,
                        query=query,
                        budget="mid",
                        max_tokens=2048,
                        include_entities=True,
                        trace=True,
                    ),
                )
                hits: list[RecallHit] = []
                for bank, resp in ((svc_bank, svc_resp), (org_bank, org_resp)):
                    for item in (resp.results or [])[:limit_per_bank]:
                        raw_scores = getattr(item, "scores", None)
                        score_val: Optional[float] = None
                        if isinstance(raw_scores, dict) and raw_scores:
                            numeric = [float(v) for v in raw_scores.values() if isinstance(v, (int, float))]
                            if numeric:
                                score_val = round(max(numeric), 3)
                        entities = [
                            str(e.get("name", e) if isinstance(e, dict) else e)
                            for e in (getattr(item, "entities", None) or [])
                        ]
                        hits.append(
                            RecallHit(
                                bank_id=bank,
                                text=item.text,
                                memory_type=str(getattr(item, "type", "experience") or "experience"),
                                tags=list(getattr(item, "tags", None) or []),
                                entities=entities,
                                timestamp=str(getattr(item, "occurred_start", "") or "") or None,
                                score=score_val,
                            )
                        )
                return hits, banks, None
            except Exception as exc:
                logger.error("Live Hindsight recall failed: %s", exc)
                if not self.settings.enable_offline_mirror:
                    return [], banks, f"Hindsight recall error: {exc}"
                self._live_error = str(exc)

        hits = [
            *self._mirror.recall(svc_bank, query, limit=limit_per_bank),
            *self._mirror.recall(org_bank, query, limit=limit_per_bank),
        ]
        warning = (
            f"Live Hindsight unreachable ({self._live_error}); using offline mirror."
            if self._live_error
            else None
        )
        return hits, banks, warning

    async def reflect_dual_bank(
        self,
        *,
        service: str,
        query: str,
        context: Optional[str] = None,
    ) -> tuple[str, str]:
        """Synthesize historical lessons and negative constraints from both banks."""
        svc_bank = self.service_bank_id(service)
        org_bank = self.org_bank_id()

        if self.backend_mode == "unconfigured":
            return "", ""

        if self.backend_mode == "hindsight_live" and self._client is not None:
            try:
                svc_ref, org_ref = await asyncio.gather(
                    self._client.areflect(
                        bank_id=svc_bank,
                        query=query,
                        budget="mid",
                        context=context,
                        include_facts=True,
                    ),
                    self._client.areflect(
                        bank_id=org_bank,
                        query=query,
                        budget="mid",
                        context=context,
                        include_facts=True,
                    ),
                )
                return (svc_ref.text or "").strip(), (org_ref.text or "").strip()
            except Exception as exc:
                logger.error("Live Hindsight reflect failed: %s", exc)
                if not self.settings.enable_offline_mirror:
                    return f"Reflect unavailable: {exc}", ""
                self._live_error = str(exc)

        return (
            self._mirror.reflect(svc_bank, query),
            self._mirror.reflect(org_bank, query),
        )

    def clear_mirror(self) -> None:
        """Reset offline mirror records (used between Stage 1 / 5 / 20 replays in offline mode)."""
        self._mirror.clear()

    def inspect_mirror(self, service: str) -> dict[str, list[dict[str, Any]]]:
        """Return stored mirror entries for quick inspection in offline preview/tests."""
        svc_bank = self.service_bank_id(service)
        org_bank = self.org_bank_id()
        return {
            svc_bank: self._mirror.list_records(svc_bank),
            org_bank: self._mirror.list_records(org_bank),
        }

    def timed_trace(
        self,
        *,
        start_time: float,
        banks_queried: list[str],
        recall_hits: list[RecallHit],
        reflect_service_summary: str,
        reflect_org_summary: str,
        retained_events: list[str],
        warning: Optional[str] = None,
    ) -> MemoryTrace:
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 1)
        return MemoryTrace(
            backend_mode=self.backend_mode,
            banks_queried=banks_queried,
            recall_hits=recall_hits,
            reflect_service_summary=reflect_service_summary,
            reflect_org_summary=reflect_org_summary,
            retained_events=retained_events,
            latency_ms=elapsed_ms,
            warning=warning,
        )
