"""FastAPI server and interactive demo API for PostMortemOS."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.config import Settings, get_settings
from src.graph import PostMortemAgent
from src.memory import MemoryManager
from src.seed import DEMO_PRESETS, seed_stage

STATIC_DIR = Path(__file__).resolve().parent / "static"


class SeedRequest(BaseModel):
    stage: int = Field(default=20, ge=1, le=20)
    clear_mirror: bool = True


class AnalyzeRequest(BaseModel):
    raw_input: str = Field(min_length=5)
    mode: Literal["incident", "predeploy"] = "incident"
    service: Optional[str] = None
    compare_stateless: bool = True
    auto_retain: bool = False
    thread_id: str = "demo-session"


class OverrideRequest(BaseModel):
    service: str = Field(min_length=1)
    bad_action: str = Field(min_length=2)
    correct_fix: str = Field(min_length=2)
    author: str = "oncall-sre"


def create_app(
    *,
    settings: Optional[Settings] = None,
    memory: Optional[MemoryManager] = None,
    agent: Optional[PostMortemAgent] = None,
) -> FastAPI:
    """Create configured FastAPI application."""
    resolved_settings = settings or get_settings()
    resolved_memory = memory or MemoryManager(resolved_settings)
    resolved_agent = agent or PostMortemAgent(memory=resolved_memory, settings=resolved_settings)

    app = FastAPI(
        title="PostMortemOS",
        description="Self-Learning SRE Incident Commander & Pre-Deploy Risk Agent powered by LangGraph, Gemini, Hindsight, and Band AI.",
        version="0.1.0",
    )
    app.state.settings = resolved_settings
    app.state.memory = resolved_memory
    app.state.agent = resolved_agent

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> HTMLResponse:
        index_path = STATIC_DIR / "index.html"
        if not index_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI not found.")
        return HTMLResponse(index_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "gemini_configured": resolved_settings.has_gemini,
            "gemini_model": resolved_settings.gemini_model,
            "hindsight_mode": resolved_memory.backend_mode,
            "hindsight_url": resolved_settings.hindsight_api_url,
            "band_configured": resolved_settings.has_band_credentials,
        }

    @app.get("/api/presets")
    async def presets() -> dict[str, Any]:
        return {"presets": [p.model_dump() for p in DEMO_PRESETS]}

    @app.post("/api/seed")
    async def seed(req: SeedRequest) -> dict[str, Any]:
        try:
            return await seed_stage(
                resolved_memory,
                stage=req.stage,
                clear_mirror=req.clear_mirror,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/analyze")
    async def analyze(req: AnalyzeRequest) -> dict[str, Any]:
        with_memory = await resolved_agent.run_with_memory(
            raw_input=req.raw_input,
            mode=req.mode,
            service=req.service,
            auto_retain=req.auto_retain,
            thread_id=req.thread_id,
        )
        stateless = (
            await resolved_agent.run_stateless_baseline(
                raw_input=req.raw_input,
                mode=req.mode,
                service=req.service,
            )
            if req.compare_stateless
            else None
        )
        return {
            "with_memory": with_memory,
            "stateless": stateless,
        }

    @app.post("/api/override")
    async def override(req: OverrideRequest) -> dict[str, Any]:
        try:
            return await resolved_agent.record_override(
                service=req.service,
                bad_action=req.bad_action,
                correct_fix=req.correct_fix,
                author=req.author,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/memories/{service}")
    async def inspect_memories(service: str) -> dict[str, Any]:
        if resolved_memory.backend_mode == "offline_mirror":
            return {
                "backend_mode": resolved_memory.backend_mode,
                "banks": resolved_memory.inspect_mirror(service),
            }
        hits, banks, warning = await resolved_memory.recall_dual_bank(
            service=service,
            query=f"all incidents overrides and verified fixes for {service}",
            limit_per_bank=10,
        )
        return {
            "backend_mode": resolved_memory.backend_mode,
            "banks_queried": banks,
            "hits": [h.model_dump() for h in hits],
            "warning": warning,
        }

    return app


app = create_app()
