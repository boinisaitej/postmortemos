"""Band AI Desktop (https://www.band.ai) LangGraph runner for PostMortemOS."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Optional

from band import Agent
from band.adapters import LangGraphAdapter, LangGraphAdapterConfig
from langchain_core.tools import BaseTool, tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver

from src.config import Settings, get_settings
from src.graph import PostMortemAgent

logger = logging.getLogger(__name__)

SRE_ROOM_PROMPT = (
    "You are PostMortemOS, a self-learning SRE Incident Commander & Pre-Deploy Risk Agent "
    "operating inside a Band AI room. Always use your triage_incident or check_predeploy_risk "
    "tools before proposing fixes, explicitly highlight any blocked historical anti-patterns, and "
    "call record_sre_override whenever an engineer corrects or rejects a suggested action."
)


def build_band_tools(postmortem_agent: PostMortemAgent) -> list[BaseTool]:
    """Build LangChain tools exposing PostMortemOS workflows + Hindsight memory inside Band rooms."""

    @tool
    async def triage_incident(error_log: str, service: str = "") -> str:
        """Triage a production incident log using LangGraph + Hindsight dual-bank memory."""
        result = await postmortem_agent.run_with_memory(
            raw_input=error_log,
            mode="incident",
            service=service or None,
            auto_retain=True,
            thread_id=f"band-incident-{service or 'auto'}",
        )
        return json.dumps(result["diagnosis"], indent=2)

    @tool
    async def check_predeploy_risk(pr_diff: str, service: str = "") -> str:
        """Evaluate a pull request diff or deploy manifest against past outages using Hindsight reflect."""
        result = await postmortem_agent.run_with_memory(
            raw_input=pr_diff,
            mode="predeploy",
            service=service or None,
            auto_retain=False,
            thread_id=f"band-predeploy-{service or 'auto'}",
        )
        return json.dumps(result["diagnosis"], indent=2)

    @tool
    async def record_sre_override(
        service: str,
        rejected_action: str,
        verified_fix: str,
        author: str = "band-room-sre",
    ) -> str:
        """Retain an engineer override/negative constraint in Hindsight so it is never repeated."""
        res = await postmortem_agent.record_override(
            service=service,
            bad_action=rejected_action,
            correct_fix=verified_fix,
            author=author,
        )
        return json.dumps(res, indent=2)

    tools: list[BaseTool] = [triage_incident, check_predeploy_risk, record_sre_override]
    tools.extend(postmortem_agent.memory.create_band_tools("checkout-api"))
    return tools


def create_band_adapter(
    postmortem_agent: Optional[PostMortemAgent] = None,
    settings: Optional[Settings] = None,
    *,
    llm: Optional[Any] = None,
) -> LangGraphAdapter:
    """Create the Band LangGraphAdapter wired to Gemini, Hindsight, and PostMortemOS tools."""
    resolved_settings = settings or get_settings()
    resolved_agent = postmortem_agent or PostMortemAgent(settings=resolved_settings)

    if llm is None:
        if not resolved_settings.has_gemini:
            raise RuntimeError(
                "GEMINI_API_KEY is required to run the Band AI LangGraph adapter."
            )
        llm = ChatGoogleGenerativeAI(
            model=resolved_settings.gemini_model,
            google_api_key=resolved_settings.gemini_api_key,
            temperature=0.1,
            max_retries=2,
        )

    tools = build_band_tools(resolved_agent)
    config = LangGraphAdapterConfig(custom_section=SRE_ROOM_PROMPT)
    return LangGraphAdapter(
        config=config,
        llm=llm,
        additional_tools=tools,
        checkpointer=InMemorySaver(),
    )


async def run_band_agent() -> None:
    """Connect PostMortemOS to Band AI Desktop via BAND_AGENT_ID/BAND_API_KEY or agent_config.yaml."""
    settings = get_settings()
    adapter = create_band_adapter(settings=settings)
    config_file = Path("agent_config.yaml")

    if settings.has_band_credentials:
        agent = Agent.create(
            adapter=adapter,
            agent_id=settings.band_agent_id or "",
            api_key=settings.band_api_key or "",
            ws_url=settings.band_ws_url,
            rest_url=settings.band_rest_url,
        )
    elif config_file.exists():
        agent = Agent.from_config(
            "postmortemos_agent",
            adapter=adapter,
            config_path=config_file,
        )
    else:
        raise RuntimeError(
            "Band AI credentials missing. Set BAND_AGENT_ID and BAND_API_KEY in .env "
            "or copy agent_config.yaml.example to agent_config.yaml."
        )

    logger.info("Connecting PostMortemOS LangGraph agent to Band AI room...")
    await agent.run()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_band_agent())
