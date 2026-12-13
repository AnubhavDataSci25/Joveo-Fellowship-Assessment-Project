"""Opt-in run against configured free-tier accounts and permitted excerpts."""

import os

import httpx
import pytest

from src.agent.graph import build_graph
from src.agent.state import initialize_state
from src.config import ConfigurationError, load_settings
from src.schemas.brief import MarketBrief
from src.schemas.common import RunStatus
from src.services.adzuna import AdzunaClient
from src.services.llm import create_chat_model


@pytest.mark.skipif(
    os.getenv("TALENT_SCOUT_LIVE_TESTS") != "1", reason="live provider calls are opt-in"
)
def test_small_live_brief():
    settings = load_settings().model_copy(
        update={
            "target_postings": 4,
            "min_relevant_postings": 1,
            "max_search_retries": 0,
            "max_run_http_calls": 2,
            "max_run_model_calls": 8,
        }
    )
    provider = "google" if settings.google_api_key.get_secret_value() else "groq"
    try:
        settings.require_credentials("adzuna")
        model = create_chat_model(settings, provider)
    except ConfigurationError:
        pytest.skip("configured Adzuna and model credentials are required")
    state = initialize_state("Data Analyst in Austin, Texas, United States")
    with httpx.Client() as http:
        graph = build_graph(
            settings,
            model,
            jobs_client=AdzunaClient(settings, http),
            brief=True,
            provider=provider,
        )
        result = graph.invoke(
            state, config={"configurable": {"thread_id": state["run_id"]}}, version="v2"
        )
    assert not result.interrupts, (
        "The specific role and location should go straight to planning"
    )
    assert result.value["status"] in (RunStatus.COMPLETE, RunStatus.PARTIAL), (
        result.value["errors"]
    )
    brief = MarketBrief.model_validate(result.value["brief"])
    assert any(query["error"] is None for query in result.value["search_queries"])
    assert all(source.evidence_id.startswith("adzuna:us:") for source in brief.sources)
