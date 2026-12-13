"""Server-side lifecycle for one Streamlit run."""

from dataclasses import dataclass

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import GraphOutput

from src.agent.graph import build_graph, resume_pending
from src.agent.state import TalentScoutState, initialize_state
from src.config import Settings
from src.services.adzuna import AdzunaClient
from src.services.llm import ModelProvider, configured_chat_models


@dataclass
class BrowserRun:
    graph: CompiledStateGraph
    config: RunnableConfig
    result: GraphOutput[TalentScoutState]
    client: httpx.Client | None = None

    def close(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None

    def resume(self, *, interrupt_id: str, kind: str, response: str | dict) -> None:
        self.result = resume_pending(
            self.graph,
            self.config,
            interrupt_id=interrupt_id,
            kind=kind,
            response=response,
        )
        if not self.result.interrupts:
            self.close()


def begin_run(
    graph: CompiledStateGraph, request: str, *, client: httpx.Client | None = None
) -> BrowserRun:
    state = initialize_state(request)
    config: RunnableConfig = {"configurable": {"thread_id": state["run_id"]}}
    run = BrowserRun(
        graph, config, graph.invoke(state, config=config, version="v2"), client
    )
    if not run.result.interrupts:
        run.close()
    return run


def start_browser_run(
    settings: Settings, provider: ModelProvider, request: str, *, review_plan: bool
) -> BrowserRun:
    provider, model, fallback = configured_chat_models(settings, provider)
    settings.require_credentials("adzuna")
    client = httpx.Client()
    try:
        graph = build_graph(
            settings,
            model,
            jobs_client=AdzunaClient(settings, client),
            brief=True,
            provider=provider,
            fallback_model=fallback,
            review_plan=review_plan or settings.enable_plan_approval,
        )
        return begin_run(graph, request, client=client)
    except BaseException:
        client.close()
        raise
