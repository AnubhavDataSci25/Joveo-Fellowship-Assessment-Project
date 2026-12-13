"""Explicit graph for search planning and evidence collection."""

from functools import partial

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, GraphOutput

from src.agent.analysis import (
    aggregate_analysis,
    analyse_batch,
    prepare_analysis,
    route_batch_progress,
)
from src.agent.nodes import (
    approve_plan,
    clarification_exhausted,
    clarify,
    intake,
    plan_search,
    request_clarification,
)
from src.agent.report import synthesize_brief
from src.agent.routing import route_after_intake
from src.agent.search import (
    assess_postings,
    broaden_search,
    execute_jobs_tool,
    finish_collection,
    route_after_assessment,
    route_selected_tool,
    select_jobs_tool,
    start_search,
)
from src.agent.state import TalentScoutState
from src.config import Settings
from src.schemas.common import RunStatus
from src.schemas.search import MAX_PAGE_SIZE
from src.services.adzuna import AdzunaClient
from src.services.budget import RunBudget
from src.services.llm import ModelProvider, ModelRun
from src.tools.jobs import create_search_jobs_tool


class MissingClarificationError(ValueError):
    """The supplied thread has no matching pending clarification."""


def build_graph(
    settings: Settings,
    model: BaseChatModel,
    *,
    checkpointer: InMemorySaver | None = None,
    jobs_client: AdzunaClient | None = None,
    analyse: bool = False,
    brief: bool = False,
    provider: ModelProvider | None = None,
    fallback_model: tuple[ModelProvider, BaseChatModel] | None = None,
    review_plan: bool = False,
) -> CompiledStateGraph:
    """Compile a graph whose dependencies are held outside checkpointed state."""
    analyse = analyse or brief
    names = {"google": settings.primary_model, "groq": settings.fallback_model}
    models = [(provider or "model", names.get(provider), model)]
    if fallback_model and fallback_model[0] != provider:
        fallback_provider, secondary = fallback_model
        models.append((fallback_provider, names[fallback_provider], secondary))

    def budget_for(state: TalentScoutState) -> RunBudget:
        return RunBudget(settings, state.get("run_budget", {}), state["run_id"])

    def model_node(node, **kwargs):
        def invoke(state: TalentScoutState) -> TalentScoutState:
            budget = budget_for(state)
            runtime = ModelRun(budget, node.__name__, models)
            update = node(state, model=model, runtime=runtime, **kwargs)
            return {**update, "run_budget": budget.snapshot()}

        return invoke

    graph = StateGraph(TalentScoutState)
    graph.add_node("intake", model_node(intake))
    graph.add_node("request_clarification", request_clarification)
    graph.add_node("clarify", clarify)
    graph.add_node("clarification_exhausted", clarification_exhausted)
    graph.add_node("plan_search", model_node(plan_search, settings=settings))

    graph.add_edge(START, "intake")
    graph.add_conditional_edges(
        "intake",
        partial(
            route_after_intake,
            max_clarification_rounds=settings.max_clarification_rounds,
        ),
        {
            "plan_search": "plan_search",
            "request_clarification": "request_clarification",
            "clarification_exhausted": "clarification_exhausted",
            "stop": END,
        },
    )
    graph.add_edge("request_clarification", "clarify")
    graph.add_edge("clarify", "intake")
    graph.add_edge("clarification_exhausted", END)
    if jobs_client is None:
        graph.add_edge("plan_search", END)
    else:
        jobs_tool = create_search_jobs_tool(jobs_client)

        def execute(state: TalentScoutState) -> TalentScoutState:
            budget = budget_for(state)
            update = execute_jobs_tool(
                state, jobs_tool=create_search_jobs_tool(jobs_client, budget=budget)
            )
            return {**update, "run_budget": budget.snapshot()}

        graph.add_node("start_search", partial(start_search, now=jobs_client.now))
        graph.add_node(
            "select_jobs_tool",
            model_node(select_jobs_tool, settings=settings, jobs_tool=jobs_tool),
        )
        graph.add_node("execute_jobs_tool", execute)
        graph.add_node("assess_postings", assess_postings)
        graph.add_node("broaden_search", partial(broaden_search, settings=settings))
        graph.add_node(
            "finish_collection", partial(finish_collection, settings=settings)
        )
        graph.add_conditional_edges(
            "plan_search",
            lambda state: state["status"] == RunStatus.PLAN_READY,
            {True: "approve_plan" if review_plan else "start_search", False: END},
        )
        if review_plan:
            graph.add_node("approve_plan", approve_plan)
            graph.add_conditional_edges(
                "approve_plan",
                lambda state: state["plan_approved"],
                {True: "start_search", False: END},
            )
        graph.add_conditional_edges(
            "start_search",
            lambda state: state["status"] == RunStatus.RUNNING,
            {True: "select_jobs_tool", False: END},
        )
        graph.add_conditional_edges("select_jobs_tool", route_selected_tool)
        graph.add_edge("execute_jobs_tool", "assess_postings")
        graph.add_conditional_edges(
            "assess_postings",
            partial(route_after_assessment, settings=settings),
            ["select_jobs_tool", "broaden_search", "finish_collection"],
        )
        graph.add_edge("broaden_search", "select_jobs_tool")
        if analyse:
            graph.add_node(
                "prepare_analysis", partial(prepare_analysis, settings=settings)
            )
            graph.add_node(
                "analyse_batch", model_node(analyse_batch, settings=settings)
            )
            graph.add_node(
                "aggregate_analysis",
                partial(aggregate_analysis, now=jobs_client.now, settings=settings),
            )
            graph.add_conditional_edges(
                "finish_collection",
                lambda state: state["status"] != RunStatus.BLOCKED,
                {True: "prepare_analysis", False: END},
            )
            graph.add_conditional_edges("prepare_analysis", route_batch_progress)
            graph.add_conditional_edges("analyse_batch", route_batch_progress)
            if brief:
                graph.add_node(
                    "synthesize_brief",
                    model_node(
                        synthesize_brief,
                        settings=settings,
                        provider=provider,
                    ),
                )
                graph.add_edge("aggregate_analysis", "synthesize_brief")
                graph.add_edge("synthesize_brief", END)
            else:
                graph.add_edge("aggregate_analysis", END)
        else:
            graph.add_edge("finish_collection", END)

    compiled = graph.compile(
        checkpointer=checkpointer if checkpointer is not None else InMemorySaver()
    )
    # The graph has three nodes per tool call, plus routing and finish nodes.
    max_calls = (1 + settings.max_search_retries) * settings.max_tool_calls_per_search
    max_batches = max_calls * MAX_PAGE_SIZE if analyse else 0
    return compiled.with_config(
        {"recursion_limit": max(25, 3 * max_calls + max_batches + 20)}
    )


def resume_clarification(
    graph: CompiledStateGraph,
    config: RunnableConfig,
    *,
    interrupt_id: str,
    answer: str,
) -> GraphOutput[TalentScoutState]:
    """Resume only the exact interrupt pending on this thread."""
    return resume_pending(
        graph,
        config,
        interrupt_id=interrupt_id,
        kind="clarification",
        response=answer,
    )


def resume_pending(
    graph: CompiledStateGraph,
    config: RunnableConfig,
    *,
    interrupt_id: str,
    kind: str,
    response: str | dict,
) -> GraphOutput[TalentScoutState]:
    if all(
        pending.id != interrupt_id or pending.value.get("type") != kind
        for pending in graph.get_state(config).interrupts
    ):
        raise MissingClarificationError(
            "No matching clarification or plan review is pending in this thread. Start a new request."
        )
    return graph.invoke(
        Command(resume={interrupt_id: response}), config=config, version="v2"
    )
