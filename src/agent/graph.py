"""Explicit graph for the search-planning milestone."""

from functools import partial

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, GraphOutput

from src.agent.nodes import (
    clarification_exhausted,
    clarify,
    intake,
    plan_search,
    request_clarification,
)
from src.agent.routing import route_after_intake
from src.agent.state import TalentScoutState
from src.config import Settings


class MissingClarificationError(ValueError):
    """The supplied thread has no matching pending clarification."""


def build_graph(
    settings: Settings,
    model: BaseChatModel,
    *,
    checkpointer: InMemorySaver | None = None,
) -> CompiledStateGraph:
    """Compile a graph whose dependencies are held outside checkpointed state."""
    graph = StateGraph(TalentScoutState)
    graph.add_node("intake", partial(intake, model=model))
    graph.add_node("request_clarification", request_clarification)
    graph.add_node("clarify", clarify)
    graph.add_node("clarification_exhausted", clarification_exhausted)
    graph.add_node("plan_search", partial(plan_search, model=model, settings=settings))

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
    graph.add_edge("plan_search", END)
    return graph.compile(
        checkpointer=checkpointer if checkpointer is not None else InMemorySaver()
    )


def resume_clarification(
    graph: CompiledStateGraph,
    config: RunnableConfig,
    *,
    interrupt_id: str,
    answer: str,
) -> GraphOutput[TalentScoutState]:
    """Resume only the exact interrupt pending on this thread."""
    if all(
        pending.id != interrupt_id for pending in graph.get_state(config).interrupts
    ):
        raise MissingClarificationError(
            "No matching clarification is pending in this thread. Start a new request."
        )
    return graph.invoke(
        Command(resume={interrupt_id: answer}), config=config, version="v2"
    )
