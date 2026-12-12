"""Console entry point for the search-planning milestone."""

import argparse
import json
import sys

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from src.agent.graph import MissingClarificationError, build_graph, resume_clarification
from src.agent.state import initialize_state
from src.config import ConfigurationError, load_settings
from src.schemas.common import RunStatus
from src.services.llm import create_chat_model


def run_cli(graph: CompiledStateGraph, raw_request: str) -> int:
    state = initialize_state(raw_request)
    config: RunnableConfig = {"configurable": {"thread_id": state["run_id"]}}
    result = graph.invoke(state, config=config, version="v2")

    while result.interrupts:
        pending = result.interrupts[0]
        clarification = pending.value
        print(f"Clarification round {clarification['round']}")
        for question in clarification["questions"]:
            print(f"- {question}")
        try:
            answer = input("Answer: ")
        except EOFError:
            print("Input ended while clarification was pending.", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("\nClarification cancelled.", file=sys.stderr)
            return 130
        try:
            result = resume_clarification(
                graph, config, interrupt_id=pending.id, answer=answer
            )
        except MissingClarificationError as exc:
            print(exc, file=sys.stderr)
            return 1

    state = result.value
    if state["status"] == RunStatus.PLAN_READY:
        print("Search plan ready")
        print(json.dumps(state["search_plan"], ensure_ascii=False, indent=2))
        return 0

    print("Search planning blocked.", file=sys.stderr)
    for warning in state.get("warnings", []):
        print(warning, file=sys.stderr)
    if state.get("missing_fields"):
        print("Missing details: " + ", ".join(state["missing_fields"]), file=sys.stderr)
    for error in state.get("errors", []):
        print(f"{error['stage']} ({error['kind']})", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "request", help="Hiring request, including role and location if known."
    )
    parser.add_argument("--provider", choices=["google", "groq"], default="google")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
        model = create_chat_model(settings, args.provider)
    except ConfigurationError as exc:
        print(f"Configuration error. {exc}", file=sys.stderr)
        return 2

    return run_cli(build_graph(settings, model), args.request)


if __name__ == "__main__":
    raise SystemExit(main())
