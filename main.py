"""Console entry point for talent market search and evidence analysis."""

import argparse
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import httpx
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph

from src.agent.graph import MissingClarificationError, build_graph, resume_clarification
from src.agent.state import initialize_state
from src.config import ConfigurationError, load_settings
from src.schemas.brief import MarketBrief, RunInteraction
from src.schemas.common import RunStatus
from src.services.adzuna import AdzunaClient
from src.services.budget import event_logging
from src.services.llm import configured_chat_models, create_chat_model
from src.utils.export import export_brief
from src.utils.messages import ERROR_ACTIONS


def run_cli(
    graph: CompiledStateGraph,
    raw_request: str,
    *,
    output_dir: Path | None = None,
    record_interaction: bool = False,
) -> int:
    if record_interaction and output_dir is None:
        raise ValueError("Recording the interaction requires an output directory.")
    started_at, started = datetime.now(UTC), perf_counter()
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

    if payload := state.get("brief"):
        print(state["markdown"], end="")
        if output_dir is not None:
            try:
                brief = MarketBrief.model_validate(payload)
                interaction = (
                    RunInteraction(
                        run_id=brief.run_id,
                        original_request=raw_request,
                        status=state["status"],
                        started_at=started_at,
                        finished_at=datetime.now(UTC),
                        elapsed_seconds=perf_counter() - started,
                        questions_and_answers=brief.run_notes.questions_and_answers,
                    )
                    if record_interaction
                    else None
                )
                files = export_brief(brief, output_dir, interaction=interaction)
            except (OSError, ValueError) as exc:
                print(f"Brief export failed. {exc}", file=sys.stderr)
                return 1
            for file in files:
                print(f"Saved {file}", file=sys.stderr)
        return 0

    if (coverage := state.get("analysis_coverage")) is not None:
        print(
            "Analysis complete"
            if state["status"] == RunStatus.ANALYSIS_READY
            else "Analysis partial"
        )
        metrics = state["metrics"]
        print(
            f"Reviewed: {coverage['reviewed']['count']} of {coverage['eligible']['count']} | "
            f"Retained: {metrics['demand']['relevant']['count']} | "
            f"Skills analysed: {metrics['skills']['analysed']['count']}"
        )
        if distribution := metrics["compensation"]["distribution"]:
            print(
                f"Annual pay ({distribution['currency']}): "
                f"Q1 {distribution['q1']:,.2f} | Median {distribution['median']:,.2f} | "
                f"Q3 {distribution['q3']:,.2f}"
            )
        if skills := metrics["skills"]["top_skills"][:5]:
            print(
                "Top skills: "
                + ", ".join(f"{skill['name']} ({skill['count']})" for skill in skills)
            )
    elif state["status"] == RunStatus.COLLECTION_READY:
        print("Collection complete")
    elif state["status"] == RunStatus.PARTIAL:
        print("Collection partial")
    else:
        print("Run blocked.", file=sys.stderr)
    if (counts := state.get("collection_counts")) is not None:
        print(
            f"Fetched: {counts['fetched']} | Unique: {counts['unique']} | Relevant: {counts['relevant']}"
        )
    for warning in state.get("warnings", []):
        print(warning, file=sys.stderr)
    if state.get("missing_fields"):
        print("Missing details: " + ", ".join(state["missing_fields"]), file=sys.stderr)
    for error in state.get("errors", []):
        action = ERROR_ACTIONS.get(error["kind"], "")
        print(f"{error['stage']} ({error['kind']}) {action}".rstrip(), file=sys.stderr)
    return 1 if state["status"] == RunStatus.BLOCKED else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "request", help="Hiring request, including role and location if known."
    )
    parser.add_argument("--provider", choices=["google", "groq"], default="google")
    parser.add_argument(
        "--log-events",
        action="store_true",
        help="Emit sanitized JSON events to stderr.",
    )
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument(
        "--plan-only", action="store_true", help="Stop after the validated search plan."
    )
    stages.add_argument(
        "--analyse",
        action="store_true",
        help="Send permitted excerpts to the model and calculate metrics.",
    )
    stages.add_argument(
        "--brief",
        action="store_true",
        help="Analyse permitted excerpts and generate the full market brief.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Save brief.json and brief.md under this directory.",
    )
    parser.add_argument(
        "--record-interaction",
        action="store_true",
        help="Include the original request, clarification transcript and run timing in the brief bundle.",
    )
    args = parser.parse_args(argv)
    if args.output_dir is not None and not args.brief:
        parser.error("--output-dir requires --brief")
    if args.record_interaction and args.output_dir is None:
        parser.error("--record-interaction requires --brief and --output-dir")

    try:
        settings = load_settings()
        provider, model, fallback = configured_chat_models(
            settings, args.provider, create=create_chat_model
        )
        if not args.plan_only:
            settings.require_credentials("adzuna")
    except ConfigurationError as exc:
        print(f"Configuration error. {exc}", file=sys.stderr)
        return 2

    with event_logging(args.log_events):
        if args.plan_only:
            return run_cli(
                build_graph(
                    settings, model, provider=provider, fallback_model=fallback
                ),
                args.request,
            )
        with httpx.Client() as http:
            jobs = AdzunaClient(settings, http)
            return run_cli(
                build_graph(
                    settings,
                    model,
                    jobs_client=jobs,
                    analyse=args.analyse,
                    brief=args.brief,
                    provider=provider,
                    fallback_model=fallback,
                ),
                args.request,
                output_dir=args.output_dir,
                record_interaction=args.record_interaction,
            )


if __name__ == "__main__":
    raise SystemExit(main())
