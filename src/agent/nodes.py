"""Intake, clarification and search planning nodes."""

import json

from langchain_core.language_models import BaseChatModel
from langgraph.types import interrupt
from pydantic import ValidationError

from src.agent.state import TalentScoutState
from src.config import Settings
from src.prompts.intake import INTAKE_V1
from src.prompts.search import SEARCH_PLAN_V1
from src.schemas.brief import ClarificationExchange
from src.schemas.common import ErrorKind, RunError, RunStatus
from src.schemas.hiring import (
    HiringDraft,
    HiringRequest,
    IntakeField,
    IntakeResult,
    SearchPlan,
)
from src.services.llm import ModelRun, StructuredCallError, structured_step


def _blocked_model_step(
    state: TalentScoutState, stage: str, kind: ErrorKind
) -> TalentScoutState:
    error = RunError(stage=stage, kind=kind)
    return {
        "status": RunStatus.BLOCKED.value,
        "errors": [*state.get("errors", []), error.model_dump(mode="json")],
    }


def intake(
    state: TalentScoutState, *, model: BaseChatModel, runtime: ModelRun | None = None
) -> TalentScoutState:
    raw_request = state["raw_request"]
    history = state.get("clarification_history", [])
    latest_answer = history[-1]["answer"] if history else None
    if isinstance(latest_answer, str) and not latest_answer.strip():
        # The last reply adds no information. Ask again without another model call.
        return {"status": RunStatus.RUNNING.value}

    if not raw_request.strip() and not history:
        result = IntakeResult(
            request=HiringDraft(),
            missing_fields=list(IntakeField),
            clarification_questions=[
                "What role are you hiring for?",
                "Which location and country should the search cover?",
            ],
        )
    else:
        prompt = INTAKE_V1.invoke(
            {"raw_request": raw_request, "clarification_history": json.dumps(history)}
        )
        try:
            result = structured_step(model, IntakeResult, prompt, runtime=runtime)
        except StructuredCallError as exc:
            return _blocked_model_step(state, "intake", exc.kind)

    request = (
        result.request
        if result.missing_fields
        else HiringRequest.model_validate(result.request.model_dump())
    )
    return {
        "request": request.model_dump(mode="json"),
        "request_clear": not result.missing_fields,
        "missing_fields": [field.value for field in result.missing_fields],
        "clarification_questions": result.clarification_questions,
        "status": RunStatus.RUNNING.value,
    }


def request_clarification(state: TalentScoutState) -> TalentScoutState:
    """Record the waiting status before entering the replayable node."""
    return {"status": RunStatus.AWAITING_INPUT.value}


def clarify(state: TalentScoutState) -> TalentScoutState:
    questions = state["clarification_questions"]
    rounds = state.get("clarification_rounds", 0)
    answer = interrupt(
        {
            "type": "clarification",
            "questions": questions,
            "round": rounds + 1,
        }
    )
    # A resume without a text answer consumes a round, but contributes no evidence.
    exchange = ClarificationExchange(
        questions=questions, answer=answer if isinstance(answer, str) else ""
    )
    return {
        "clarification_history": [
            *state.get("clarification_history", []),
            exchange.model_dump(mode="json"),
        ],
        "clarification_rounds": rounds + 1,
        "status": RunStatus.RUNNING.value,
    }


def clarification_exhausted(state: TalentScoutState) -> TalentScoutState:
    return {
        "status": RunStatus.BLOCKED.value,
        "warnings": [
            *state.get("warnings", []),
            "Clarification limit reached. Start a new request with the missing hiring details.",
        ],
    }


def plan_search(
    state: TalentScoutState,
    *,
    model: BaseChatModel,
    settings: Settings,
    runtime: ModelRun | None = None,
) -> TalentScoutState:
    try:
        request = HiringRequest.model_validate(state.get("request"))
        prompt = SEARCH_PLAN_V1.invoke(
            {
                "request": request.model_dump_json(),
                "target_postings": settings.target_postings,
                "lookback_days": settings.initial_lookback_days,
            }
        )
    except ValidationError:
        return _blocked_model_step(state, "plan_search", ErrorKind.INVALID_OUTPUT)

    # Retain every request constraint and the configured retrieval budget.
    fixed_fields = request.model_dump(exclude={"role"})
    expected_lookback = (
        settings.initial_lookback_days if request.date_range is None else None
    )

    def validate(plan: SearchPlan) -> SearchPlan:
        if (
            plan.model_dump(include=set(fixed_fields)) != fixed_fields
            or plan.lookback_days != expected_lookback
            or plan.target_postings != settings.target_postings
            or request.role.casefold()
            not in {title.casefold() for title in plan.title_variants}
        ):
            raise StructuredCallError(ErrorKind.INVALID_OUTPUT)
        return plan

    try:
        plan = structured_step(
            model, SearchPlan, prompt, runtime=runtime, validate=validate
        )
    except StructuredCallError as exc:
        return _blocked_model_step(state, "plan_search", exc.kind)

    return {
        "search_plan": plan.model_dump(mode="json"),
        "status": RunStatus.PLAN_READY.value,
    }
