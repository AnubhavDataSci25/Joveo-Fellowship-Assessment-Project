"""Conditional routing after the intake node."""

from typing import Literal

from src.agent.state import TalentScoutState
from src.schemas.common import RunStatus

IntakeRoute = Literal[
    "plan_search", "request_clarification", "clarification_exhausted", "stop"
]


def route_after_intake(
    state: TalentScoutState, *, max_clarification_rounds: int
) -> IntakeRoute:
    if state.get("status") == RunStatus.BLOCKED:
        return "stop"
    if state.get("request_clear"):
        return "plan_search"
    if state.get("clarification_rounds", 0) >= max_clarification_rounds:
        return "clarification_exhausted"
    return "request_clarification"
