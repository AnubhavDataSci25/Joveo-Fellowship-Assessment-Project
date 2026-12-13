"""Shared validation primitives for persisted and model-facing contracts."""

from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
CountryCode = Annotated[
    str,
    StringConstraints(strip_whitespace=True, to_lower=True, pattern=r"^[a-zA-Z]{2}$"),
]
Currency = Annotated[
    str,
    StringConstraints(strip_whitespace=True, to_upper=True, pattern=r"^[a-zA-Z]{3}$"),
]
Count = Annotated[int, Field(strict=True, ge=0)]
PositiveCount = Annotated[int, Field(strict=True, gt=0)]
Amount = Annotated[float, Field(strict=True, ge=0, allow_inf_nan=False)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)


class RunStatus(StrEnum):
    RUNNING = "running"
    AWAITING_INPUT = "awaiting_input"
    PLAN_READY = "plan_ready"
    COLLECTION_READY = "collection_ready"
    ANALYSIS_READY = "analysis_ready"
    COMPLETE = "complete"
    PARTIAL = "partial"
    BLOCKED = "blocked"


class ErrorKind(StrEnum):
    CONFIGURATION = "configuration"
    INVALID_OUTPUT = "invalid_output"
    PROVIDER = "provider"
    INPUT_BUDGET = "input_budget"
    RUN_BUDGET = "run_budget"
    RATE_LIMIT = "rate_limit"
    AUTHENTICATION = "authentication"
    TRANSIENT = "transient"


class RunError(Contract):
    """Machine-readable error suitable for checkpointing."""

    stage: Text
    kind: ErrorKind


class SalaryPeriod(StrEnum):
    HOURLY = "hourly"
    WEEKLY = "weekly"
    MONTHLY = "monthly"
    ANNUAL = "annual"


def unique_ids(ids: list[str]) -> set[str]:
    distinct = set(ids)
    if len(distinct) != len(ids):
        raise ValueError("evidence IDs must be unique")
    return distinct
