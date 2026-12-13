"""Checkpoint-friendly state and reducers for the scout graph."""

from itertools import chain
from typing import Annotated, Required
from uuid import uuid4

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import JsonValue
from typing_extensions import TypedDict

from src.schemas.common import RunStatus

JsonRecord = dict[str, JsonValue]


class PostingRecord(TypedDict, extra_items=JsonValue):
    evidence_id: str


class BatchResultRecord(TypedDict, extra_items=JsonValue):
    batch_id: str


class BatchInput(TypedDict):
    batch_id: str
    posting_ids: list[str]
    description_limits: dict[str, int]
    truncated_ids: list[str]
    estimated_tokens: int
    over_budget: bool


def merge_postings(
    current: list[PostingRecord], incoming: list[PostingRecord]
) -> list[PostingRecord]:
    """Upsert by stable evidence ID, keeping the first position for each ID."""
    return list(
        {record["evidence_id"]: record for record in chain(current, incoming)}.values()
    )


def merge_batch_results(
    current: list[BatchResultRecord], incoming: list[BatchResultRecord]
) -> list[BatchResultRecord]:
    """Upsert by batch ID so retries can replace the prior result."""
    return list(
        {record["batch_id"]: record for record in chain(current, incoming)}.values()
    )


class TalentScoutState(TypedDict, total=False):
    """Contract models are validated at boundaries and dumped in JSON mode."""

    run_id: Required[str]
    raw_request: Required[str]
    request: JsonRecord | None
    missing_fields: list[str]
    clarification_questions: list[str]
    clarification_history: list[JsonRecord]
    clarification_rounds: int
    request_clear: bool
    search_plan: JsonRecord | None
    plan_approved: bool
    search_attempt: int
    search_history: list[JsonRecord]
    search_queries: list[JsonRecord]
    search_action: str
    collection_counts: JsonRecord | None
    duplicates_removed: int
    pay_cohorts: dict[str, list[str]]
    messages: Annotated[list[AnyMessage], add_messages]
    tool_call_count: int
    postings: Annotated[list[PostingRecord], merge_postings]
    relevant_posting_ids: list[str]
    batches: list[BatchInput]
    batch_index: int
    batch_results: Annotated[list[BatchResultRecord], merge_batch_results]
    metrics: JsonRecord | None
    analysis_coverage: JsonRecord | None
    analysis_as_of: str | None
    warnings: list[str]
    assumptions: list[str]
    errors: list[JsonRecord]
    run_budget: JsonRecord
    brief: JsonRecord | None
    markdown: str | None
    status: str


def initialize_state(
    raw_request: str, *, run_id: str | None = None
) -> TalentScoutState:
    """Allocate fresh state for a run; the graph thread ID is invocation config."""
    if run_id is not None and not run_id.strip():
        raise ValueError("run ID must be nonempty")
    return TalentScoutState(
        run_id=run_id if run_id is not None else uuid4().hex,
        raw_request=raw_request,
        request=None,
        missing_fields=[],
        clarification_questions=[],
        clarification_history=[],
        clarification_rounds=0,
        request_clear=False,
        search_plan=None,
        plan_approved=False,
        search_attempt=0,
        search_history=[],
        search_queries=[],
        search_action="",
        collection_counts=None,
        duplicates_removed=0,
        pay_cohorts={},
        messages=[],
        tool_call_count=0,
        postings=[],
        relevant_posting_ids=[],
        batches=[],
        batch_index=0,
        batch_results=[],
        metrics=None,
        analysis_coverage=None,
        analysis_as_of=None,
        warnings=[],
        assumptions=[],
        errors=[],
        run_budget={},
        brief=None,
        markdown=None,
        status=RunStatus.RUNNING.value,
    )
