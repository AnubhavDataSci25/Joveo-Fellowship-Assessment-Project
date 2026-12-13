"""Sequential extraction and aggregation graph nodes."""

import re
from collections.abc import Callable
from datetime import datetime
from typing import Literal

from langchain_core.language_models import BaseChatModel

from src.agent.state import TalentScoutState
from src.analysis.aggregate import aggregate_market
from src.analysis.batches import (
    compact_json,
    posting_payload,
    prepare_batch_inputs,
    request_context,
)
from src.analysis.normalize import comparison_key
from src.config import Settings
from src.prompts.batch_analysis import BATCH_ANALYSIS_V1
from src.schemas.common import ErrorKind, RunError, RunStatus
from src.schemas.hiring import HiringRequest
from src.schemas.postings import (
    BatchAnalysis,
    BatchStatus,
    NormalizedPosting,
    PostingObservation,
)
from src.services.llm import ModelRun, StructuredCallError, structured_step


def _eligible(state: TalentScoutState) -> dict[str, NormalizedPosting]:
    eligible_ids = set(state.get("relevant_posting_ids", []))
    return {
        row["evidence_id"]: NormalizedPosting.model_validate(row)
        for row in state.get("postings", [])
        if row["evidence_id"] in eligible_ids
    }


def prepare_analysis(
    state: TalentScoutState, *, settings: Settings
) -> TalentScoutState:
    return {
        "batch_index": 0,
        "batches": prepare_batch_inputs(
            _eligible(state).values(),
            HiringRequest.model_validate(state["request"]),
            batch_size=settings.batch_size,
            budget=settings.batch_token_budget,
        ),
    }


def route_batch_progress(
    state: TalentScoutState,
) -> Literal["analyse_batch", "aggregate_analysis"]:
    if state["batch_index"] < len(state["batches"]):
        return "analyse_batch"
    return "aggregate_analysis"


def _supported_skills(labels: list[str], excerpt: str) -> list[str]:
    return [
        label
        for label in dict.fromkeys(labels)
        if label.isprintable()
        and re.search(
            rf"(?<![\w+#]){re.escape(comparison_key(label))}(?![\w+#])", excerpt
        )
    ]


def _ground_observation(
    observation: PostingObservation, payload: dict
) -> PostingObservation:
    excerpt = comparison_key(payload["description"])
    salary = observation.salary_evidence
    return observation.model_copy(
        update={
            "required_skills": _supported_skills(observation.required_skills, excerpt),
            "preferred_skills": _supported_skills(
                observation.preferred_skills, excerpt
            ),
            "salary_evidence": salary
            if salary and salary.model_dump(mode="json") == payload["disclosed_pay"]
            else None,
            "normalized_company": payload["company"],
            "normalized_title": payload["title"],
        }
    )


def _validate_batch(
    batch: BatchAnalysis, batch_id: str, payloads: list[dict]
) -> BatchAnalysis:
    ids = [payload["evidence_id"] for payload in payloads]
    reviewed = set(batch.analysed_ids)
    if (
        batch.batch_id != batch_id
        or not reviewed <= set(ids)
        or ((batch.status == BatchStatus.COMPLETE) != (len(reviewed) == len(ids)))
    ):
        raise StructuredCallError(ErrorKind.INVALID_OUTPUT)
    observed = {
        observation.evidence_id: observation for observation in batch.observations
    }
    return BatchAnalysis(
        batch_id=batch_id,
        analysed_ids=[key for key in ids if key in reviewed],
        observations=[
            _ground_observation(observed[payload["evidence_id"]], payload)
            for payload in payloads
            if payload["evidence_id"] in reviewed
        ],
        status=batch.status,
    )


def analyse_batch(
    state: TalentScoutState,
    *,
    model: BaseChatModel,
    settings: Settings,
    runtime: ModelRun | None = None,
) -> TalentScoutState:
    index = state["batch_index"]
    batch = state["batches"][index]
    result = BatchAnalysis(
        batch_id=batch["batch_id"],
        status=BatchStatus.FAILED,
        analysed_ids=[],
        observations=[],
    )
    errors = list(state.get("errors", []))
    failure = ErrorKind.INPUT_BUDGET
    if not batch["over_budget"]:
        wanted = set(batch["posting_ids"])
        postings = {
            row["evidence_id"]: NormalizedPosting.model_validate(row)
            for row in state["postings"]
            if row["evidence_id"] in wanted
        }
        payloads = [
            posting_payload(postings[key], batch["description_limits"].get(key))
            for key in batch["posting_ids"]
        ]
        request = HiringRequest.model_validate(state["request"])
        prompt_values = {
            "batch_id": batch["batch_id"],
            "request": compact_json(request_context(request)),
            "postings": compact_json(payloads),
            "feedback": "",
        }
        failure = ErrorKind.INVALID_OUTPUT
        attempts = 1 if runtime else min(settings.max_llm_attempts, 2)

        def validate(reply: BatchAnalysis) -> BatchAnalysis:
            return _validate_batch(reply, batch["batch_id"], payloads)

        for _ in range(attempts):
            try:
                result = structured_step(
                    model,
                    BatchAnalysis,
                    BATCH_ANALYSIS_V1.invoke(prompt_values),
                    runtime=runtime,
                    validate=validate,
                )
                break
            except StructuredCallError as exc:
                failure = exc.kind
                if failure != ErrorKind.INVALID_OUTPUT:
                    break
                prompt_values["feedback"] = (
                    "The previous reply was invalid. Check the batch ID, exact evidence IDs, "
                    "observation uniqueness, and whether the reported coverage matches."
                )

    if result.status == BatchStatus.FAILED:
        errors.append(
            RunError(stage="analyse_batch", kind=failure).model_dump(mode="json")
        )
    return {
        "batch_index": index + 1,
        "batch_results": [result.model_dump(mode="json")],
        "errors": errors,
    }


def aggregate_analysis(
    state: TalentScoutState, *, now: Callable[[], datetime], settings: Settings
) -> TalentScoutState:
    request = HiringRequest.model_validate(state["request"])
    eligible = _eligible(state)
    batches = state["batches"]
    results = {
        row["batch_id"]: BatchAnalysis.model_validate(row)
        for row in state["batch_results"]
    }
    ordered_results = [results[batch["batch_id"]] for batch in batches]
    excerpt_ids = {
        key
        for batch in batches
        for key in batch["posting_ids"]
        if (eligible[key].description or "")[
            : batch["description_limits"].get(key)
        ].strip()
    }
    as_of = now()
    metrics, coverage = aggregate_market(
        eligible.values(),
        ordered_results,
        as_of=as_of,
        requested_currency=request.currency,
        truncated_ids=(key for batch in batches for key in batch["truncated_ids"]),
        excerpt_ids=excerpt_ids,
    )
    warnings = list(state.get("warnings", []))
    if coverage.failed_batches or coverage.partial_batches:
        warnings.append(
            f"Batch extraction coverage: {len(coverage.failed_batches)} failed, "
            f"{len(coverage.partial_batches)} partial. {coverage.screened_only.count} "
            "posting(s) retained on the collection screen alone."
        )
    if coverage.truncated.count:
        warnings.append(
            f"Clipped prompt input for {coverage.truncated.count} posting(s)."
        )
    below_threshold = metrics.demand.relevant.count < settings.min_relevant_postings
    if below_threshold and coverage.rejected.count:
        warnings.append(
            "Model relevance review reduced the retained sample below the minimum."
        )
    if request.currency and metrics.compensation.distribution is None:
        warnings.append(
            f"No usable annualized pay in requested currency {request.currency}."
        )
    partial = bool(
        state["status"] == RunStatus.PARTIAL
        or below_threshold
        or coverage.failed_batches
        or coverage.partial_batches
        or coverage.truncated.count
    )
    return {
        "metrics": metrics.model_dump(mode="json"),
        "analysis_coverage": coverage.model_dump(mode="json"),
        "analysis_as_of": as_of.isoformat(),
        "status": RunStatus.PARTIAL.value
        if partial
        else RunStatus.ANALYSIS_READY.value,
        "warnings": warnings,
    }
