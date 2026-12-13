import json
from datetime import UTC, datetime
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.runnables import RunnableLambda

from src.agent.analysis import aggregate_analysis, analyse_batch, prepare_analysis
from src.agent.state import initialize_state
from src.analysis.aggregate import aggregate_market
from src.analysis.batches import prepare_batch_inputs
from src.analysis.normalize import prepare_posting
from src.config import Settings
from src.schemas.common import RunStatus
from src.schemas.hiring import HiringRequest
from src.schemas.postings import (
    BatchAnalysis,
    BatchStatus,
    NormalizedPosting,
    PostingObservation,
)

NOW = datetime(2026, 12, 12, 12, tzinfo=UTC)
REQUEST = HiringRequest(role="Data Analyst", location="Austin", country_code="us")


def posting(key, **fields):
    return prepare_posting(
        NormalizedPosting.model_validate(
            {
                "evidence_id": str(key),
                "provider": "synthetic",
                "title": "Data Analyst",
                "company": "Synthetic Co",
                "description": "SQL and Postgres. JavaScript preferred.",
                "posted_at": "2026-12-11T12:00:00Z",
                "retrieved_at": NOW,
                "query_id": "synthetic",
                **fields,
            }
        )
    )


def response(batch_id, observations, status=BatchStatus.COMPLETE):
    return BatchAnalysis(
        batch_id=batch_id,
        status=status,
        analysed_ids=[item.evidence_id for item in observations],
        observations=observations,
    )


def observation(key, relevant=True, **fields):
    return PostingObservation(
        evidence_id=str(key), relevant=relevant, reason="Synthetic review", **fields
    )


def state_with(postings):
    state = initialize_state("Data Analyst in Austin")
    state.update(
        request=REQUEST.model_dump(mode="json"),
        status=RunStatus.COLLECTION_READY.value,
        postings=[item.model_dump(mode="json") for item in postings],
        relevant_posting_ids=[item.evidence_id for item in postings],
    )
    return state


def test_201_ads_are_split_and_accounted_for_across_sequential_batch_calls():
    items = [posting(key) for key in range(201)]
    settings = Settings(batch_size=25)
    state = state_with(items)
    state.update(prepare_analysis(state, settings=settings))
    batches = state["batches"]
    assert len(batches) > 8
    assert sum(len(batch["posting_ids"]) for batch in batches) == 201
    assert all(
        len(batch["posting_ids"]) <= 25
        and batch["estimated_tokens"] <= settings.batch_token_budget
        for batch in batches
    )
    model = Mock()
    model_inputs = []

    def review(prompt):
        content = prompt.to_messages()[-1].content
        batch_id = content.splitlines()[0].removeprefix("Batch ")
        ids = [
            row["evidence_id"]
            for row in json.loads(content.split("Postings JSON: ", 1)[1])
        ]
        model_inputs.extend(ids)
        return response(
            batch_id, [observation(key, required_skills=["SQL"]) for key in ids]
        )

    model.with_structured_output.return_value = RunnableLambda(review)
    for _ in batches:
        update = analyse_batch(state, model=model, settings=settings)
        state["batch_results"].extend(update.pop("batch_results"))
        state.update(update)
    final = aggregate_analysis(state, now=lambda: NOW, settings=settings)
    assert len(model_inputs) == len(set(model_inputs)) == 201
    assert final["status"] == RunStatus.ANALYSIS_READY
    assert final["analysis_coverage"]["reviewed"]["count"] == 201
    assert final["metrics"]["skills"]["top_skills"][0]["count"] == 201


def test_token_estimate_splits_before_count_limit_and_records_clipped_inputs():
    postings = [
        posting("long", description="科研 📊" * 6000),
        posting("small"),
        posting("small"),
    ]
    batches = prepare_batch_inputs(postings, REQUEST, batch_size=25, budget=3000)
    assert [batch["posting_ids"] for batch in batches] == [["long"], ["small"]]
    assert batches[0]["truncated_ids"] == ["long"]
    assert 0 < batches[0]["description_limits"]["long"] < len(postings[0].description)
    assert all(batch["estimated_tokens"] <= 3000 for batch in batches)


def test_over_budget_identifier_is_accounted_for_without_a_provider_call():
    state = state_with([posting("x" * 4000)])
    settings = Settings(batch_token_budget=3000)
    state.update(prepare_analysis(state, settings=settings))
    model = Mock()
    result = analyse_batch(state, model=model, settings=settings)
    model.with_structured_output.assert_not_called()
    assert result["batch_results"][0]["status"] == "failed"
    assert result["errors"] == [{"stage": "analyse_batch", "kind": "input_budget"}]


@pytest.mark.parametrize(
    "issue", ["unknown_id", "duplicate_id", "wrong_batch", "false_complete"]
)
def test_invalid_batch_output_is_retried_and_unsupported_claims_are_removed(issue):
    state = state_with([posting("1"), posting("2")])
    settings = Settings()
    state.update(prepare_analysis(state, settings=settings))
    good = response(
        "batch-0001",
        [
            observation(
                "1",
                required_skills=["SQL", "Java"],
                preferred_skills=["JavaScript", "Python"],
                salary_evidence={"salary_min": 70_000, "currency": "USD"},
            ),
            observation("2"),
        ],
    )
    bad = good.model_dump(mode="json")
    if issue == "unknown_id":
        bad["analysed_ids"][0] = bad["observations"][0]["evidence_id"] = "unseen"
    elif issue == "duplicate_id":
        bad["analysed_ids"][1] = bad["observations"][1]["evidence_id"] = "1"
    elif issue == "wrong_batch":
        bad["batch_id"] = "unexpected"
    else:
        bad["analysed_ids"].pop()
        bad["observations"].pop()
    model = Mock()
    runnable = model.with_structured_output.return_value
    runnable.invoke.side_effect = [bad, good]

    result = analyse_batch(state, model=model, settings=settings)

    assert result["errors"] == []
    first = result["batch_results"][0]["observations"][0]
    assert first["required_skills"] == ["SQL"]
    assert first["preferred_skills"] == ["JavaScript"]
    assert first["salary_evidence"] is None
    assert runnable.invoke.call_count == 2
    retry_prompt = runnable.invoke.call_args.args[0].to_messages()[0].content
    assert "The previous reply was invalid." in retry_prompt


def test_provider_failure_records_failed_batch_and_retains_screened_ads():
    state = state_with([posting("1"), posting("2")])
    settings = Settings(batch_size=1, min_relevant_postings=2)
    state.update(prepare_analysis(state, settings=settings))
    model = Mock()
    model.with_structured_output.return_value.invoke.side_effect = [
        httpx.ReadTimeout("private provider detail"),
        response("batch-0002", [observation("2")]),
    ]
    for _ in state["batches"]:
        update = analyse_batch(state, model=model, settings=settings)
        state["batch_results"].extend(update.pop("batch_results"))
        state.update(update)
    final = aggregate_analysis(state, now=lambda: NOW, settings=settings)
    assert final["status"] == RunStatus.PARTIAL
    assert final["analysis_coverage"]["failed_batches"] == ["batch-0001"]
    assert final["analysis_coverage"]["screened_only"]["evidence_ids"] == ["1"]
    assert final["metrics"]["demand"]["relevant"]["count"] == 2
    assert final["metrics"]["skills"]["analysed"]["evidence_ids"] == ["2"]
    assert state["errors"] == [{"stage": "analyse_batch", "kind": "transient"}]


def test_global_percentiles_use_individual_midpoints_and_separate_currencies():
    usd = [
        posting(key, description=f"Salary: USD {amount} annually")
        for key, amount in enumerate([10, 20, 30, 100])
    ]
    usd.append(posting("range", description="Salary: USD 900–1100 annually"))
    eur = posting("eur", description="Salary: EUR 9000 annually")
    predicted = posting("prediction", salary_min=2000, salary_is_predicted=True)
    open_pay = posting("open", description="Salary: from USD 300 annually")
    batches = [
        response("first", [observation(0), observation(1)]),
        response("second", [observation(2), observation(3)]),
        response("third", [observation("range")]),
    ]
    metrics, _ = aggregate_market([*usd, eur, predicted, open_pay], batches, as_of=NOW)
    pay = metrics.compensation
    assert (pay.distribution.q1, pay.distribution.median, pay.distribution.q3) == (
        20,
        30,
        100,
    )
    assert pay.distribution.currency == "USD"
    assert pay.disclosure_share_pct == 7 / 8 * 100
    assert pay.usable.count == 5
    metrics, _ = aggregate_market(
        [*usd, eur], batches, as_of=NOW, requested_currency="EUR"
    )
    assert (
        metrics.compensation.distribution.q1
        == metrics.compensation.distribution.q3
        == 9000
    )
    assert metrics.compensation.usable.evidence_ids == ["eur"]
    metrics, _ = aggregate_market(usd, batches, as_of=NOW, requested_currency="INR")
    assert metrics.compensation.distribution is None


def test_metric_coverage_deduplicates_skills_and_excludes_rejected_records():
    items = [
        posting("1"),
        posting("2", company="  synthetic CO ", posted_at="2026-11-21T12:00:00Z"),
        posting("3", company=None, posted_at=None, description=None),
        posting("4", company="Rejected company", posted_at="2026-12-18T12:00:00Z"),
    ]
    batch = response(
        "first",
        [
            observation(
                "1",
                required_skills=["Postgres", "SQL"],
                preferred_skills=["PostgreSQL"],
            ),
            observation("2", required_skills=["SQL"]),
            observation("4", relevant=False),
        ],
        status=BatchStatus.PARTIAL,
    )
    metrics, coverage = aggregate_market(items, [batch, batch], as_of=NOW)
    assert metrics.demand.relevant.evidence_ids == ["1", "2", "3"]
    assert [row.count for row in metrics.demand.recency] == [1, 2]
    assert metrics.demand.unknown_posted_dates == metrics.demand.unknown_employers == 1
    assert metrics.demand.top_employers[0].count == 2
    assert [(row.name, row.count) for row in metrics.skills.top_skills] == [
        ("SQL", 2),
        ("PostgreSQL", 1),
    ]
    assert coverage.reviewed.count == 3 and coverage.reviewed_relevant.count == 2
    assert coverage.screened_only.evidence_ids == ["3"]
    assert coverage.partial_batches == ["first"]
    assert coverage.rejected.evidence_ids == ["4"]


def test_zero_candidates_produce_empty_counts_and_no_pay_distribution():
    metrics, coverage = aggregate_market([], [], as_of=NOW)
    assert coverage.eligible.count == metrics.demand.relevant.count == 0
    assert (
        metrics.compensation.distribution is None
        and metrics.compensation.disclosure_share_pct is None
    )
