"""Synthetic fixtures for the Phase 2 contracts."""

import pytest
from pydantic import ValidationError

from src.schemas.brief import MarketBrief, PayDistribution, RunNotes, SalaryBand
from src.schemas.hiring import DateRange, HiringRequest, IntakeResult, SearchPlan
from src.schemas.postings import BatchAnalysis, NormalizedPosting


@pytest.fixture
def brief_payload():
    evidence = {"count": 1, "evidence_ids": ["synthetic-1"]}
    empty = {"count": 0, "evidence_ids": []}
    return {
        "run_id": "synthetic-run",
        "request": {"role": "Data Analyst", "location": "Austin", "country_code": "US"},
        "summary": "The synthetic example has one relevant posting. It has no pay data.",
        "insights": [
            {
                "dimension": "skills",
                "finding": "The synthetic posting mentions SQL.",
                "confidence": "Low",
                "supporting_postings": 1,
                "evidence_ids": ["synthetic-1"],
                "metric_refs": ["skills"],
            }
        ],
        "recommendations": {
            "suggested_title": "Data Analyst",
            "salary_band": None,
            "top_skills": ["SQL"],
            "rationale": "Example drawn from a synthetic posting.",
        },
        "hiring_outlook": {
            "label": "Competitive",
            "reason": "Illustrative placeholder in a synthetic fixture.",
        },
        "metrics": {
            "demand": {
                "relevant": evidence,
                "unknown_posted_dates": 0,
                "recency": [{"days": 7, **evidence}, {"days": 30, **evidence}],
                "top_employers": [{"name": "Synthetic company", **evidence}],
                "unknown_employers": 0,
            },
            "compensation": {
                "disclosed": empty,
                "usable": empty,
                "disclosure_share_pct": 0,
                "distribution": None,
            },
            "skills": {
                "analysed": evidence,
                "top_skills": [{"name": "SQL", **evidence}],
            },
        },
        "run_notes": {
            "questions_and_answers": [],
            "search_attempts": [],
            "postings_retrieved": 2,
            "postings_unique": 1,
            "postings_relevant": 1,
            "postings_analysed": 1,
            "assumptions": [],
            "warnings": [],
        },
        "sources": [
            {
                "evidence_id": "synthetic-1",
                "url": "https://example.test/synthetic-1",
                "provider": "synthetic",
            }
        ],
    }


def test_market_brief_round_trips_json(brief_payload):
    brief = MarketBrief.model_validate(brief_payload)
    assert brief.request.country_code == "us"
    assert brief.recommendations.salary_band is None
    assert brief.metrics.compensation.distribution is None
    assert MarketBrief.model_validate_json(brief.model_dump_json()) == brief


@pytest.mark.parametrize(
    ("key", "value", "error"),
    [
        ("confidence", "Certain", "enum"),
        ("dimension", "demographic", "enum"),
        ("metric_refs", ["missing"], "enum"),
        ("supporting_postings", -1, "greater than or equal to 0"),
        ("supporting_postings", True, "valid integer"),
        ("supporting_postings", 2, "must equal"),
        ("evidence_ids", ["synthetic-unknown"], "insight support"),
        ("evidence_ids", ["synthetic-1", "synthetic-1"], "evidence IDs must be unique"),
    ],
)
def test_market_brief_rejects_invalid_insight(brief_payload, key, value, error):
    brief_payload["insights"][0][key] = value
    with pytest.raises(ValidationError, match=error):
        MarketBrief.model_validate(brief_payload)


def test_market_brief_rejects_missing_source_and_inconsistent_share(brief_payload):
    brief_payload["sources"] = []
    brief_payload["metrics"]["compensation"]["disclosure_share_pct"] = 80
    with pytest.raises(ValidationError, match="disclosure share must match"):
        MarketBrief.model_validate(brief_payload)
    brief_payload["metrics"]["compensation"]["disclosure_share_pct"] = 0
    with pytest.raises(ValidationError, match="requires a source"):
        MarketBrief.model_validate(brief_payload)


def test_market_brief_requires_exactly_one_valid_outlook(brief_payload):
    brief_payload["hiring_outlook"]["label"] = "Unknown"
    with pytest.raises(ValidationError, match="enum"):
        MarketBrief.model_validate(brief_payload)
    brief_payload["hiring_outlook"] = [
        {"label": "Competitive", "reason": "Synthetic reason"},
        {"label": "Favourable", "reason": "Synthetic reason"},
    ]
    with pytest.raises(ValidationError, match="valid dictionary"):
        MarketBrief.model_validate(brief_payload)


def test_run_notes_reject_inverted_counts(brief_payload):
    notes = brief_payload["run_notes"]
    notes["postings_relevant"] = 0
    with pytest.raises(ValidationError, match="analysed <= relevant"):
        RunNotes.model_validate(notes)


def test_salary_band_needs_measured_pay(brief_payload):
    band = {"minimum": 50_000, "maximum": 60_000, "currency": "usd", "period": "annual"}
    brief_payload["recommendations"]["salary_band"] = band
    with pytest.raises(ValidationError, match="requires pay metrics"):
        MarketBrief.model_validate(brief_payload)

    disclosed = {"count": 1, "evidence_ids": ["synthetic-1"]}
    brief_payload["metrics"]["compensation"] = {
        "disclosed": disclosed,
        "usable": disclosed,
        "disclosure_share_pct": 100,
        "distribution": {
            "q1": 55_000,
            "median": 55_000,
            "q3": 55_000,
            "currency": "usd",
            "period": "annual",
        },
    }
    assert (
        MarketBrief.model_validate(brief_payload).recommendations.salary_band.currency
        == "USD"
    )


@pytest.mark.parametrize(
    ("model", "fields", "error"),
    [
        (SalaryBand, {"minimum": 2, "maximum": 1}, "minimum must not exceed"),
        (SalaryBand, {"minimum": -1, "maximum": 1}, "greater than or equal to 0"),
        (PayDistribution, {"q1": 3, "median": 2, "q3": 4}, "q1 <= median <= q3"),
    ],
)
def test_pay_ranges_are_validated(model, fields, error):
    with pytest.raises(ValidationError, match=error):
        model.model_validate({**fields, "currency": "USD", "period": "annual"})


def test_posting_preserves_unknown_pay_and_accepts_single_ended_pay():
    data = {
        "evidence_id": "synthetic-1",
        "title": "Data Analyst",
        "provider": "synthetic",
        "query_id": "synthetic-query",
        "retrieved_at": "2026-12-12T00:00:00Z",
    }
    posting = NormalizedPosting.model_validate(data)
    assert posting.salary_min is None
    assert posting.salary_max is None
    assert posting.salary_period is None
    assert posting.salary_is_predicted is None
    assert NormalizedPosting.model_validate_json(posting.model_dump_json()) == posting
    one_bound = NormalizedPosting.model_validate({**data, "salary_min": 30})
    assert one_bound.salary_min == 30 and one_bound.salary_max is None
    with pytest.raises(ValidationError, match="minimum salary must not exceed"):
        NormalizedPosting.model_validate({**data, "salary_min": 31, "salary_max": 30})


def test_dates_and_search_windows_are_validated():
    with pytest.raises(ValidationError, match="start must not follow end"):
        DateRange.model_validate({"start": "2026-12-10", "end": "2026-12-09"})
    data = {
        "title_variants": ["Data Analyst"],
        "location": "Austin",
        "country_code": "US",
        "target_postings": 100,
        "rationale": "Synthetic plan",
    }
    assert SearchPlan.model_validate({**data, "lookback_days": 30}).lookback_days == 30
    with pytest.raises(ValidationError, match="exactly one date range or lookback"):
        SearchPlan.model_validate(data)
    with pytest.raises(ValidationError, match="exactly one date range or lookback"):
        SearchPlan.model_validate(
            {
                **data,
                "lookback_days": 30,
                "date_range": {"start": "2026-12-01", "end": "2026-12-12"},
            }
        )
    with pytest.raises(ValidationError, match="variants must be unique"):
        SearchPlan.model_validate(
            {
                **data,
                "lookback_days": 30,
                "title_variants": ["Data Analyst", "data analyst "],
            }
        )


def test_hiring_intake_validates_required_fields_and_question_count():
    with pytest.raises(ValidationError):
        HiringRequest.model_validate(
            {"role": " ", "location": "Austin", "country_code": "US"}
        )
    draft = {
        "request": {"location": "Texas", "country_code": "US"},
        "missing_fields": ["role"],
        "clarification_questions": ["Which engineering specialty?"],
    }
    assert IntakeResult.model_validate(draft).request.role is None
    with pytest.raises(ValidationError, match="each unresolved required field"):
        IntakeResult.model_validate({**draft, "missing_fields": []})
    with pytest.raises(ValidationError, match="at most 3"):
        IntakeResult.model_validate(
            {**draft, "clarification_questions": ["Question?"] * 4}
        )


def test_batch_observations_match_analysed_ids():
    data = {
        "batch_id": "synthetic-batch",
        "analysed_ids": ["synthetic-1"],
        "observations": [
            {
                "evidence_id": "synthetic-1",
                "relevant": True,
                "reason": "Synthetic reason",
            }
        ],
        "status": "complete",
    }
    result = BatchAnalysis.model_validate(data)
    assert BatchAnalysis.model_validate_json(result.model_dump_json()) == result
    with pytest.raises(ValidationError, match="must match"):
        BatchAnalysis.model_validate({**data, "analysed_ids": ["synthetic-other"]})
    with pytest.raises(ValidationError, match="must be unique"):
        BatchAnalysis.model_validate({**data, "observations": data["observations"] * 2})
    with pytest.raises(ValidationError, match="failed batch"):
        BatchAnalysis.model_validate({**data, "status": "failed"})
