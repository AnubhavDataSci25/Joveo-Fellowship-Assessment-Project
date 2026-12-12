from datetime import UTC, datetime

import pytest

from src.analysis.compensation import currency_cohorts
from src.analysis.normalize import (
    merge_evidence,
    normalize_skills,
    parse_posted_at,
    prepare_posting,
)
from src.schemas.postings import NormalizedPosting, SalaryIssue, SalaryProvenance


def posting(id_="1", **overrides):
    return NormalizedPosting.model_validate(
        {
            "evidence_id": f"adzuna:us:{id_}",
            "provider": "adzuna",
            "country_code": "us",
            "provider_job_id": id_,
            "title": "Data Analyst",
            "company": "Example Co",
            "location": "Austin",
            "retrieved_at": "2026-12-12T12:00:00Z",
            "posted_at": "2026-12-11T13:30:00+01:00",
            "query_id": "first",
            **overrides,
        }
    )


def test_repeat_id_preserves_query_and_source_history():
    first = posting(source_url="https://example.test/jobs/1")
    repeat = posting(
        query_id="second", source_url="https://example.test/jobs/1?utm_source=x"
    )
    saved, duplicates = merge_evidence([first], [repeat, repeat])
    assert duplicates == 2
    assert len(saved) == 1 and saved[0].evidence_id == first.evidence_id
    assert saved[0].source_url == first.source_url
    assert [source.query_id for source in saved[0].sources] == ["first", "second"]
    assert saved[0].sources[1].source_url == repeat.source_url


def test_url_merges_alias_and_allows_later_stable_id_lookup():
    first = posting(source_url="https://example.test/job?id=42&utm_campaign=x")
    second = posting("2", source_url="https://example.test/job?utm_source=x&id=42#top")
    third = posting("2", query_id="third", source_url=None)
    results, duplicates = merge_evidence([], [first, second, third])
    assert duplicates == 2
    assert [row.evidence_id for row in results] == [first.evidence_id]
    assert [source.provider_job_id for source in results[0].sources] == ["1", "2", "2"]


def test_same_title_company_and_description_do_not_merge_distinct_requisitions():
    description = (
        "The role reviews sales reports and builds dashboards for the marketing team. "
        * 2
    )
    first = posting(
        description=description, source_url="https://example.test/job?id=42"
    )
    second = posting(
        "2", description=description, source_url="https://example.test/job?id=43"
    )
    third = posting(
        "3",
        description=description,
        source_url="https://example.test/careers?source=jobs",
    )
    fourth = posting(
        "4",
        description=description,
        source_url="https://example.test/careers?source=jobs",
    )
    results, duplicates = merge_evidence([], [first, second, third, fourth])
    assert duplicates == 0
    assert len({row.evidence_id for row in results}) == 4


def test_fingerprint_requires_exact_observed_content_and_no_conflicting_id():
    description = (
        "The role reviews sales reports and builds dashboards for the marketing team. "
        * 2
    )
    first = posting(description=description)
    alias = posting(
        "unknown",
        provider_job_id=None,
        description=description.upper(),
        query_id="alias",
    )
    other = posting(
        "other", provider_job_id=None, description=description + " Independent posting."
    )
    results, duplicates = merge_evidence([], [first, alias, other])
    assert duplicates == 1
    assert [item.evidence_id for item in results] == [
        first.evidence_id,
        other.evidence_id,
    ]
    assert results[0].sources[-1].evidence_id == alias.evidence_id


def test_comparison_keys_and_dates_are_normalized_without_changing_original_labels():
    original = posting(title="ＤＡＴＡ   Analyst", company="Example   CO")
    prepared = prepare_posting(original)
    assert prepared.title == original.title and prepared.company == original.company
    assert (prepared.title_key, prepared.company_key) == ("data analyst", "example co")
    assert prepared.posted_at == datetime(2026, 12, 11, 12, 30, tzinfo=UTC)
    assert parse_posted_at("2026-12-11T13:30:00+01:00").tzinfo == UTC
    assert parse_posted_at("2026-12-11") is None
    assert parse_posted_at("not a date") is None
    assert parse_posted_at(None) is None


def test_aliases_are_exact_deduplicated_and_keep_distinct_skills():
    assert normalize_skills(
        [
            "  Postgres",
            "POSTGRESQL",
            "ＪＳ",
            "Java",
            "JavaScript",
            "SQL",
            "NoSQL",
            "C++",
            "C#",
            "Go",
            "  go",
            " ",
        ]
    ) == ["PostgreSQL", "JavaScript", "Java", "SQL", "NoSQL", "C++", "C#", "Go"]


@pytest.mark.parametrize(
    ("text", "minimum", "maximum", "factor", "currency"),
    [
        ("Salary: USD 25–35 per hour", 52000, 72800, 2080, "USD"),
        ("Salary: USD 1,000 weekly", 52000, 52000, 52, "USD"),
        ("Base pay: EUR 5,000 /mo", 60000, 60000, 12, "EUR"),
        ("Salary: INR 9,00,000 per annum", 900000, 900000, 1, "INR"),
        ("Pay: £40,000 to £45,000 annually", 40000, 45000, 1, "GBP"),
    ],
)
def test_explicit_salary_units_are_annualized(text, minimum, maximum, factor, currency):
    prepared = prepare_posting(posting(description=text))
    compensation = prepared.compensation
    assert compensation.provenance == SalaryProvenance.DISCLOSED
    assert compensation.quote == text
    assert compensation.annualization_factor == factor
    assert compensation.annual_pay.salary_min == minimum
    assert compensation.annual_pay.salary_max == maximum
    assert compensation.annual_pay.currency == currency
    assert NormalizedPosting.model_validate_json(prepared.model_dump_json()) == prepared


@pytest.mark.parametrize(
    ("fields", "provenance", "issue"),
    [
        ({}, SalaryProvenance.MISSING, None),
        (
            {"description": "Salary: USD 25 hourly", "salary_is_predicted": True},
            SalaryProvenance.PREDICTED,
            None,
        ),
        (
            {"salary_min": 50000, "salary_max": 60000, "salary_is_predicted": False},
            SalaryProvenance.UNKNOWN,
            SalaryIssue.UNKNOWN_PROVENANCE,
        ),
        (
            {"description": "Salary: USD 50000"},
            SalaryProvenance.DISCLOSED,
            SalaryIssue.MISSING_PERIOD,
        ),
        (
            {"description": "Salary: from USD 25 hourly"},
            SalaryProvenance.DISCLOSED,
            SalaryIssue.OPEN_RANGE,
        ),
        (
            {"description": "Salary: USD 25 hourly", "contract_time": "part_time"},
            SalaryProvenance.DISCLOSED,
            SalaryIssue.UNCERTAIN_SCHEDULE,
        ),
        (
            {"description": "Salary: USD 25 hourly", "employment_type": "contract"},
            SalaryProvenance.DISCLOSED,
            SalaryIssue.UNCERTAIN_SCHEDULE,
        ),
        (
            {"description": "Salary: USD 35–25 per hour"},
            SalaryProvenance.UNKNOWN,
            SalaryIssue.INVALID_DISCLOSURE,
        ),
        (
            {"description": "Salary: USD -35 per hour"},
            SalaryProvenance.UNKNOWN,
            SalaryIssue.INVALID_DISCLOSURE,
        ),
        (
            {"description": "Salary: USD 35 to CAD 45 per hour"},
            SalaryProvenance.UNKNOWN,
            SalaryIssue.INVALID_DISCLOSURE,
        ),
        (
            {"description": "Salary: $35 per hour"},
            SalaryProvenance.UNKNOWN,
            SalaryIssue.INVALID_DISCLOSURE,
        ),
        (
            {"description": "Salary: USD 35 per hour; Salary: USD 75,000 per year"},
            SalaryProvenance.UNKNOWN,
            SalaryIssue.AMBIGUOUS_DISCLOSURE,
        ),
        (
            {"provider_pay_invalid": True},
            SalaryProvenance.UNKNOWN,
            SalaryIssue.INVALID_PROVIDER_PAY,
        ),
    ],
)
def test_ambiguous_missing_and_predicted_pay_never_enters_annual_cohorts(
    fields, provenance, issue
):
    compensation = prepare_posting(posting(**fields)).compensation
    assert compensation.provenance == provenance
    assert compensation.annual_pay is None
    if issue:
        assert issue in compensation.issues


def test_currency_cohorts_keep_native_pay_separate_and_ids_unique():
    usd = prepare_posting(posting(description="Salary: USD 25 per hour"))
    eur = prepare_posting(posting("2", description="Salary: EUR 5,000 per month"))
    predicted = prepare_posting(posting("3", salary_min=100, salary_is_predicted=True))
    assert currency_cohorts([usd, eur, usd, predicted]) == {
        "EUR": [eur.evidence_id],
        "USD": [usd.evidence_id],
    }


def test_explicit_part_time_hours_and_paid_weeks_override_full_time_defaults():
    prepared = prepare_posting(
        posting(
            contract_time="part_time",
            description="Salary: USD 25 per hour. Hours: 20 per week. Paid weeks: 48 per year.",
        )
    )
    assert prepared.compensation.annualization_factor == 960
    assert prepared.compensation.annual_pay.salary_min == 24000
