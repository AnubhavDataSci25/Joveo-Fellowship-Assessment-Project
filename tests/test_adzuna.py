"""HTTPX transport tests with synthetic Adzuna payloads."""

import logging
from datetime import UTC, datetime
from unittest.mock import Mock

import httpx
import pytest

from src.config import Settings
from src.schemas.search import JobQuery, SearchErrorKind
from src.services.adzuna import AdzunaClient
from src.services.budget import RunBudget


def test_http_budget_counts_failed_requests_and_skips_backoff_when_exhausted(query):
    settings = Settings(
        adzuna_app_id="synthetic-id",
        adzuna_app_key="synthetic-key",
        max_run_http_calls=1,
    )
    budget = RunBudget(settings, {}, "fixture")
    handler = Mock(return_value=httpx.Response(429, headers={"Retry-After": "3"}))
    sleep = Mock()
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        result = AdzunaClient(settings, http, sleep=sleep).search(query, budget=budget)
    assert result.error == SearchErrorKind.RUN_BUDGET
    assert result.http_attempts == handler.call_count == budget.counts["http"] == 1
    sleep.assert_not_called()


@pytest.fixture
def query():
    return JobQuery(
        title="Data Analyst",
        location="Bengaluru",
        country_code="in",
        page=1,
        page_size=2,
        lookback_days=30,
    )


def fetch(query, handler, *, attempts=3):
    sleep = Mock()
    settings = Settings(
        adzuna_app_id="synthetic-id",
        adzuna_app_key="synthetic-key",
        max_http_attempts=attempts,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        adapter = AdzunaClient(
            settings, http, sleep=sleep, now=lambda: datetime(2026, 12, 12, tzinfo=UTC)
        )
        return adapter.search(query), sleep


def test_maps_page_and_omits_credential_bearing_http_log(query, caplog):
    caplog.set_level(logging.INFO, logger="httpx")

    def handler(request):
        assert request.url.host == "api.adzuna.com"
        assert request.url.path == "/v1/api/jobs/in/search/1"
        assert request.url.params["where"] == "Bengaluru"
        assert request.url.params["title_only"] == "Data Analyst"
        assert request.url.params["max_days_old"] == "30"
        assert request.url.params["app_key"] == "synthetic-key"
        return httpx.Response(
            200,
            json={
                "count": 54,
                "results": [
                    {
                        "id": 12,
                        "title": "Data Analyst",
                        "company": {"display_name": "Synthetic Co"},
                        "created": "2026-12-11T00:00:00Z",
                        "salary_min": 20000,
                        "salary_max": 30000,
                        "salary_is_predicted": "1",
                        "redirect_url": "https://example.test/jobs/12?app_key=synthetic-key",
                    },
                    {"id": "", "title": "Malformed synthetic row"},
                ],
            },
        )

    result, sleep = fetch(query, handler)
    assert (result.fetched, result.omitted, result.provider_total) == (2, 1, 54)
    posting = result.postings[0]
    assert posting.evidence_id == "adzuna:in:12"
    assert posting.salary_is_predicted is True
    assert (posting.currency, posting.salary_period) == ("INR", None)
    assert str(posting.source_url) == "https://example.test/jobs/12"
    assert "synthetic-key" not in caplog.text
    assert "synthetic-id" not in caplog.text
    sleep.assert_not_called()


@pytest.mark.parametrize(
    ("status", "expected"),
    [
        (400, SearchErrorKind.INVALID_ARGUMENTS),
        (401, SearchErrorKind.AUTH),
        (403, SearchErrorKind.AUTH),
        (410, SearchErrorKind.AUTH),
    ],
)
def test_permanent_failures_do_not_retry(query, status, expected):
    handler = Mock(
        return_value=httpx.Response(status, text="synthetic-private-response")
    )
    result, sleep = fetch(query, handler)
    assert result.error == expected
    assert result.http_attempts == 1
    assert "synthetic-private-response" not in result.model_dump_json()
    assert handler.call_count == 1
    sleep.assert_not_called()


@pytest.mark.parametrize("header", ["3", "Sat, 12 Dec 2026 00:00:03 GMT"])
def test_rate_limit_respects_retry_after(query, header):
    handler = Mock(
        side_effect=[
            httpx.Response(429, headers={"Retry-After": header}),
            httpx.Response(200, json={"results": [], "count": 0}),
        ]
    )
    result, sleep = fetch(query, handler)
    assert result.error is None and result.fetched == 0
    assert result.http_attempts == 2
    sleep.assert_called_once_with(3)


def test_rate_limit_stops_when_retry_after_exceeds_wait_budget(query):
    handler = Mock(return_value=httpx.Response(429, headers={"Retry-After": "900"}))
    result, sleep = fetch(query, handler)
    assert result.error == SearchErrorKind.RATE_LIMIT and result.http_attempts == 1
    sleep.assert_not_called()


@pytest.mark.parametrize("timeout", [False, True])
def test_transient_failures_stop_at_http_attempt_ceiling(query, timeout):
    if timeout:
        handler = Mock(side_effect=httpx.ReadTimeout("synthetic-private-url"))
    else:
        handler = Mock(return_value=httpx.Response(503))
    result, sleep = fetch(query, handler, attempts=3)
    assert result.error == SearchErrorKind.TRANSIENT
    assert result.http_attempts == handler.call_count == 3
    assert sleep.call_count == 2


@pytest.mark.parametrize(
    "payload", [{"results": "invalid"}, {"results": [{"title": "no ID"}]}]
)
def test_invalid_response_is_distinct_from_an_empty_page(query, payload):
    handler = Mock(return_value=httpx.Response(200, json=payload))
    result, sleep = fetch(query, handler)
    assert result.error == SearchErrorKind.INVALID_RESPONSE
    assert result.postings == []
    sleep.assert_not_called()
