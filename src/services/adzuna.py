"""Adzuna search transport with bounded retries and sanitized outcomes."""

import hashlib
import logging
import random
import time
from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite

import httpx
from pydantic import HttpUrl, TypeAdapter, ValidationError

from src.config import Settings
from src.schemas.postings import NormalizedPosting
from src.schemas.search import JobQuery, SearchErrorKind, SearchPage

API_ROOT = "https://api.adzuna.com/v1/api/jobs"
COUNTRY_CURRENCIES = {
    "gb": "GBP",
    "us": "USD",
    "at": "EUR",
    "au": "AUD",
    "be": "EUR",
    "br": "BRL",
    "ca": "CAD",
    "ch": "CHF",
    "de": "EUR",
    "es": "EUR",
    "fr": "EUR",
    "in": "INR",
    "it": "EUR",
    "mx": "MXN",
    "nl": "EUR",
    "nz": "NZD",
    "pl": "PLN",
    "sg": "SGD",
    "za": "ZAR",
}
RETRY_DELAY_LIMIT = 20
SOURCE_URL = TypeAdapter(HttpUrl)


def _hide_adzuna_request_url(record: logging.LogRecord) -> bool:
    message = record.getMessage()
    return "api.adzuna.com" not in message or (
        "app_key=" not in message and "app_id=" not in message
    )


def _http_error(status: int) -> SearchErrorKind:
    if status in (401, 403):
        return SearchErrorKind.AUTH
    if status == 429:
        return SearchErrorKind.RATE_LIMIT
    if status == 408 or 500 <= status <= 599:
        return SearchErrorKind.TRANSIENT
    if status == 400:
        return SearchErrorKind.INVALID_ARGUMENTS
    return SearchErrorKind.PROVIDER


def _retry_delay(header: str | None, attempt: int, now: datetime) -> float:
    if header:
        try:
            delay = float(header)
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(header)
                delay = (retry_at - now).total_seconds()
            except (TypeError, ValueError, OverflowError):
                delay = float("nan")
        if isfinite(delay):
            return max(0.0, delay)
    return min(2 ** min(attempt - 1, 4) + random.random(), RETRY_DELAY_LIMIT)


def _text(value: object) -> str | None:
    return (value.strip() or None) if isinstance(value, str) else None


def _nested_text(value: object, key: str) -> str | None:
    return _text(value.get(key)) if isinstance(value, dict) else None


def _timestamp(value: object) -> datetime | None:
    if isinstance(value, str):
        try:
            result = datetime.fromisoformat(value)
        except ValueError:
            return None
        return result if result.tzinfo is not None else None
    return None


def _amount(value: object) -> float | None:
    if type(value) in (int, float) and 0 <= value <= 1e308 and isfinite(value):
        return float(value)
    return None


def _source_url(value: object) -> HttpUrl | None:
    if not isinstance(value, str):
        return None
    try:
        url = httpx.URL(value)
        if url.userinfo:
            return None
        url = url.copy_remove_param("app_id").copy_remove_param("app_key")
        return SOURCE_URL.validate_python(str(url))
    except (httpx.InvalidURL, ValidationError):
        return None


def _map_posting(
    row: object, query: JobQuery, query_id: str, now: datetime
) -> NormalizedPosting | None:
    if not isinstance(row, dict):
        return None
    raw_id = row.get("id")
    job_id = str(raw_id) if type(raw_id) is int and raw_id > 0 else _text(raw_id)
    title = _text(row.get("title"))
    if not job_id or not title:
        return None
    low, high = _amount(row.get("salary_min")), _amount(row.get("salary_max"))
    if low is not None and high is not None and low > high:
        low = high = None
    predicted = row.get("salary_is_predicted")
    prediction = (
        True if predicted in (1, "1") else False if predicted in (0, "0") else None
    )
    return NormalizedPosting(
        evidence_id=f"adzuna:{query.country_code}:{job_id}",
        provider_job_id=job_id,
        provider="adzuna",
        title=title,
        company=_nested_text(row.get("company"), "display_name"),
        location=_nested_text(row.get("location"), "display_name"),
        description=_text(row.get("description")),
        posted_at=_timestamp(row.get("created")),
        source_url=_source_url(row.get("redirect_url")),
        retrieved_at=now,
        salary_min=low,
        salary_max=high,
        currency=COUNTRY_CURRENCIES[query.country_code]
        if low is not None or high is not None
        else None,
        salary_is_predicted=prediction,
        employment_type=_text(row.get("contract_type"))
        or _text(row.get("contract_time")),
        query_id=query_id,
    )


class AdzunaClient:
    def __init__(
        self,
        settings: Settings,
        client: httpx.Client,
        *,
        sleep: Callable[[float], None] = time.sleep,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
    ):
        settings.require_credentials("adzuna")
        self.settings = settings
        self.client = client
        self.sleep = sleep
        self.now = now
        logging.getLogger("httpx").addFilter(_hide_adzuna_request_url)

    def search(self, query: JobQuery) -> SearchPage:
        query_id = hashlib.sha256(query.model_dump_json().encode()).hexdigest()
        if query.country_code not in COUNTRY_CURRENCIES:
            raise ValueError("Unsupported Adzuna country code.")

        for attempt in range(1, self.settings.max_http_attempts + 1):
            retry_after = None
            try:
                response = self.client.get(
                    f"{API_ROOT}/{query.country_code}/search/{query.page}",
                    params={
                        "app_id": self.settings.adzuna_app_id.get_secret_value(),
                        "app_key": self.settings.adzuna_app_key.get_secret_value(),
                        "title_only": query.title,
                        "where": query.location,
                        "max_days_old": query.lookback_days,
                        "results_per_page": query.page_size,
                        "sort_by": "date",
                    },
                    headers={"Accept": "application/json"},
                    timeout=self.settings.http_timeout_seconds,
                    follow_redirects=False,
                )
            except httpx.TransportError:
                error = SearchErrorKind.TRANSIENT
            except httpx.DecodingError:
                return SearchPage(
                    query_id=query_id,
                    http_attempts=attempt,
                    error=SearchErrorKind.INVALID_RESPONSE,
                )
            else:
                if response.is_success:
                    return self._parse_page(response, query, query_id, attempt)
                error = _http_error(response.status_code)
                retry_after = response.headers.get("Retry-After")
            if error not in (SearchErrorKind.TRANSIENT, SearchErrorKind.RATE_LIMIT):
                break
            if attempt == self.settings.max_http_attempts:
                break
            delay = _retry_delay(retry_after, attempt, self.now())
            if delay > RETRY_DELAY_LIMIT:
                break
            self.sleep(delay)

        return SearchPage(query_id=query_id, http_attempts=attempt, error=error)

    def _parse_page(
        self, response: httpx.Response, query: JobQuery, query_id: str, attempt: int
    ) -> SearchPage:
        try:
            payload = response.json()
        except (ValueError, UnicodeError):
            payload = None
        rows = payload.get("results") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or len(rows) > query.page_size:
            return SearchPage(
                query_id=query_id,
                http_attempts=attempt,
                error=SearchErrorKind.INVALID_RESPONSE,
            )

        now = self.now()
        postings = [
            posting
            for row in rows
            if (posting := _map_posting(row, query, query_id, now)) is not None
        ]
        count = payload.get("count")
        return SearchPage(
            query_id=query_id,
            http_attempts=attempt,
            fetched=len(rows),
            omitted=len(rows) - len(postings),
            provider_total=count if type(count) is int and 0 <= count < 2**63 else None,
            postings=postings,
            error=SearchErrorKind.INVALID_RESPONSE if rows and not postings else None,
        )
