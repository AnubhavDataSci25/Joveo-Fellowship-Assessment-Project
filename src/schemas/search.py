"""Contracts for one jobs search query, its active scope and returned counts."""

from enum import StrEnum
from typing import Annotated

from pydantic import Field

from src.schemas.common import Contract, Count, CountryCode, PositiveCount, Text
from src.schemas.hiring import SearchPlan
from src.schemas.postings import NormalizedPosting

MAX_PAGE_SIZE = 50
MAX_PAGE = 1000


class SearchErrorKind(StrEnum):
    UNSUPPORTED_COUNTRY = "unsupported_country"
    AUTH = "authentication"
    RATE_LIMIT = "rate_limit"
    TRANSIENT = "transient"
    INVALID_ARGUMENTS = "invalid_arguments"
    INVALID_RESPONSE = "invalid_response"
    PROVIDER = "provider"
    RUN_BUDGET = "run_budget"


class JobQuery(Contract):
    title: Text
    location: Text
    country_code: CountryCode
    page: Annotated[int, Field(strict=True, ge=1, le=MAX_PAGE)]
    page_size: Annotated[int, Field(strict=True, ge=1, le=MAX_PAGE_SIZE)]
    lookback_days: PositiveCount


class SearchScope(Contract):
    attempt: Count
    plan: SearchPlan
    lookback_days: PositiveCount
    reason: Text


class SearchPage(Contract):
    query_id: Text
    http_attempts: Count
    fetched: Count = 0
    omitted: Count = 0
    provider_total: Count | None = None
    postings: list[NormalizedPosting] = Field(default_factory=list)
    error: SearchErrorKind | None = None


class QueryRecord(Contract):
    search_attempt: Count
    query: JobQuery
    query_id: Text
    http_attempts: Count
    fetched: Count
    omitted: Count
    provider_total: Count | None
    has_next_page: bool
    error: SearchErrorKind | None


class CollectionCounts(Contract):
    fetched: Count
    unique: Count
    relevant: Count
