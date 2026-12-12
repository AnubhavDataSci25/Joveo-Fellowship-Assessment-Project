"""Contracts for interpreting a hiring request and planning the search."""

from datetime import date
from enum import StrEnum
from typing import Annotated, Self

from pydantic import Field, model_validator

from src.schemas.common import Contract, CountryCode, Currency, PositiveCount, Text


class WorkMode(StrEnum):
    ON_SITE = "on_site"
    HYBRID = "hybrid"
    REMOTE = "remote"


class DateRange(Contract):
    start: date
    end: date

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.start > self.end:
            raise ValueError("date range start must not follow end")
        return self


class HiringConstraints(Contract):
    seniority: Text | None = None
    work_mode: WorkMode | None = None
    currency: Currency | None = None
    date_range: DateRange | None = None


class HiringRequest(HiringConstraints):
    role: Text
    location: Text
    country_code: CountryCode


class HiringDraft(HiringConstraints):
    role: Text | None = None
    location: Text | None = None
    country_code: CountryCode | None = None


class IntakeField(StrEnum):
    ROLE = "role"
    LOCATION = "location"
    COUNTRY_CODE = "country_code"


class IntakeResult(Contract):
    request: HiringDraft
    missing_fields: list[IntakeField]
    clarification_questions: Annotated[list[Text], Field(max_length=3)]

    @model_validator(mode="after")
    def coherent_clarification(self) -> Self:
        unresolved = {
            field for field in IntakeField if getattr(self.request, field.value) is None
        }
        if unresolved != set(self.missing_fields) or len(unresolved) != len(
            self.missing_fields
        ):
            raise ValueError("missing fields must list each unresolved required field")
        if bool(unresolved) != bool(self.clarification_questions):
            raise ValueError(
                "clarification questions must correspond to unresolved fields"
            )
        return self


class SearchPlan(HiringConstraints):
    title_variants: Annotated[list[Text], Field(min_length=1)]
    location: Text
    country_code: CountryCode
    lookback_days: PositiveCount | None = None
    target_postings: PositiveCount
    rationale: Text

    @model_validator(mode="after")
    def valid_search_window(self) -> Self:
        if (self.lookback_days is None) == (self.date_range is None):
            raise ValueError("provide exactly one date range or lookback")
        if len({title.casefold() for title in self.title_variants}) != len(
            self.title_variants
        ):
            raise ValueError("title variants must be unique")
        return self
