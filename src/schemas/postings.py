"""Validated ad records and posting-level batch observations."""

from enum import StrEnum
from typing import Literal, Self

from pydantic import AwareDatetime, Field, HttpUrl, StrictBool, model_validator

from src.schemas.common import (
    Amount,
    Contract,
    CountryCode,
    Currency,
    SalaryPeriod,
    Text,
    unique_ids,
)


class PayEvidence(Contract):
    salary_min: Amount | None = None
    salary_max: Amount | None = None
    currency: Currency | None = None
    salary_period: SalaryPeriod | None = None

    @model_validator(mode="after")
    def ordered_pay(self) -> Self:
        if (
            self.salary_min is not None
            and self.salary_max is not None
            and self.salary_min > self.salary_max
        ):
            raise ValueError("minimum salary must not exceed maximum salary")
        return self


class SalaryProvenance(StrEnum):
    DISCLOSED = "employer_disclosed"
    PREDICTED = "provider_predicted"
    UNKNOWN = "unknown"
    MISSING = "missing"


class SalaryIssue(StrEnum):
    INVALID_PROVIDER_PAY = "invalid_provider_pay"
    INVALID_DISCLOSURE = "invalid_disclosure"
    AMBIGUOUS_DISCLOSURE = "ambiguous_disclosure"
    UNKNOWN_PROVENANCE = "unknown_provenance"
    MISSING_PERIOD = "missing_period"
    OPEN_RANGE = "open_range"
    UNCERTAIN_SCHEDULE = "uncertain_schedule"
    CONVERSION_OVERFLOW = "conversion_overflow"


class AnnualPay(PayEvidence):
    salary_min: Amount
    salary_max: Amount
    currency: Currency
    salary_period: Literal[SalaryPeriod.ANNUAL] = SalaryPeriod.ANNUAL


class CompensationEvidence(Contract):
    provenance: SalaryProvenance
    disclosure: PayEvidence | None = None
    quote: Text | None = None
    annual_pay: AnnualPay | None = None
    annualization_factor: Amount | None = None
    issues: list[SalaryIssue] = Field(default_factory=list)

    @model_validator(mode="after")
    def annual_pay_requires_disclosure(self) -> Self:
        if (
            self.disclosure is not None
            and self.provenance != SalaryProvenance.DISCLOSED
        ):
            raise ValueError(
                "a salary disclosure requires employer-disclosed provenance"
            )
        if self.annual_pay is not None and (
            self.disclosure is None
            or not self.annualization_factor
            or self.annual_pay.currency != self.disclosure.currency
        ):
            raise ValueError(
                "annual pay requires a supported disclosure in the same currency"
            )
        return self


class PostingSource(Contract):
    evidence_id: Text
    provider: Text
    country_code: CountryCode | None = None
    provider_job_id: Text | None = None
    source_url: HttpUrl | None = None
    query_id: Text
    retrieved_at: AwareDatetime


class NormalizedPosting(PayEvidence):
    evidence_id: Text
    provider_job_id: Text | None = None
    provider: Text
    country_code: CountryCode | None = None
    title: Text
    company: Text | None = None
    location: Text | None = None
    description: Text | None = None
    posted_at: AwareDatetime | None = None
    source_url: HttpUrl | None = None
    retrieved_at: AwareDatetime
    salary_is_predicted: StrictBool | None = None
    provider_pay_invalid: StrictBool = False
    employment_type: Text | None = None
    contract_time: Text | None = None
    query_id: Text
    title_key: Text | None = None
    company_key: Text | None = None
    compensation: CompensationEvidence | None = None
    sources: list[PostingSource] = Field(default_factory=list)


class PostingObservation(Contract):
    evidence_id: Text
    relevant: StrictBool
    reason: Text
    required_skills: list[Text] = Field(default_factory=list)
    preferred_skills: list[Text] = Field(default_factory=list)
    salary_evidence: PayEvidence | None = None
    ambiguity_notes: list[Text] = Field(default_factory=list)
    normalized_company: Text | None = None
    normalized_title: Text | None = None


class BatchStatus(StrEnum):
    COMPLETE = "complete"
    PARTIAL = "partial"
    FAILED = "failed"


class BatchAnalysis(Contract):
    batch_id: Text
    analysed_ids: list[Text]
    observations: list[PostingObservation]
    status: BatchStatus

    @model_validator(mode="after")
    def observations_match_analysed_ids(self) -> Self:
        analysed_ids = unique_ids(self.analysed_ids)
        observation_ids = unique_ids([item.evidence_id for item in self.observations])
        if analysed_ids != observation_ids:
            raise ValueError("observations must match analysed evidence IDs")
        if bool(analysed_ids) == (self.status == BatchStatus.FAILED):
            raise ValueError(
                "a failed batch has no observations and other batches have at least one"
            )
        return self
