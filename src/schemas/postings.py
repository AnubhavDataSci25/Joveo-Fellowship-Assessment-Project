"""Validated ad records and posting-level batch observations."""

from enum import StrEnum
from typing import Self

from pydantic import AwareDatetime, Field, HttpUrl, StrictBool, model_validator

from src.schemas.common import (
    Amount,
    Contract,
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


class NormalizedPosting(PayEvidence):
    evidence_id: Text
    provider_job_id: Text | None = None
    provider: Text
    title: Text
    company: Text | None = None
    location: Text | None = None
    description: Text | None = None
    posted_at: AwareDatetime | None = None
    source_url: HttpUrl | None = None
    retrieved_at: AwareDatetime
    salary_is_predicted: StrictBool | None = None
    employment_type: Text | None = None
    query_id: Text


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
