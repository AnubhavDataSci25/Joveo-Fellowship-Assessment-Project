"""Evidence-linked metrics and the validated market brief."""

from enum import StrEnum
from math import isclose
from typing import Annotated, Literal, Self

from pydantic import AwareDatetime, Field, HttpUrl, model_validator

from src.schemas.common import (
    Amount,
    Contract,
    Count,
    Currency,
    PositiveCount,
    RunStatus,
    SalaryPeriod,
    Text,
    unique_ids,
)
from src.schemas.hiring import HiringRequest, SearchPlan
from src.schemas.search import QueryRecord


class Dimension(StrEnum):
    DEMAND = "demand"
    COMPENSATION = "compensation"
    SKILLS = "skills"


class Confidence(StrEnum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class OutlookLabel(StrEnum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class EvidenceCount(Contract):
    count: Count
    evidence_ids: list[Text]

    @model_validator(mode="after")
    def count_matches_evidence(self) -> Self:
        if self.count != len(unique_ids(self.evidence_ids)):
            raise ValueError("count must equal the number of distinct evidence IDs")
        return self


class NamedCount(EvidenceCount):
    name: Text


class RecencyCount(EvidenceCount):
    days: PositiveCount


class DemandMetrics(Contract):
    relevant: EvidenceCount
    unknown_posted_dates: Count
    recency: list[RecencyCount]
    top_employers: list[NamedCount]
    unknown_employers: Count

    @model_validator(mode="after")
    def counts_match_relevant_population(self) -> Self:
        relevant = set(self.relevant.evidence_ids)
        dated_count = self.relevant.count - self.unknown_posted_dates
        if dated_count < 0:
            raise ValueError("unknown posting dates exceed the relevant population")
        recency_ids: set[str] = set()
        previous_window = 0
        for bucket in sorted(self.recency, key=lambda item: item.days):
            bucket_ids = set(bucket.evidence_ids)
            if (
                bucket.days == previous_window
                or not recency_ids <= bucket_ids <= relevant
            ):
                raise ValueError(
                    "recency windows must be distinct and contain nested relevant evidence"
                )
            if bucket.count > dated_count:
                raise ValueError("recency count exceeds the dated population")
            recency_ids = bucket_ids
            previous_window = bucket.days

        employer_ids = unique_ids(
            [
                evidence_id
                for employer in self.top_employers
                for evidence_id in employer.evidence_ids
            ]
        )
        if len({employer.name.casefold() for employer in self.top_employers}) != len(
            self.top_employers
        ):
            raise ValueError("employer names must be unique")
        if not employer_ids <= relevant or len(
            employer_ids
        ) + self.unknown_employers > len(relevant):
            raise ValueError("employer evidence exceeds the relevant population")
        return self


class SalaryBand(Contract):
    minimum: Amount
    maximum: Amount
    currency: Currency
    period: SalaryPeriod

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.minimum > self.maximum:
            raise ValueError("salary band minimum must not exceed maximum")
        return self


class PayDistribution(Contract):
    q1: Amount
    median: Amount
    q3: Amount
    currency: Currency
    period: SalaryPeriod

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if not self.q1 <= self.median <= self.q3:
            raise ValueError("pay distribution must satisfy q1 <= median <= q3")
        return self


class CompensationMetrics(Contract):
    disclosed: EvidenceCount
    usable: EvidenceCount
    disclosure_share_pct: Annotated[float, Field(strict=True, ge=0, le=100)] | None
    distribution: PayDistribution | None

    @model_validator(mode="after")
    def usable_pay_is_disclosed(self) -> Self:
        if not set(self.usable.evidence_ids) <= set(self.disclosed.evidence_ids):
            raise ValueError("usable pay evidence must come from confirmed disclosures")
        if bool(self.usable.count) != (self.distribution is not None):
            raise ValueError("pay distribution requires usable salary evidence")
        return self


class SkillsMetrics(Contract):
    analysed: EvidenceCount
    top_skills: list[NamedCount]

    @model_validator(mode="after")
    def skills_match_population(self) -> Self:
        names = {skill.name.casefold() for skill in self.top_skills}
        if len(names) != len(self.top_skills):
            raise ValueError("skill names must be unique")
        analysed = set(self.analysed.evidence_ids)
        if any(not set(skill.evidence_ids) <= analysed for skill in self.top_skills):
            raise ValueError(
                "skill evidence must come from postings analysed for skills"
            )
        return self


class MarketMetrics(Contract):
    demand: DemandMetrics
    compensation: CompensationMetrics
    skills: SkillsMetrics

    @model_validator(mode="after")
    def metrics_match_relevant_population(self) -> Self:
        relevant = set(self.demand.relevant.evidence_ids)
        disclosed = set(self.compensation.disclosed.evidence_ids)
        analysed_for_skills = set(self.skills.analysed.evidence_ids)
        metric_evidence = disclosed | analysed_for_skills
        if not metric_evidence <= relevant:
            raise ValueError("compensation and skills evidence must be relevant")

        share = self.compensation.disclosure_share_pct
        if relevant:
            expected = 100 * len(disclosed) / len(relevant)
            if share is None or not isclose(share, expected, rel_tol=0, abs_tol=0.005):
                raise ValueError(
                    "disclosure share must match confirmed disclosures and relevant count"
                )
        elif share is not None:
            raise ValueError("disclosure share is null with zero relevant postings")
        return self


class AnalysisCoverage(Contract):
    eligible: EvidenceCount
    reviewed: EvidenceCount
    reviewed_relevant: EvidenceCount
    screened_only: EvidenceCount
    rejected: EvidenceCount
    dated: EvidenceCount
    known_employers: EvidenceCount
    pay_checked: EvidenceCount
    skills_analysed: EvidenceCount
    truncated: EvidenceCount
    complete_batches: list[Text]
    partial_batches: list[Text]
    failed_batches: list[Text]


class Insight(Contract):
    dimension: Dimension
    finding: Text
    confidence: Confidence
    supporting_postings: Count
    evidence_ids: list[Text]
    metric_refs: list[Dimension]
    caveat: Text | None = None

    @model_validator(mode="after")
    def support_matches_citations(self) -> Self:
        if self.supporting_postings != len(unique_ids(self.evidence_ids)):
            raise ValueError(
                "supporting postings must equal the number of distinct evidence IDs"
            )
        if len(set(self.metric_refs)) != len(self.metric_refs):
            raise ValueError("metric references must be unique")
        return self


class Recommendations(Contract):
    suggested_title: Text | None
    salary_band: SalaryBand | None
    top_skills: list[Text]
    rationale: Text
    title_evidence_ids: list[Text] = Field(default_factory=list)
    salary_evidence_ids: list[Text] = Field(default_factory=list)


class HiringOutlook(Contract):
    label: OutlookLabel
    reason: Text
    provisional: bool = False


class BriefSelection(Contract):
    """Model selection of available, prevalidated findings."""

    demand: Literal["sample", "recency", "employer"]
    compensation: Literal["disclosure", "quartiles"]
    skills: Literal["coverage", "leading_skill"]
    summary_focus: Literal["compensation", "skills"]


class ClarificationExchange(Contract):
    questions: Annotated[list[Text], Field(min_length=1, max_length=3)]
    answer: str


class RunInteraction(Contract):
    """Optional transcript metadata for a genuine exported run."""

    run_id: Text
    original_request: str
    status: Literal[RunStatus.COMPLETE, RunStatus.PARTIAL]
    started_at: AwareDatetime
    finished_at: AwareDatetime
    elapsed_seconds: Amount
    questions_and_answers: list[ClarificationExchange]


class SearchAttempt(Contract):
    attempt: Annotated[int, Field(strict=True, ge=0, le=2)]
    plan: SearchPlan
    postings_retrieved: Count
    notes: list[Text] = Field(default_factory=list)
    queries: list[QueryRecord] = Field(default_factory=list)


class RunNotes(Contract):
    questions_and_answers: list[ClarificationExchange]
    search_attempts: list[SearchAttempt]
    postings_retrieved: Count
    postings_unique: Count
    postings_relevant: Count
    postings_analysed: Count
    assumptions: list[Text]
    warnings: list[Text]
    coverage: AnalysisCoverage | None = None
    synthesis: (
        Literal["model_selected", "deterministic", "deterministic_fallback"] | None
    ) = None
    model_provider: Text | None = None
    model_name: Text | None = None
    models_used: list[Text] = Field(default_factory=list)
    model_calls: Count | None = None
    http_calls: Count | None = None
    analysis_as_of: AwareDatetime | None = None

    @model_validator(mode="after")
    def ordered_counts(self) -> Self:
        if not (
            self.postings_analysed
            <= self.postings_relevant
            <= self.postings_unique
            <= self.postings_retrieved
        ):
            raise ValueError(
                "posting counts must follow analysed <= relevant <= unique <= retrieved"
            )
        return self


class Source(Contract):
    evidence_id: Text
    url: HttpUrl
    provider: Text


class MarketBrief(Contract):
    schema_version: Literal["1.0"] = "1.0"
    run_id: Text
    request: HiringRequest
    summary: Text = Field(description="Two to three evidence-backed sentences.")
    insights: Annotated[list[Insight], Field(min_length=1)]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    metrics: MarketMetrics
    run_notes: RunNotes
    sources: list[Source]

    @model_validator(mode="after")
    def evidence_and_counts_reconcile(self) -> Self:
        relevant = set(self.metrics.demand.relevant.evidence_ids)
        source_ids = unique_ids([source.evidence_id for source in self.sources])
        if not relevant <= source_ids:
            raise ValueError("every relevant evidence ID requires a source")
        if self.run_notes.postings_relevant != len(relevant):
            raise ValueError("relevant counts in metrics and run notes must agree")
        analysed = self.run_notes.postings_analysed
        if self.metrics.skills.analysed.count > analysed:
            raise ValueError(
                "skill analysis count exceeds the overall analysed population"
            )
        if (coverage := self.run_notes.coverage) and (
            coverage.reviewed_relevant.count != analysed
            or not set(coverage.reviewed_relevant.evidence_ids) <= relevant
            or coverage.skills_analysed != self.metrics.skills.analysed
        ):
            raise ValueError(
                "brief coverage must agree with the analysed population and metrics"
            )
        for insight in self.insights:
            if (
                insight.supporting_postings > analysed
                or not set(insight.evidence_ids) <= relevant
            ):
                raise ValueError(
                    "insight support must use relevant sources within the analysed population"
                )
            pool = {
                Dimension.DEMAND: relevant,
                Dimension.COMPENSATION: set(
                    self.metrics.compensation.disclosed.evidence_ids
                ),
                Dimension.SKILLS: set(self.metrics.skills.analysed.evidence_ids),
            }[insight.dimension]
            if not set(insight.evidence_ids) <= pool:
                raise ValueError("insight support must use evidence for its dimension")

        title_ids = unique_ids(self.recommendations.title_evidence_ids)
        if not title_ids <= relevant or (
            title_ids and not self.recommendations.suggested_title
        ):
            raise ValueError("title recommendation requires relevant evidence")
        salary_ids = unique_ids(self.recommendations.salary_evidence_ids)
        if salary_ids and (
            not self.recommendations.salary_band
            or salary_ids != set(self.metrics.compensation.usable.evidence_ids)
        ):
            raise ValueError("salary recommendation must cite its usable pay cohort")

        skill_names = {item.name for item in self.metrics.skills.top_skills}
        if not set(self.recommendations.top_skills) <= skill_names:
            raise ValueError("recommended skills must occur in the skill metrics")
        band = self.recommendations.salary_band
        distribution = self.metrics.compensation.distribution
        if band and (
            distribution is None
            or band.currency != distribution.currency
            or band.period != distribution.period
        ):
            raise ValueError(
                "a recommended salary band requires pay metrics in the same currency and period"
            )
        if (
            band
            and salary_ids
            and (band.minimum != distribution.q1 or band.maximum != distribution.q3)
        ):
            raise ValueError("a cited salary band must match the observed quartiles")
        return self
