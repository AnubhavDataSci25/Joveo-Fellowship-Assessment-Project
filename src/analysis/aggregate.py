"""Evidence counts and statistics across individual ads."""

from collections.abc import Iterable
from datetime import UTC, datetime, timedelta

import numpy as np

from src.analysis.normalize import comparison_key, normalize_skills
from src.schemas.brief import (
    AnalysisCoverage,
    CompensationMetrics,
    DemandMetrics,
    EvidenceCount,
    MarketMetrics,
    NamedCount,
    PayDistribution,
    RecencyCount,
    SkillsMetrics,
)
from src.schemas.common import SalaryPeriod
from src.schemas.postings import (
    BatchAnalysis,
    BatchStatus,
    NormalizedPosting,
    SalaryProvenance,
)


def _count(ids: Iterable[str]) -> EvidenceCount:
    unique = list(dict.fromkeys(ids))
    return EvidenceCount(count=len(unique), evidence_ids=unique)


def _named_counts(pairs: Iterable[tuple[str, str]]) -> list[NamedCount]:
    labels: dict[str, str] = {}
    groups: dict[str, dict[str, None]] = {}
    for name, evidence_id in pairs:
        key = comparison_key(name)
        labels.setdefault(key, " ".join(name.split()))
        groups.setdefault(key, {})[evidence_id] = None
    order = sorted(groups, key=lambda key: (-len(groups[key]), key))
    return [
        NamedCount(
            name=labels[key], count=len(groups[key]), evidence_ids=list(groups[key])
        )
        for key in order
    ]


def _compensation(
    postings: list[NormalizedPosting], requested_currency: str | None
) -> CompensationMetrics:
    disclosed = []
    cohorts: dict[str, dict[str, float]] = {}
    for posting in postings:
        pay = posting.compensation
        if (
            not pay
            or pay.provenance != SalaryProvenance.DISCLOSED
            or not pay.disclosure
        ):
            continue
        disclosed.append(posting.evidence_id)
        if annual := pay.annual_pay:
            cohorts.setdefault(annual.currency, {})[posting.evidence_id] = (
                annual.salary_min / 2 + annual.salary_max / 2
            )
    currency = requested_currency or min(
        cohorts, key=lambda key: (-len(cohorts[key]), key), default=None
    )
    cohort = cohorts.get(currency, {})
    distribution = None
    if cohort:
        q1, median, q3 = np.percentile(
            list(cohort.values()), [25, 50, 75], method="linear"
        )
        distribution = PayDistribution(
            q1=float(q1),
            median=float(median),
            q3=float(q3),
            currency=currency,
            period=SalaryPeriod.ANNUAL,
        )
    return CompensationMetrics(
        disclosed=_count(disclosed),
        usable=_count(cohort),
        disclosure_share_pct=100 * len(disclosed) / len(postings) if postings else None,
        distribution=distribution,
    )


def aggregate_market(
    postings: Iterable[NormalizedPosting],
    results: Iterable[BatchAnalysis],
    *,
    as_of: datetime,
    requested_currency: str | None = None,
    truncated_ids: Iterable[str] = (),
    excerpt_ids: set[str] | None = None,
) -> tuple[MarketMetrics, AnalysisCoverage]:
    eligible: dict[str, NormalizedPosting] = {}
    for posting in postings:
        eligible.setdefault(posting.evidence_id, posting)
    unique_results = {batch.batch_id: batch for batch in results}
    observations = {}
    for batch in unique_results.values():
        for observation in batch.observations:
            if observation.evidence_id in eligible:
                observations.setdefault(observation.evidence_id, observation)

    rejected = {
        key for key, observation in observations.items() if not observation.relevant
    }
    relevant = [posting for key, posting in eligible.items() if key not in rejected]
    reviewed_relevant = [
        posting.evidence_id
        for posting in relevant
        if posting.evidence_id in observations
    ]
    as_of = as_of.astimezone(UTC)
    dated = {
        posting.evidence_id: posting.posted_at
        for posting in relevant
        if posting.posted_at is not None and posting.posted_at <= as_of
    }
    recency = []
    for window in (7, 30):
        ids = [
            key for key, date in dated.items() if date >= as_of - timedelta(days=window)
        ]
        recency.append(RecencyCount(days=window, count=len(ids), evidence_ids=ids))
    employers = _named_counts(
        (posting.company, posting.evidence_id)
        for posting in relevant
        if posting.company
    )
    employer_ids = [key for item in employers for key in item.evidence_ids]
    skill_ids = [
        posting.evidence_id
        for posting in relevant
        if posting.evidence_id in observations
        and posting.description
        and (excerpt_ids is None or posting.evidence_id in excerpt_ids)
    ]
    skills = _named_counts(
        (skill, key)
        for key in skill_ids
        for skill in normalize_skills(
            [
                *observations[key].required_skills,
                *observations[key].preferred_skills,
            ]
        )
    )
    metrics = MarketMetrics(
        demand=DemandMetrics(
            relevant=_count(posting.evidence_id for posting in relevant),
            unknown_posted_dates=len(relevant) - len(dated),
            recency=recency,
            top_employers=employers,
            unknown_employers=len(relevant) - len(employer_ids),
        ),
        compensation=_compensation(relevant, requested_currency),
        skills=SkillsMetrics(analysed=_count(skill_ids), top_skills=skills),
    )
    coverage = AnalysisCoverage(
        eligible=_count(eligible),
        reviewed=_count(key for key in eligible if key in observations),
        reviewed_relevant=_count(reviewed_relevant),
        screened_only=_count(
            posting.evidence_id
            for posting in relevant
            if posting.evidence_id not in observations
        ),
        rejected=_count(key for key in eligible if key in rejected),
        dated=_count(dated),
        known_employers=_count(employer_ids),
        pay_checked=_count(
            posting.evidence_id for posting in relevant if posting.compensation
        ),
        skills_analysed=metrics.skills.analysed,
        truncated=_count(key for key in truncated_ids if key in eligible),
        complete_batches=[
            key
            for key, result in unique_results.items()
            if result.status == BatchStatus.COMPLETE
        ],
        partial_batches=[
            key
            for key, result in unique_results.items()
            if result.status == BatchStatus.PARTIAL
        ],
        failed_batches=[
            key
            for key, result in unique_results.items()
            if result.status == BatchStatus.FAILED
        ],
    )
    return metrics, coverage
