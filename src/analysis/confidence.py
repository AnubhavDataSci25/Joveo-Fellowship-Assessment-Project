"""Deterministic confidence and employer-side outlook policies."""

from src.config import Settings
from src.schemas.brief import (
    AnalysisCoverage,
    Confidence,
    HiringOutlook,
    MarketMetrics,
    OutlookLabel,
)


def confidence_for(
    support: int,
    evaluated: int,
    population: int,
    *,
    disclosure_share: float | None = None,
    partial: bool = False,
) -> Confidence:
    coverage = evaluated / population if population else 0.0
    disclosure = disclosure_share if disclosure_share is not None else 100
    if support >= 50 and coverage >= 0.8 and disclosure >= 50:
        return Confidence.MEDIUM if partial else Confidence.HIGH
    if support >= 15 and coverage >= 0.5 and disclosure >= 20:
        return Confidence.LOW if partial else Confidence.MEDIUM
    return Confidence.LOW


def hiring_outlook(
    metrics: MarketMetrics, coverage: AnalysisCoverage, settings: Settings
) -> HiringOutlook:
    recent = next(
        (set(row.evidence_ids) for row in metrics.demand.recency if row.days == 30),
        set(),
    )
    known_recent_employers = [
        len(recent.intersection(employer.evidence_ids))
        for employer in metrics.demand.top_employers
    ]
    employer_count = sum(count > 0 for count in known_recent_employers)
    relevant = metrics.demand.relevant.count
    skill_population = metrics.skills.analysed.count
    caveat = "Candidate availability and time-to-hire are unmeasured."
    if (
        len(recent) < settings.outlook_min_recent
        or employer_count < settings.outlook_min_employers
        or sum(known_recent_employers) * 2 < len(recent)
        or min(coverage.dated.count, coverage.reviewed_relevant.count, skill_population)
        * 2
        < relevant
    ):
        return HiringOutlook(
            label=OutlookLabel.COMPETITIVE,
            provisional=True,
            reason=f"The sample lacks enough recent ads, employer diversity, or review coverage for a directional classification. {caveat}",
        )

    recurring = sum(
        skill.count * 2 >= skill_population for skill in metrics.skills.top_skills
    )
    concentrated = max(known_recent_employers, default=0) * 2 > sum(
        known_recent_employers
    )
    if (
        len(recent) >= settings.outlook_high_recent
        and recurring >= 3
        and not concentrated
    ):
        return HiringOutlook(
            label=OutlookLabel.HARD_TO_FILL,
            reason=f"The sampled ads show strong recent employer activity across several employers and multiple recurring skills, suggesting higher employer-side pressure. {caveat}",
        )
    if (
        len(recent) < settings.outlook_high_recent
        and recurring < 3
        and not concentrated
    ):
        return HiringOutlook(
            label=OutlookLabel.FAVOURABLE,
            reason=f"The sampled ads show moderate recent activity spread across employers and fewer recurring skills, suggesting lower employer-side pressure. {caveat}",
        )
    return HiringOutlook(
        label=OutlookLabel.COMPETITIVE,
        reason=f"The sampled ads show mixed employer-side signals across recent activity, employer concentration, and recurring skills. {caveat}",
    )
