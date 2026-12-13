"""Build a validated brief from the analysed, linkable evidence."""

from datetime import datetime

from langchain_core.language_models import BaseChatModel

from src.agent.state import TalentScoutState
from src.analysis.aggregate import aggregate_market
from src.analysis.batches import compact_json, request_context
from src.analysis.confidence import confidence_for, hiring_outlook
from src.analysis.normalize import comparison_key
from src.config import Settings
from src.prompts.brief import BRIEF_SELECTION_V1
from src.schemas.brief import (
    AnalysisCoverage,
    BriefSelection,
    Dimension,
    Insight,
    MarketBrief,
    MarketMetrics,
    Recommendations,
    RunNotes,
    SalaryBand,
    SearchAttempt,
    Source,
)
from src.schemas.common import ErrorKind, RunError, RunStatus
from src.schemas.hiring import HiringRequest
from src.schemas.postings import BatchAnalysis, NormalizedPosting
from src.schemas.search import QueryRecord, SearchScope
from src.services.llm import (
    ModelProvider,
    ModelRun,
    StructuredCallError,
    structured_step,
)
from src.utils.export import render_markdown


def _linked_sources(postings: list[NormalizedPosting]) -> dict[str, Source]:
    sources = {}
    for posting in postings:
        url, provider = posting.source_url, posting.provider
        if url is None:
            alternate = next(
                (item for item in posting.sources if item.source_url), None
            )
            if alternate is None:
                continue
            url, provider = alternate.source_url, alternate.provider
        sources[posting.evidence_id] = Source(
            evidence_id=posting.evidence_id,
            url=url,
            provider=provider,
        )
    return sources


def _report_evidence(state: TalentScoutState, request: HiringRequest):
    metrics = MarketMetrics.model_validate(state["metrics"])
    coverage = AnalysisCoverage.model_validate(state["analysis_coverage"])
    eligible = set(coverage.eligible.evidence_ids)
    postings = [
        NormalizedPosting.model_validate(row)
        for row in state["postings"]
        if row["evidence_id"] in eligible
    ]
    sources = _linked_sources(postings)
    missing = sum(key not in sources for key in metrics.demand.relevant.evidence_ids)
    if missing:
        # Recompute with the same timestamp and skill eligibility used during analysis.
        metrics, coverage = aggregate_market(
            [posting for posting in postings if posting.evidence_id in sources],
            [BatchAnalysis.model_validate(row) for row in state["batch_results"]],
            as_of=datetime.fromisoformat(state["analysis_as_of"]),
            requested_currency=request.currency,
            truncated_ids=coverage.truncated.evidence_ids,
            excerpt_ids=set(coverage.skills_analysed.evidence_ids),
        )
    return (
        metrics,
        coverage,
        postings,
        [sources[key] for key in metrics.demand.relevant.evidence_ids],
        missing,
    )


def _findings(
    metrics: MarketMetrics,
    coverage: AnalysisCoverage,
    *,
    partial: bool,
) -> dict[str, Insight]:
    demand, pay, skills = metrics.demand, metrics.compensation, metrics.skills
    reviewed = set(coverage.reviewed_relevant.evidence_ids)
    total = demand.relevant.count
    findings: dict[str, Insight] = {}

    def add(key, dimension, finding, ids, evaluated, caveat):
        support = [evidence_id for evidence_id in ids if evidence_id in reviewed]
        if len(support) < len(ids):
            caveat += " Supporting IDs count only reviewed ads."
        findings[key] = Insight(
            dimension=dimension,
            finding=finding,
            supporting_postings=len(support),
            evidence_ids=support,
            metric_refs=[dimension],
            caveat=caveat,
            confidence=confidence_for(
                len(support),
                evaluated,
                total,
                partial=partial,
                disclosure_share=pay.disclosure_share_pct
                if dimension == Dimension.COMPENSATION
                else None,
            ),
        )

    add(
        "sample",
        Dimension.DEMAND,
        f"The search retained {total} source-linked relevant posting(s).",
        demand.relevant.evidence_ids,
        len(reviewed),
        "The sample measures employer posting activity in the search scope.",
    )
    recent = next((bucket for bucket in demand.recency if bucket.days == 30), None)
    if recent is not None and coverage.dated.count:
        add(
            "recency",
            Dimension.DEMAND,
            f"{recent.count} of {coverage.dated.count} dated relevant posting(s) were listed in the last 30 days.",
            recent.evidence_ids,
            min(coverage.dated.count, len(reviewed)),
            f"The sample has {demand.unknown_posted_dates} posting(s) without a usable date.",
        )
    if demand.top_employers:
        employer = demand.top_employers[0]
        add(
            "employer",
            Dimension.DEMAND,
            f"The most represented employer in the sample was {employer.name} with {employer.count} posting(s).",
            employer.evidence_ids,
            min(coverage.known_employers.count, len(reviewed)),
            "Employer representation describes the source-linked sample.",
        )

    share = (
        f" ({pay.disclosure_share_pct:.1f}%)"
        if pay.disclosure_share_pct is not None
        else ""
    )
    add(
        "disclosure",
        Dimension.COMPENSATION,
        f"{pay.disclosed.count} of {total} relevant posting(s) disclosed pay{share}.",
        pay.disclosed.evidence_ids,
        coverage.pay_checked.count,
        "Disclosure requires an explicit salary statement in the source excerpt.",
    )
    if distribution := pay.distribution:
        add(
            "quartiles",
            Dimension.COMPENSATION,
            f"The median of {pay.usable.count} usable annualized midpoint(s) was "
            f"{distribution.currency} {distribution.median:,.2f}, with a middle 50% of "
            f"{distribution.q1:,.2f} to {distribution.q3:,.2f}.",
            pay.usable.evidence_ids,
            coverage.pay_checked.count,
            "The distribution covers usable employer disclosures in one native-currency cohort.",
        )

    add(
        "coverage",
        Dimension.SKILLS,
        f"Skill extraction covered {skills.analysed.count} of {total} relevant posting(s).",
        skills.analysed.evidence_ids,
        skills.analysed.count,
        "Coverage requires a reviewed posting with a usable excerpt.",
    )
    if skills.top_skills:
        skill = skills.top_skills[0]
        add(
            "leading_skill",
            Dimension.SKILLS,
            f"{skill.name} was the most frequent extracted skill, appearing in "
            f"{skill.count} of {skills.analysed.count} analysed posting(s).",
            skill.evidence_ids,
            skills.analysed.count,
            "Counts use explicit mentions in the available excerpts.",
        )
    return findings


def _recommendations(
    metrics: MarketMetrics,
    coverage: AnalysisCoverage,
    postings: list[NormalizedPosting],
) -> Recommendations:
    reviewed = set(coverage.reviewed_relevant.evidence_ids)
    groups: dict[str, list[NormalizedPosting]] = {}
    for posting in postings:
        if posting.evidence_id in reviewed:
            groups.setdefault(comparison_key(posting.title), []).append(posting)
    group = groups.get(
        min(groups, key=lambda key: (-len(groups[key]), key), default=""), []
    )
    distribution = metrics.compensation.distribution
    usable_ids = metrics.compensation.usable.evidence_ids
    band = None
    if distribution and len(reviewed.intersection(usable_ids)) >= 3:
        band = SalaryBand(
            minimum=distribution.q1,
            maximum=distribution.q3,
            currency=distribution.currency,
            period=distribution.period,
        )
    notes = [
        (
            "Use the most frequent title in reviewed ads and prioritise explicitly requested skills "
            "when those signals are available."
        ),
        "Use the observed middle 50% as a starting point for salary discussions."
        if band
        else "A salary recommendation requires at least three reviewed usable disclosures in the same currency.",
    ]
    return Recommendations(
        suggested_title=" ".join(group[0].title.split()) if group else None,
        title_evidence_ids=[item.evidence_id for item in group],
        salary_band=band,
        salary_evidence_ids=usable_ids if band else [],
        top_skills=[item.name for item in metrics.skills.top_skills[:3]],
        rationale=" ".join(notes),
    )


def _attempts(state: TalentScoutState) -> list[SearchAttempt]:
    queries = [
        QueryRecord.model_validate(row) for row in state.get("search_queries", [])
    ]
    attempts = []
    for raw in state.get("search_history", []):
        scope = SearchScope.model_validate(raw)
        pages = [query for query in queries if query.search_attempt == scope.attempt]
        attempts.append(
            SearchAttempt(
                attempt=scope.attempt,
                plan=scope.plan,
                notes=[
                    scope.reason,
                    *(
                        ["The user approved the search plan."]
                        if state.get("plan_approved") and scope.attempt == 0
                        else []
                    ),
                ],
                queries=pages,
                postings_retrieved=sum(page.fetched for page in pages),
            )
        )
    return attempts


def synthesize_brief(
    state: TalentScoutState,
    *,
    model: BaseChatModel,
    settings: Settings,
    provider: ModelProvider | None,
    runtime: ModelRun | None = None,
) -> TalentScoutState:
    request = HiringRequest.model_validate(state["request"])
    metrics, coverage, postings, sources, missing = _report_evidence(state, request)
    partial = state["status"] == RunStatus.PARTIAL or bool(missing)
    findings = _findings(metrics, coverage, partial=partial)
    selection = BriefSelection(
        demand="recency" if "recency" in findings else "sample",
        compensation="quartiles" if "quartiles" in findings else "disclosure",
        skills="leading_skill" if "leading_skill" in findings else "coverage",
        summary_focus="compensation" if "quartiles" in findings else "skills",
    )
    synthesis = "deterministic"
    warnings = list(state.get("warnings", []))
    if missing:
        warnings.append(
            f"Excluded {missing} relevant posting(s) without a linkable source."
        )
    errors = list(state.get("errors", []))
    if sources:

        def validate(candidate: BriefSelection) -> BriefSelection:
            if not all(
                key in findings
                for key in (candidate.demand, candidate.compensation, candidate.skills)
            ):
                raise StructuredCallError(ErrorKind.INVALID_OUTPUT)
            return candidate

        try:
            candidate = structured_step(
                model,
                BriefSelection,
                BRIEF_SELECTION_V1.invoke(
                    {
                        "request": compact_json(request_context(request)),
                        "findings": compact_json(
                            {
                                key: {
                                    "finding": item.finding,
                                    "confidence": item.confidence.value,
                                    "support": item.supporting_postings,
                                    "source_ids": item.evidence_ids[:3],
                                }
                                for key, item in findings.items()
                            }
                        ),
                    }
                ),
                runtime=runtime,
                validate=validate,
            )
            selection, synthesis = candidate, "model_selected"
        except StructuredCallError as exc:
            synthesis, partial = "deterministic_fallback", True
            warnings.append(
                "Brief synthesis used the deterministic findings after a model response failure."
            )
            errors.append(
                RunError(stage="synthesize_brief", kind=exc.kind).model_dump(
                    mode="json"
                )
            )

    counts = state["collection_counts"]
    if any(entry["kind"] == ErrorKind.RUN_BUDGET for entry in errors):
        warnings.append(
            "A configured provider-call or active-time limit interrupted the run."
        )
    if any(entry["kind"] == ErrorKind.RATE_LIMIT for entry in errors):
        warnings.append(
            "A provider quota interrupted the run. Retry after the quota resets."
        )
    if runtime and runtime.budget.preferred in ("google", "groq"):
        provider = runtime.budget.preferred
    brief = MarketBrief(
        run_id=state["run_id"],
        request=request,
        summary=f"{findings['sample'].finding} "
        f"{findings[selection.compensation if selection.summary_focus == 'compensation' else 'coverage'].finding}",
        insights=[
            findings[key]
            for key in (selection.demand, selection.compensation, selection.skills)
        ],
        recommendations=_recommendations(metrics, coverage, postings),
        hiring_outlook=hiring_outlook(metrics, coverage, settings),
        metrics=metrics,
        sources=sources,
        run_notes=RunNotes(
            questions_and_answers=state.get("clarification_history", []),
            search_attempts=_attempts(state),
            postings_retrieved=counts["fetched"],
            postings_unique=counts["unique"],
            postings_relevant=metrics.demand.relevant.count,
            postings_analysed=coverage.reviewed_relevant.count,
            coverage=coverage,
            synthesis=synthesis,
            model_provider=provider,
            models_used=runtime.budget.used if runtime else [],
            model_calls=runtime.budget.counts["model"] if runtime else None,
            http_calls=runtime.budget.counts["http"] if runtime else None,
            analysis_as_of=state["analysis_as_of"],
            model_name={
                "google": settings.primary_model,
                "groq": settings.fallback_model,
            }.get(provider),
            warnings=warnings,
            assumptions=[
                *state.get("assumptions", []),
                "Employer-side outlook uses the sampled ads and heuristic thresholds.",
                "Standard annualization uses 40 hours per week and 52 weeks per year when applicable; explicit schedules can override these factors.",
                "Currency cohorts stay separate. Salary statistics describe annualized posting midpoints.",
            ],
        ),
    )
    return {
        "brief": brief.model_dump(mode="json"),
        "markdown": render_markdown(brief),
        "status": RunStatus.PARTIAL.value if partial else RunStatus.COMPLETE.value,
        "warnings": warnings,
        "errors": errors,
    }
