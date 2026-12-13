"""Deterministic Markdown rendering and paired brief export."""

import re
from contextlib import suppress
from html import escape
from pathlib import Path

from src.schemas.brief import MarketBrief, RunInteraction


def markdown_text(value: str) -> str:
    plain = "".join(char for char in " ".join(value.split()) if char.isprintable())
    safe = escape(plain, quote=False)
    return re.sub(r"([\\*_\[\]#|!])", lambda match: "\\" + match[0], safe).replace(
        chr(96), "&#96;"
    )


_text = markdown_text


def _ids(values: list[str]) -> str:
    return ", ".join(map(_text, values)) or "None"


def render_markdown(brief: MarketBrief) -> str:
    notes = brief.run_notes
    demand, pay, skills = (
        brief.metrics.demand,
        brief.metrics.compensation,
        brief.metrics.skills,
    )
    lines = [
        "# Talent market brief",
        "",
        f"**Role** {_text(brief.request.role)}  ",
        f"**Location** {_text(brief.request.location)} ({brief.request.country_code.upper()})",
        "",
        "## Summary",
        "",
        _text(brief.summary),
        "",
        "## Hiring outlook",
        "",
        f"**{brief.hiring_outlook.label.value}**"
        + (" (provisional)" if brief.hiring_outlook.provisional else ""),
        "",
        _text(brief.hiring_outlook.reason),
        "",
        "## Insights",
        "",
    ]
    for item in brief.insights:
        lines.extend(
            [
                f"### {item.dimension.value.title()}",
                "",
                _text(item.finding),
                "",
                f"- **Confidence** {item.confidence.value}",
                f"- **Supporting postings** {item.supporting_postings}",
                f"- **Source IDs** {_ids(item.evidence_ids)}",
                f"- **Metric references** {', '.join(ref.value for ref in item.metric_refs)}",
            ]
        )
        if item.caveat:
            lines.append(f"- {_text(item.caveat)}")
        lines.append("")

    rec = brief.recommendations
    lines.extend(
        [
            "## Recommendations",
            "",
            f"- **Title** {_text(rec.suggested_title) if rec.suggested_title else 'Insufficient evidence'}",
            f"- **Title source IDs** {_ids(rec.title_evidence_ids)}",
            f"- **Skills** {_ids(rec.top_skills)}",
        ]
    )
    for skill in skills.top_skills:
        if skill.name in rec.top_skills:
            lines.append(
                f"  - **{_text(skill.name)} source IDs** {_ids(skill.evidence_ids)}"
            )
    if band := rec.salary_band:
        lines.extend(
            [
                f"- **Salary band** {band.currency} {band.minimum:,.2f} to {band.maximum:,.2f} ({band.period.value})",
                f"- **Salary source IDs** {_ids(rec.salary_evidence_ids)}",
            ]
        )
    else:
        lines.append("- **Salary band** Insufficient evidence")
    lines.extend(["", _text(rec.rationale), "", "## Metrics", ""])
    lines.append(f"- Relevant source-linked postings: {demand.relevant.count}")
    for bucket in demand.recency:
        lines.append(f"- Posted in the last {bucket.days} days: {bucket.count}")
    lines.extend(
        [
            f"- Missing posting date: {demand.unknown_posted_dates}",
            f"- Missing employer: {demand.unknown_employers}",
            f"- Disclosed pay: {pay.disclosed.count}",
            f"- Usable pay in selected cohort: {pay.usable.count}",
            f"- Analysed for skills: {skills.analysed.count}",
        ]
    )
    if pay.disclosure_share_pct is not None:
        lines.append(f"- Pay disclosure share: {pay.disclosure_share_pct:.1f}%")
    if distribution := pay.distribution:
        lines.append(
            f"- {distribution.currency} ({distribution.period.value}) Q1 / median / Q3: "
            f"{distribution.q1:,.2f} / {distribution.median:,.2f} / {distribution.q3:,.2f}"
        )
    if demand.top_employers:
        lines.extend(["", "### Employers", ""])
        lines.extend(
            f"- {_text(employer.name)}: {employer.count}"
            for employer in demand.top_employers
        )
    if skills.top_skills:
        lines.extend(["", "### Skills", ""])
        lines.extend(
            f"- {_text(skill.name)}: {skill.count}" for skill in skills.top_skills
        )

    lines.extend(
        [
            "",
            "## Run notes",
            "",
            f"- Run ID: {_text(brief.run_id)}",
            (
                f"- Retrieved / unique / relevant / analysed: {notes.postings_retrieved} / "
                f"{notes.postings_unique} / {notes.postings_relevant} / {notes.postings_analysed}"
            ),
        ]
    )
    if notes.synthesis:
        lines.append(f"- Synthesis: {notes.synthesis.replace('_', ' ')}")
    if notes.model_name:
        lines.append(
            f"- Model: {_text(notes.model_name)} ({_text(notes.model_provider or 'unknown')})"
        )
    if notes.models_used:
        lines.append(f"- Models used: {_ids(notes.models_used)}")
    if notes.model_calls is not None and notes.http_calls is not None:
        lines.append(
            f"- Model / HTTP requests: {notes.model_calls} / {notes.http_calls}"
        )
    if notes.analysis_as_of:
        lines.append(f"- Analysis reference time: {notes.analysis_as_of.isoformat()}")
    if coverage := notes.coverage:
        lines.extend(
            [
                f"- Reviewed / eligible: {coverage.reviewed.count} / {coverage.eligible.count}",
                (
                    f"- Screened only / rejected / clipped: {coverage.screened_only.count} / "
                    f"{coverage.rejected.count} / {coverage.truncated.count}"
                ),
                (
                    f"- Dated / known employers / pay checked: {coverage.dated.count} / "
                    f"{coverage.known_employers.count} / {coverage.pay_checked.count}"
                ),
                (
                    f"- Complete / partial / failed batches: {len(coverage.complete_batches)} / "
                    f"{len(coverage.partial_batches)} / {len(coverage.failed_batches)}"
                ),
            ]
        )
    for index, exchange in enumerate(notes.questions_and_answers, 1):
        questions = " / ".join(map(_text, exchange.questions))
        lines.append(f"- Clarification {index}: {questions} → {_text(exchange.answer)}")
    for attempt in notes.search_attempts:
        titles = _ids(attempt.plan.title_variants)
        lines.append(
            f"- Search attempt {attempt.attempt + 1}: {titles} in "
            f"{_text(attempt.plan.location)} ({attempt.plan.country_code.upper()}); "
            f"{attempt.postings_retrieved} rows retrieved"
        )
        for note in attempt.notes:
            lines.append(f"  - {_text(note)}")
        for page in attempt.queries:
            detail = (
                f", Adzuna reported {page.provider_total} matches"
                if page.provider_total is not None
                else ""
            )
            if page.error:
                detail += f", outcome {page.error.value}"
            lines.append(
                f"  - {_text(page.query.title)}, page {page.query.page}, "
                f"{page.query.lookback_days}-day lookback: {page.fetched} rows{detail}"
            )
    for title, values in (
        ("Assumptions", notes.assumptions),
        ("Warnings", notes.warnings),
    ):
        if values:
            lines.extend(
                ["", f"### {title}", "", *(f"- {_text(value)}" for value in values)]
            )

    lines.extend(["", "## Sources", ""])
    for source in brief.sources:
        url = str(source.url).replace("<", "%3C").replace(">", "%3E")
        lines.append(
            f"- [{_text(source.evidence_id)}](<{url}>) ({_text(source.provider)})"
        )
    if not brief.sources:
        lines.append("No source-linked postings were available for this brief.")
    return "\n".join(lines) + "\n"


def export_brief(
    brief: MarketBrief, directory: Path, *, interaction: RunInteraction | None = None
) -> tuple[Path, ...]:
    """Write a validated brief and any interaction record in one run directory."""
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", brief.run_id):
        raise ValueError("Run ID is not a safe directory name.")
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / brief.run_id
    json_path, markdown_path = output / "brief.json", output / "brief.md"
    files = [
        (json_path, serialize_brief(brief)),
        (markdown_path, render_markdown(brief)),
    ]
    if interaction is not None:
        if (
            interaction.run_id != brief.run_id
            or interaction.questions_and_answers
            != brief.run_notes.questions_and_answers
        ):
            raise ValueError("Interaction record does not match the brief.")
        files.append(
            (output / "interaction.json", interaction.model_dump_json(indent=2) + "\n")
        )
    output.mkdir()
    created = []
    try:
        for path, content in files:
            with path.open("x", encoding="utf-8") as file:
                created.append(path)
                file.write(content)
    except OSError:
        for path in reversed(created):
            with suppress(OSError):
                path.unlink()
        with suppress(OSError):
            output.rmdir()
        raise
    return tuple(path for path, _ in files)


def serialize_brief(brief: MarketBrief) -> str:
    return brief.model_dump_json(indent=2) + "\n"
