"""Synthetic evidence tests for the brief policy and export contract."""

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from src.agent.report import synthesize_brief
from src.agent.state import initialize_state
from src.analysis.aggregate import aggregate_market
from src.analysis.confidence import confidence_for, hiring_outlook
from src.analysis.normalize import prepare_posting
from src.config import Settings
from src.schemas.brief import Confidence, MarketBrief, OutlookLabel
from src.schemas.common import RunStatus
from src.schemas.hiring import HiringRequest
from src.schemas.postings import (
    BatchAnalysis,
    BatchStatus,
    NormalizedPosting,
    PostingObservation,
)
from src.utils.export import export_brief, render_markdown

AS_OF = datetime(2026, 12, 13, 12, tzinfo=UTC)
REQUEST = HiringRequest(role="Data Analyst", location="Austin", country_code="us")
SELECTION = {
    "demand": "recency",
    "compensation": "quartiles",
    "skills": "leading_skill",
    "summary_focus": "compensation",
}


def evidence(count, *, skill_labels=None):
    postings = [
        prepare_posting(
            NormalizedPosting(
                evidence_id=f"synthetic:{index}",
                provider="synthetic",
                title="Data Analyst",
                company=f"Synthetic employer {index % 5}",
                query_id="fixture",
                posted_at=AS_OF,
                retrieved_at=AS_OF,
                source_url=f"https://example.test/ads/{index}",
                description=f"Requires SQL, Python and Excel. Salary: USD {40_000 + index * 10_000} per year.",
            )
        )
        for index in range(count)
    ]
    ids = [item.evidence_id for item in postings]
    batch = BatchAnalysis(
        batch_id="batch-0001",
        analysed_ids=ids,
        status=BatchStatus.COMPLETE,
        observations=[
            PostingObservation(
                evidence_id=key,
                relevant=True,
                reason="Synthetic review",
                required_skills=["SQL"] if skill_labels is None else skill_labels,
            )
            for key in ids
        ],
    )
    return postings, batch


def report(postings, batch, *, selection=None):
    metrics, coverage = aggregate_market(postings, [batch], as_of=AS_OF)
    state = initialize_state("Data Analyst, Austin", run_id="fixture-run")
    state.update(
        request=REQUEST.model_dump(mode="json"),
        status=RunStatus.ANALYSIS_READY.value,
        postings=[posting.model_dump(mode="json") for posting in postings],
        batch_results=[batch.model_dump(mode="json")],
        metrics=metrics.model_dump(mode="json"),
        analysis_coverage=coverage.model_dump(mode="json"),
        analysis_as_of=AS_OF.isoformat(),
        collection_counts={
            "fetched": len(postings),
            "unique": len(postings),
            "relevant": len(postings),
        },
    )
    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = (
        SELECTION if selection is None else selection
    )
    result = synthesize_brief(state, model=model, settings=Settings(), provider="groq")
    return MarketBrief.model_validate(result["brief"]), result


@pytest.mark.parametrize(
    ("support", "evaluated", "population", "share", "partial", "expected"),
    [
        (50, 80, 100, 50, False, Confidence.HIGH),
        (50, 80, 100, 49, False, Confidence.MEDIUM),
        (50, 80, 100, 50, True, Confidence.MEDIUM),
        (15, 50, 100, 20, False, Confidence.MEDIUM),
        (15, 50, 100, 19, False, Confidence.LOW),
        (50, 49, 100, None, False, Confidence.LOW),
        (0, 0, 0, None, False, Confidence.LOW),
    ],
)
def test_confidence_requires_support_coverage_and_pay_disclosure(
    support,
    evaluated,
    population,
    share,
    partial,
    expected,
):
    assert (
        confidence_for(
            support,
            evaluated,
            population,
            disclosure_share=share,
            partial=partial,
        )
        == expected
    )


@pytest.mark.parametrize(
    ("count", "skills", "label", "provisional"),
    [
        (1, ["SQL"], OutlookLabel.COMPETITIVE, True),
        (12, ["SQL"], OutlookLabel.FAVOURABLE, False),
        (31, ["SQL"], OutlookLabel.COMPETITIVE, False),
        (31, ["SQL", "Python", "Excel"], OutlookLabel.HARD_TO_FILL, False),
    ],
)
def test_outlook_tracks_employer_side_activity_only(count, skills, label, provisional):
    postings, batch = evidence(count, skill_labels=skills)
    metrics, coverage = aggregate_market(postings, [batch], as_of=AS_OF)
    result = hiring_outlook(metrics, coverage, Settings())
    assert result.label == label and result.provisional is provisional
    assert "Candidate availability and time-to-hire are unmeasured." in result.reason


@pytest.mark.parametrize(
    "selection",
    [
        {**SELECTION, "finding": "There are 200 candidates and a USD 900,000 salary."},
        {**SELECTION, "demand": "employer"},
    ],
)
def test_synthesis_rejects_unapproved_claims_and_uses_grounded_fallback(selection):
    postings, batch = evidence(3)
    postings = [item.model_copy(update={"company": None}) for item in postings]
    brief, result = report(postings, batch, selection=selection)
    assert result["status"] == RunStatus.PARTIAL
    assert brief.run_notes.synthesis == "deterministic_fallback"
    assert result["errors"][-1] == {
        "stage": "synthesize_brief",
        "kind": "invalid_output",
    }
    assert "900,000" not in result["markdown"]
    assert brief.recommendations.salary_band.maximum == 55_000


def test_unlinked_posting_is_excluded_from_metrics_and_citations():
    postings, batch = evidence(3)
    postings[-1] = postings[-1].model_copy(update={"source_url": None, "sources": []})
    brief, result = report(postings, batch)
    assert result["status"] == RunStatus.PARTIAL
    assert brief.run_notes.postings_unique == 3
    assert brief.run_notes.postings_relevant == brief.run_notes.postings_analysed == 2
    assert brief.metrics.compensation.distribution.median == 45_000
    assert brief.recommendations.salary_band is None
    assert [source.evidence_id for source in brief.sources] == [
        "synthetic:0",
        "synthetic:1",
    ]
    assert (
        "Excluded 1 relevant posting(s) without a linkable source."
        in brief.run_notes.warnings
    )
    assert all(item.confidence == Confidence.LOW for item in brief.insights)


def test_brief_rejects_missing_sources_and_unreconciled_recommendation():
    brief, _ = report(*evidence(3))
    payload = brief.model_dump(mode="json")
    payload["sources"].pop()
    with pytest.raises(ValidationError, match="requires a source"):
        MarketBrief.model_validate(payload)
    payload = brief.model_dump(mode="json")
    payload["recommendations"]["salary_band"]["maximum"] = 60_001
    with pytest.raises(ValidationError, match="match the observed quartiles"):
        MarketBrief.model_validate(payload)
    payload = brief.model_dump(mode="json")
    payload["recommendations"]["top_skills"] = ["R"]
    with pytest.raises(ValidationError, match="recommended skills"):
        MarketBrief.model_validate(payload)


def test_paired_export_is_reproducible_and_preserves_existing_files(tmp_path):
    brief, _ = report(*evidence(3))
    json_path, md_path = export_brief(brief, tmp_path)
    reloaded = MarketBrief.model_validate_json(json_path.read_text(encoding="utf-8"))
    assert md_path.read_text(encoding="utf-8") == render_markdown(reloaded)
    with pytest.raises(FileExistsError):
        export_brief(brief, tmp_path)
    with pytest.raises(ValueError, match="safe directory"):
        export_brief(brief.model_copy(update={"run_id": "../outside"}), tmp_path)


def test_export_cleans_up_its_files_after_a_write_failure(tmp_path, monkeypatch):
    brief, _ = report(*evidence(3))
    open_file = Path.open

    def fail_markdown(path, mode="r", *args, **kwargs):
        if path.name == "brief.md" and mode == "x":
            raise PermissionError("synthetic failure")
        return open_file(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", fail_markdown)
    with pytest.raises(PermissionError, match="synthetic failure"):
        export_brief(brief, tmp_path)
    assert list(tmp_path.iterdir()) == []
