"""Deterministic comparison keys and ad identity resolution."""

from collections.abc import Iterable
from datetime import UTC, datetime
from itertools import chain
from unicodedata import normalize
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import HttpUrl

from src.analysis.compensation import normalize_compensation
from src.schemas.postings import NormalizedPosting, PostingSource

TRACKING_PARAMS = frozenset({"fbclid", "gclid", "msclkid"})
GENERIC_PATHS = frozenset({"apply", "careers", "jobs", "search", "index.html"})
POSTING_PARAMS = frozenset(
    {"id", "job", "jobid", "job_id", "requisitionid", "requisition_id"}
)
SKILL_ALIASES = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "sql": "SQL",
    "nosql": "NoSQL",
    "java": "Java",
    "c++": "C++",
    "c#": "C#",
}
Fingerprint = tuple[str, str | None, str, str, str, str, str]


def comparison_key(value: str) -> str:
    return " ".join(normalize("NFKC", value).casefold().split())


def normalize_skills(values: Iterable[str]) -> list[str]:
    normalized: dict[str, str] = {}
    for value in values:
        label = " ".join(normalize("NFKC", value).split())
        if label:
            canonical = SKILL_ALIASES.get(comparison_key(label), label)
            normalized.setdefault(comparison_key(canonical), canonical)
    return list(normalized.values())


def parse_posted_at(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        timestamp = datetime.fromisoformat(value)
        return timestamp.astimezone(UTC) if timestamp.tzinfo is not None else None
    except (ValueError, OverflowError):
        return None


def canonical_url(url: HttpUrl | None) -> str | None:
    if url is None:
        return None
    parts = urlsplit(str(url))
    pairs = sorted(
        (name, value)
        for name, value in parse_qsl(parts.query, keep_blank_values=True)
        if not name.casefold().startswith("utm_")
        and name.casefold() not in TRACKING_PARAMS
    )
    leaf = parts.path.rstrip("/").rsplit("/", 1)[-1].casefold()
    # A site homepage or shared careers page is not a posting identifier.
    if (not leaf or leaf in GENERIC_PATHS) and not any(
        name.casefold() in POSTING_PARAMS and value for name, value in pairs
    ):
        return None
    fragment = "" if parts.fragment.casefold() == "top" else parts.fragment
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(pairs), fragment)
    )


def _fingerprint(posting: NormalizedPosting) -> Fingerprint | None:
    if not (
        posting.company_key
        and posting.location
        and posting.description
        and posting.posted_at
    ):
        return None
    description = comparison_key(posting.description)
    if len(description) < 80:
        return None
    return (
        posting.provider,
        posting.country_code,
        posting.title_key or comparison_key(posting.title),
        posting.company_key,
        comparison_key(posting.location),
        posting.posted_at.date().isoformat(),
        description,
    )


def prepare_posting(posting: NormalizedPosting) -> NormalizedPosting:
    source = PostingSource(
        evidence_id=posting.evidence_id,
        provider=posting.provider,
        country_code=posting.country_code,
        provider_job_id=posting.provider_job_id,
        source_url=posting.source_url,
        query_id=posting.query_id,
        retrieved_at=posting.retrieved_at,
    )
    return posting.model_copy(
        update={
            "title_key": comparison_key(posting.title),
            "company_key": comparison_key(posting.company) if posting.company else None,
            "posted_at": posting.posted_at.astimezone(UTC)
            if posting.posted_at
            else None,
            "compensation": posting.compensation or normalize_compensation(posting),
            "sources": posting.sources or [source],
        }
    )


def merge_evidence(
    existing: Iterable[NormalizedPosting], incoming: Iterable[NormalizedPosting]
) -> tuple[list[NormalizedPosting], int]:
    """Return changed canonical records and count duplicates in the incoming page."""
    records = {item.evidence_id: prepare_posting(item) for item in existing}
    upserts: dict[str, NormalizedPosting] = {}
    by_evidence: dict[str, str] = {}
    by_provider: dict[tuple[str, str | None, str], str] = {}
    by_url: dict[str, str] = {}
    by_fingerprint: dict[Fingerprint, dict[str, None]] = {}

    def index(posting: NormalizedPosting) -> None:
        for source in posting.sources:
            by_evidence.setdefault(source.evidence_id, posting.evidence_id)
            if source.provider_job_id:
                by_provider.setdefault(
                    (source.provider, source.country_code, source.provider_job_id),
                    posting.evidence_id,
                )
            if url := canonical_url(source.source_url):
                by_url.setdefault(url, posting.evidence_id)
        if signature := _fingerprint(posting):
            by_fingerprint.setdefault(signature, {})[posting.evidence_id] = None

    for record in records.values():
        index(record)

    duplicates = 0
    for item in incoming:
        posting = prepare_posting(item)
        stable_key = (posting.provider, posting.country_code, posting.provider_job_id)
        url = canonical_url(posting.source_url)
        match = (
            posting.evidence_id
            if posting.evidence_id in records
            else by_evidence.get(posting.evidence_id)
        )
        if match is None and posting.provider_job_id:
            match = by_provider.get(stable_key)
        if match is None and url:
            match = by_url.get(url)
        if match is None and (signature := _fingerprint(posting)):
            candidates = []
            for candidate in by_fingerprint.get(signature, {}):
                sources = records[candidate].sources
                if posting.provider_job_id and any(
                    source.provider_job_id for source in sources
                ):
                    continue
                if url and any(canonical_url(source.source_url) for source in sources):
                    continue
                candidates.append(candidate)
            if len(candidates) == 1:
                match = candidates[0]
        if match is not None:
            duplicates += 1
            original = records[match]
            sources: dict[tuple[str, str, HttpUrl | None], PostingSource] = {}
            for source in chain(original.sources, posting.sources):
                sources.setdefault(
                    (source.evidence_id, source.query_id, source.source_url), source
                )
            posting = original.model_copy(update={"sources": list(sources.values())})
        records[posting.evidence_id] = upserts[posting.evidence_id] = posting
        index(posting)
    return list(upserts.values()), duplicates
