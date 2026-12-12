"""Budget and reconstruct isolated extraction batches."""

import json
from collections.abc import Iterable

from src.agent.state import BatchInput
from src.schemas.hiring import HiringRequest
from src.schemas.postings import NormalizedPosting

PROMPT_RESERVE = 1900
REPLY_TOKENS_PER_POSTING = 210
METADATA_CHARS = 240


def compact_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _estimate(serialized: str) -> int:
    # A portable proxy, with reserves for the schema, framing, and generated fields.
    return (len(serialized.encode("utf-8")) + 1) // 2


def request_context(request: HiringRequest) -> dict:
    return {
        key: value[:METADATA_CHARS] if isinstance(value, str) else value
        for key, value in request.model_dump(mode="json", exclude_none=True).items()
    }


def posting_payload(
    posting: NormalizedPosting, description_limit: int | None = None
) -> dict:
    compensation = posting.compensation
    return {
        "evidence_id": posting.evidence_id,
        "title": posting.title[:METADATA_CHARS],
        "company": posting.company[:METADATA_CHARS] if posting.company else None,
        "location": posting.location[:METADATA_CHARS] if posting.location else None,
        "posted_at": posting.posted_at.isoformat() if posting.posted_at else None,
        "description": (posting.description or "")[:description_limit],
        "pay_provenance": compensation.provenance.value if compensation else "unknown",
        "disclosed_pay": compensation.disclosure.model_dump(mode="json")
        if compensation and compensation.disclosure
        else None,
    }


def _posting_cost(payload: dict) -> int:
    return _estimate(compact_json(payload) + ",") + REPLY_TOKENS_PER_POSTING


def _fit_description(posting: NormalizedPosting, budget: int) -> int | None:
    if _posting_cost(posting_payload(posting, 0)) > budget:
        return None
    low, high = 0, len(posting.description or "")
    while low < high:
        middle = (low + high + 1) // 2
        if _posting_cost(posting_payload(posting, middle)) <= budget:
            low = middle
        else:
            high = middle - 1
    return low


def prepare_batch_inputs(
    postings: Iterable[NormalizedPosting],
    request: HiringRequest,
    *,
    batch_size: int,
    budget: int,
) -> list[BatchInput]:
    overhead = PROMPT_RESERVE + _estimate(compact_json(request_context(request)))
    batches: list[BatchInput] = []

    def new_batch() -> BatchInput:
        return {
            "batch_id": f"batch-{len(batches) + 1:04}",
            "posting_ids": [],
            "description_limits": {},
            "truncated_ids": [],
            "estimated_tokens": overhead,
            "over_budget": False,
        }

    batch = new_batch()
    seen: set[str] = set()
    for posting in postings:
        evidence_id = posting.evidence_id
        if evidence_id in seen:
            continue
        seen.add(evidence_id)
        cost = _posting_cost(posting_payload(posting))
        if batch["posting_ids"] and (
            len(batch["posting_ids"]) >= min(batch_size, 200)
            or batch["estimated_tokens"] + cost > budget
        ):
            batches.append(batch)
            batch = new_batch()

        batch["posting_ids"].append(evidence_id)
        if any(
            len(value or "") > METADATA_CHARS
            for value in (posting.title, posting.company, posting.location)
        ):
            batch["truncated_ids"].append(evidence_id)
        if overhead + cost > budget:
            limit = _fit_description(posting, budget - overhead)
            if limit is None:
                batch["over_budget"] = True
                batch["estimated_tokens"] = overhead + _posting_cost(
                    posting_payload(posting, 0)
                )
                batches.append(batch)
                batch = new_batch()
                continue
            batch["description_limits"][evidence_id] = limit
            if evidence_id not in batch["truncated_ids"]:
                batch["truncated_ids"].append(evidence_id)
            cost = _posting_cost(posting_payload(posting, limit))
        batch["estimated_tokens"] += cost

    if batch["posting_ids"]:
        batches.append(batch)
    return batches
