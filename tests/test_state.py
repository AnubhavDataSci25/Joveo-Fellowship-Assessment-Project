import json

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph.message import add_messages

from src.agent.state import initialize_state, merge_batch_results, merge_postings
from src.schemas.common import RunStatus
from src.schemas.postings import NormalizedPosting


def test_initial_state_is_json_serializable_and_isolated():
    first = initialize_state("Data Analyst, Austin", run_id="synthetic-run")
    second = initialize_state("Engineer, Texas")
    assert first["status"] == RunStatus.RUNNING
    assert first["run_id"] != second["run_id"]
    assert first["search_attempt"] == 0
    assert first["clarification_rounds"] == 0
    assert first["request"] is None
    assert first["brief"] is None
    assert json.loads(json.dumps(first)) == first

    first["warnings"].append("Synthetic warning")
    assert second["warnings"] == []


def test_populated_state_round_trips_langgraph_checkpoint_serializer():
    posting = NormalizedPosting.model_validate(
        {
            "evidence_id": "synthetic-1",
            "title": "Data Analyst",
            "provider": "synthetic",
            "query_id": "synthetic-query",
            "retrieved_at": "2026-12-12T00:00:00Z",
        }
    )
    state = initialize_state("Data Analyst, Austin")
    state["postings"] = [posting.model_dump(mode="json")]
    state["messages"] = add_messages([], [HumanMessage("Synthetic input", id="input")])
    serde = JsonPlusSerializer()
    restored = serde.loads_typed(serde.dumps_typed(state))

    assert restored == state
    assert isinstance(restored["messages"][0], HumanMessage)
    assert NormalizedPosting.model_validate(restored["postings"][0]) == posting


def test_postings_upsert_by_stable_id_without_mutating_inputs():
    current = [{"evidence_id": "synthetic-1", "title": "Analyst"}]
    incoming = [
        {"evidence_id": "synthetic-1", "title": "Data Analyst"},
        {"evidence_id": "synthetic-2", "title": "Data Analyst"},
    ]
    assert merge_postings(current, incoming) == incoming
    assert merge_postings(incoming, incoming) == incoming
    assert current[0]["title"] == "Analyst"


def test_batch_retry_replaces_failed_result_without_duplicate_batch_id():
    failed = [{"batch_id": "synthetic-batch", "status": "failed"}]
    complete = [{"batch_id": "synthetic-batch", "status": "complete"}]
    assert merge_batch_results(failed, complete) == complete
    assert merge_batch_results(complete, complete) == complete
    assert failed[0]["status"] == "failed"
