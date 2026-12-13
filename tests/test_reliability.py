"""Run bounded provider dispatch with synthetic SDK responses."""

import json
import logging
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.runnables import RunnableLambda

import main
from src.agent.graph import build_graph, resume_clarification
from src.agent.state import initialize_state
from src.config import Settings
from src.schemas.common import ErrorKind, RunStatus
from src.schemas.hiring import IntakeResult, SearchPlan
from src.services.budget import RunBudget
from src.services.llm import ModelRun, StructuredCallError, invoke_structured

REQUEST = {"role": "Data Analyst", "location": "Austin", "country_code": "us"}
INTAKE = {"request": REQUEST, "missing_fields": [], "clarification_questions": []}
PLAN = {
    "title_variants": ["Data Analyst"],
    "location": "Austin",
    "country_code": "us",
    "lookback_days": 30,
    "target_postings": 100,
    "rationale": "Synthetic plan.",
}


def provider_error(status, *, retry_after=None):
    headers = {"Retry-After": retry_after} if retry_after is not None else {}
    request = httpx.Request("POST", "https://example.test/private?key=synthetic-secret")
    response = httpx.Response(
        status, request=request, headers=headers, text="synthetic-private-body"
    )
    return httpx.HTTPStatusError("synthetic-secret", request=request, response=response)


def fake(handler):
    model = Mock()
    model.with_structured_output.side_effect = lambda schema, **_: RunnableLambda(
        lambda prompt: handler(schema, prompt)
    )
    return model


def invoke(
    graph, raw_request="Data Analyst in Austin", thread_id="fixture", *, run_id=None
):
    return graph.invoke(
        initialize_state(raw_request, run_id=run_id),
        config={"configurable": {"thread_id": thread_id}},
        version="v2",
    )


def test_both_providers_fail_cleanly_and_logs_exclude_secrets(caplog):
    primary = fake(Mock(side_effect=provider_error(401)))
    secondary = fake(Mock(side_effect=provider_error(503)))
    graph = build_graph(
        Settings(max_llm_attempts=1),
        primary,
        provider="google",
        fallback_model=("groq", secondary),
    )
    with caplog.at_level(logging.INFO, logger="talent_scout.events"):
        state = invoke(graph).value
    assert state["status"] == RunStatus.BLOCKED
    assert state["errors"] == [{"stage": "intake", "kind": "transient"}]
    assert state["run_budget"]["model_calls"] == 2
    assert state["run_budget"]["unavailable_providers"] == ["google"]
    events = [json.loads(record.message) for record in caplog.records]
    assert [(event["provider"], event["outcome"]) for event in events] == [
        ("google", "authentication"),
        ("groq", "transient"),
    ]
    assert all(
        event["duration_ms"] >= 0 and event["stage"] == "intake" for event in events
    )
    assert (
        "synthetic-secret" not in caplog.text
        and "synthetic-private-body" not in caplog.text
    )


def test_invalid_schema_retries_with_feedback_then_falls_back_and_stays_there():
    prompts = []

    def malformed(schema, prompt):
        assert schema is IntakeResult
        prompts.append(prompt.to_messages()[0].content)
        return {"unsupported": "synthetic"}

    primary = fake(malformed)
    secondary = fake(lambda schema, _: INTAKE if schema is IntakeResult else PLAN)
    graph = build_graph(
        Settings(), primary, provider="google", fallback_model=("groq", secondary)
    )
    state = invoke(graph).value
    assert state["status"] == RunStatus.PLAN_READY
    assert len(prompts) == 2
    assert "The previous reply was invalid" in prompts[1]
    assert state["run_budget"]["model_calls"] == 4
    assert state["run_budget"]["preferred_provider"] == "groq"


def test_rate_limit_respects_retry_after_and_never_switches_providers():
    primary = Mock()
    primary.with_structured_output.return_value.invoke.side_effect = [
        provider_error(429, retry_after="3"),
        provider_error(429, retry_after="900"),
    ]
    alternate = Mock()
    sleep = Mock()
    budget = RunBudget(Settings(), {}, "fixture", clock=lambda: 0, sleep=sleep)
    run = ModelRun(
        budget,
        "intake",
        [("google", "primary", primary), ("groq", "fallback", alternate)],
    )

    def attempt(model, _):
        return invoke_structured(model, IntakeResult, "Synthetic")

    with pytest.raises(StructuredCallError) as caught:
        run.call(attempt)
    assert caught.value.kind == ErrorKind.RATE_LIMIT
    assert budget.snapshot()["model_rate_limited"]
    with pytest.raises(StructuredCallError):
        run.call(attempt)
    sleep.assert_called_once_with(3.0)
    assert budget.counts["model"] == 2
    alternate.with_structured_output.assert_not_called()


def test_active_time_budget_prevents_a_second_model_attempt():
    clock = Mock(side_effect=[0, 3])
    budget = RunBudget(
        Settings(max_run_seconds=5, http_timeout_seconds=3),
        {},
        "fixture",
        clock=clock,
    )
    run = ModelRun(budget, "intake", [("google", "primary", Mock())])
    operation = Mock(side_effect=StructuredCallError(ErrorKind.INVALID_OUTPUT))
    with pytest.raises(StructuredCallError) as caught:
        run.call(operation)
    assert caught.value.kind == ErrorKind.RUN_BUDGET
    operation.assert_called_once()
    assert budget.active == 3


def test_model_budget_is_checkpointed_and_isolated_across_interrupt_threads():
    def answer(schema, prompt):
        if schema is SearchPlan:
            return PLAN
        text = prompt.to_messages()[-1].content
        if "Engineer, Texas" in text and text.endswith("[]"):
            return {
                "request": {"country_code": "us"},
                "missing_fields": ["role", "location"],
                "clarification_questions": ["Which role and city?"],
            }
        return INTAKE

    graph = build_graph(
        Settings(max_run_model_calls=2), fake(answer), provider="google"
    )
    pending = invoke(graph, "Engineer, Texas", "waiting")
    assert pending.value["run_budget"]["model_calls"] == 1
    other = invoke(graph, thread_id="other")
    assert other.value["status"] == RunStatus.PLAN_READY
    assert other.value["run_budget"]["model_calls"] == 2
    resumed = resume_clarification(
        graph,
        {"configurable": {"thread_id": "waiting"}},
        interrupt_id=pending.interrupts[0].id,
        answer="Data Analyst, Austin",
    )
    assert resumed.value["status"] == RunStatus.BLOCKED
    assert resumed.value["errors"] == [{"stage": "plan_search", "kind": "run_budget"}]
    assert resumed.value["run_budget"]["model_calls"] == 2
    assert len(resumed.value["clarification_history"]) == 1


def test_cli_uses_configured_fallback_and_emits_only_sanitized_events(
    monkeypatch, capsys
):
    primary = fake(Mock(side_effect=provider_error(401)))
    secondary = fake(lambda schema, _: INTAKE if schema is IntakeResult else PLAN)
    monkeypatch.setattr(
        main,
        "load_settings",
        lambda: Settings(
            google_api_key="synthetic-google-key", groq_api_key="synthetic-groq-key"
        ),
    )
    monkeypatch.setattr(
        main,
        "create_chat_model",
        lambda _, provider: primary if provider == "google" else secondary,
    )
    assert main.main(["Data Analyst in Austin", "--plan-only", "--log-events"]) == 0
    output = capsys.readouterr()
    assert "Search plan ready" in output.out
    events = [json.loads(line) for line in output.err.splitlines()]
    assert [event["provider"] for event in events] == ["google", "groq", "groq"]
    assert (
        "synthetic-secret" not in output.err and "synthetic-groq-key" not in output.err
    )
