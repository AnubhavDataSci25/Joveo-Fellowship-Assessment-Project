"""Exercise the real Phase 3 graph with synthetic, scripted model output."""

import json
from unittest.mock import Mock

import pytest
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

import main
from src.agent.graph import MissingClarificationError, build_graph, resume_clarification
from src.agent.state import initialize_state
from src.config import Settings
from src.schemas.common import RunStatus
from src.schemas.hiring import IntakeResult, SearchPlan


def resolved(role="Data Analyst", location="Austin", **constraints):
    return {
        "request": {
            "role": role,
            "location": location,
            "country_code": "us",
            **constraints,
        },
        "missing_fields": [],
        "clarification_questions": [],
    }


def ambiguous(*questions):
    return {
        "request": {"country_code": "us"},
        "missing_fields": ["role", "location"],
        "clarification_questions": list(questions)
        or [
            "What engineering specialty?",
            "Which city in Texas?",
        ],
    }


def plan_reply(role="Data Analyst", location="Austin", **overrides):
    return {
        "title_variants": [role],
        "location": location,
        "country_code": "us",
        "target_postings": 100,
        "lookback_days": 30,
        "rationale": "Synthetic title and search window.",
        **overrides,
    }


def scripted_model(*replies):
    model = Mock()
    calls = []
    sequence = iter(replies)

    def bind(schema, *, method):
        assert method == "json_schema"

        def invoke(prompt):
            calls.append((schema, prompt.to_messages()[-1].content))
            expected_schema, reply = next(sequence)
            assert schema is expected_schema
            return reply

        return RunnableLambda(invoke)

    model.with_structured_output.side_effect = bind
    return model, calls


def thread(name):
    return {"configurable": {"thread_id": name}}


def test_clear_request_reaches_plan_without_interrupt():
    dates = {"start": "2026-12-01", "end": "2026-12-12"}
    filters = {
        "work_mode": "hybrid",
        "seniority": "senior",
        "currency": "USD",
        "date_range": dates,
    }
    model, calls = scripted_model(
        (IntakeResult, resolved(**filters)),
        (SearchPlan, plan_reply(lookback_days=None, target_postings=75, **filters)),
    )
    graph = build_graph(Settings(target_postings=75), model)

    result = graph.invoke(
        initialize_state("Senior Data Analyst in Austin, hybrid"),
        config=thread("clear"),
        version="v2",
    )

    assert result.interrupts == ()
    assert result.value["status"] == RunStatus.PLAN_READY
    assert result.value["search_plan"]["date_range"] == dates
    assert result.value["search_plan"]["target_postings"] == 75
    assert result.value["clarification_history"] == []
    assert result.value["brief"] is None
    assert [schema for schema, _ in calls] == [IntakeResult, SearchPlan]


def test_ambiguous_request_pauses_and_resumes_once_on_same_thread():
    model, calls = scripted_model(
        (IntakeResult, ambiguous()),
        (IntakeResult, resolved("Software Engineer")),
        (SearchPlan, plan_reply("Software Engineer")),
    )
    graph = build_graph(Settings(), model)
    config = thread("ambiguous")
    first = graph.invoke(
        initialize_state("Engineer, Texas", run_id="synthetic-run"),
        config=config,
        version="v2",
    )

    assert first.value["status"] == RunStatus.AWAITING_INPUT
    assert first.interrupts[0].value == {
        "type": "clarification",
        "questions": ["What engineering specialty?", "Which city in Texas?"],
        "round": 1,
    }
    assert graph.get_state(config).next == ("clarify",)
    assert first.value["clarification_rounds"] == 0
    assert len(calls) == 1

    answer = "Software engineering in Austin."
    final = graph.invoke(Command(resume=answer), config=config, version="v2")

    assert final.interrupts == ()
    assert final.value["status"] == RunStatus.PLAN_READY
    assert final.value["run_id"] == "synthetic-run"
    assert final.value["clarification_rounds"] == 1
    assert final.value["clarification_history"] == [
        {"questions": first.interrupts[0].value["questions"], "answer": answer}
    ]
    assert final.value["request"]["role"] == "Software Engineer"
    assert [schema for schema, _ in calls] == [IntakeResult, IntakeResult, SearchPlan]
    assert "Engineer, Texas" in calls[1][1]
    history = json.loads(calls[1][1].split("Clarification exchanges (JSON):\n")[1])
    assert history == final.value["clarification_history"]


def test_vague_answers_trigger_follow_up_then_stop_at_limit():
    follow_up = "Which engineering specialty and Texas city should the search cover?"
    model, calls = scripted_model(
        (IntakeResult, ambiguous()),
        (IntakeResult, ambiguous(follow_up)),
        (IntakeResult, ambiguous(follow_up)),
    )
    graph = build_graph(Settings(max_clarification_rounds=2), model)
    config = thread("vague")
    first = graph.invoke(
        initialize_state("Engineer, Texas"), config=config, version="v2"
    )
    assert first.interrupts[0].value["round"] == 1
    second = graph.invoke(
        Command(resume="Anything technical"), config=config, version="v2"
    )
    assert second.interrupts[0].value["questions"] == [follow_up]
    assert second.interrupts[0].value["round"] == 2
    final = graph.invoke(Command(resume="Somewhere there"), config=config, version="v2")

    assert final.interrupts == ()
    assert final.value["status"] == RunStatus.BLOCKED
    assert final.value["clarification_rounds"] == 2
    assert final.value["missing_fields"] == ["role", "location"]
    assert final.value["search_plan"] is None
    assert "Clarification limit reached" in final.value["warnings"][0]
    assert [schema for schema, _ in calls] == [IntakeResult] * 3


def test_blank_answer_consumes_round_without_another_model_call():
    model, calls = scripted_model((IntakeResult, ambiguous()))
    graph = build_graph(Settings(max_clarification_rounds=1), model)
    config = thread("blank-answer")
    graph.invoke(initialize_state("Engineer, Texas"), config=config, version="v2")

    result = graph.invoke(Command(resume=""), config=config, version="v2")

    assert result.value["clarification_history"][0]["answer"] == ""
    assert result.value["status"] == RunStatus.BLOCKED
    assert len(calls) == 1


def test_empty_request_asks_for_role_and_location_without_using_model():
    model, calls = scripted_model()
    graph = build_graph(Settings(), model)

    result = graph.invoke(
        initialize_state(" "), config=thread("blank-request"), version="v2"
    )

    assert result.value["missing_fields"] == ["role", "location", "country_code"]
    assert len(result.interrupts[0].value["questions"]) == 2
    assert calls == []


def test_threads_remain_isolated_while_one_is_paused():
    model, calls = scripted_model(
        (IntakeResult, ambiguous()),
        (IntakeResult, resolved()),
        (SearchPlan, plan_reply()),
        (IntakeResult, resolved("Software Engineer")),
        (SearchPlan, plan_reply("Software Engineer")),
    )
    graph = build_graph(Settings(), model)
    first_config, second_config = thread("first"), thread("second")
    pending = graph.invoke(
        initialize_state("Engineer, Texas"), config=first_config, version="v2"
    ).interrupts[0]
    with pytest.raises(MissingClarificationError, match="No matching clarification"):
        resume_clarification(
            graph,
            thread("wrong"),
            interrupt_id=pending.id,
            answer="Software Engineer in Austin",
        )
    assert len(calls) == 1
    second = graph.invoke(
        initialize_state("Data Analyst in Austin"), config=second_config, version="v2"
    )
    assert graph.get_state(first_config).next == ("clarify",)
    first = resume_clarification(
        graph,
        first_config,
        interrupt_id=pending.id,
        answer="Software Engineer in Austin",
    )

    assert first.value["search_plan"]["title_variants"] == ["Software Engineer"]
    assert second.value["search_plan"]["title_variants"] == ["Data Analyst"]
    assert graph.get_state(second_config).values["clarification_history"] == []
    with pytest.raises(MissingClarificationError, match="No matching clarification"):
        resume_clarification(
            graph, first_config, interrupt_id=pending.id, answer="Replay of the answer"
        )
    assert len(calls) == 5


@pytest.mark.parametrize(
    "overrides",
    [
        {"location": "Dallas"},
        {"country_code": "gb"},
        {"target_postings": 101},
        {"lookback_days": 60},
        {"work_mode": "remote"},
        {"title_variants": ["Unrelated Role"]},
    ],
)
def test_search_plan_cannot_change_request_scope_or_configured_budget(overrides):
    model, _ = scripted_model(
        (IntakeResult, resolved()), (SearchPlan, plan_reply(**overrides))
    )
    graph = build_graph(Settings(max_llm_attempts=1), model)

    result = graph.invoke(
        initialize_state("Data Analyst in Austin"),
        config=thread("invalid-plan"),
        version="v2",
    )

    assert result.value["status"] == RunStatus.BLOCKED
    assert result.value["search_plan"] is None
    assert result.value["errors"] == [
        {"stage": "plan_search", "kind": "invalid_output"}
    ]


def test_invalid_intake_reply_ends_without_interrupt_or_plan():
    model, calls = scripted_model(
        (IntakeResult, {"synthetic-private-field": "private"})
    )
    graph = build_graph(Settings(max_llm_attempts=1), model)

    result = graph.invoke(
        initialize_state("Engineer, Texas"),
        config=thread("invalid-intake"),
        version="v2",
    )

    assert result.interrupts == ()
    assert result.value["status"] == RunStatus.BLOCKED
    assert result.value["errors"] == [{"stage": "intake", "kind": "invalid_output"}]
    assert result.value["search_plan"] is None
    assert len(calls) == 1


def test_cli_displays_questions_and_resumes_to_plan(monkeypatch, capsys):
    model, calls = scripted_model(
        (IntakeResult, ambiguous()),
        (IntakeResult, resolved("Software Engineer")),
        (SearchPlan, plan_reply("Software Engineer")),
    )
    monkeypatch.setattr(main, "load_settings", Settings)
    monkeypatch.setattr(main, "create_chat_model", Mock(return_value=model))
    answer = Mock(return_value="Software Engineer in Austin")
    monkeypatch.setattr("builtins.input", answer)

    exit_code = main.main(["Engineer, Texas", "--provider", "groq", "--plan-only"])

    out = capsys.readouterr()
    assert exit_code == 0
    assert "Clarification round 1" in out.out
    assert "Which city in Texas?" in out.out
    assert "Search plan ready" in out.out
    assert '"location": "Austin"' in out.out
    assert out.err == ""
    answer.assert_called_once()
    assert main.create_chat_model.call_args.args[1] == "groq"
    assert len(calls) == 3


def test_cli_handles_missing_credentials_without_calling_the_graph(monkeypatch, capsys):
    monkeypatch.setattr(main, "load_settings", Settings)
    monkeypatch.setattr(main, "build_graph", Mock(side_effect=AssertionError))

    assert main.main(["Data Analyst in Austin"]) == 2
    assert "Missing credentials (GOOGLE_API_KEY)" in capsys.readouterr().err
    main.build_graph.assert_not_called()
