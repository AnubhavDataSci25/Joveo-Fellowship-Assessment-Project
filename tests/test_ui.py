"""Streamlit reruns backed by the compiled graph and synthetic providers."""

import json
from pathlib import Path
from unittest.mock import Mock

import httpx
import pytest
from streamlit.testing.v1 import AppTest
from test_collection import collection_graph, row

from src.schemas.brief import MarketBrief
from src.ui import session
from src.utils.export import render_markdown, serialize_brief

APP = Path(__file__).parents[1] / "app.py"
RUN_KEY = "talent_scout_run"


def fixture_run(_, provider, request, *, review_plan, mode="complete", calls=None):
    rows = [
        {
            **row(index),
            "company": {"display_name": f"Synthetic Employer {index}"},
            "description": f"Requires SQL. Salary: USD {rate} per year.",
        }
        for index, rate in enumerate([40_000, 60_000, 100_000], 1)
    ]
    response = {
        "complete": httpx.Response(200, json={"results": rows, "count": 3}),
        "empty": httpx.Response(200, json={"results": [], "count": 0}),
        "blocked": httpx.Response(401, text="synthetic-credential-never-display"),
    }[mode]

    def fetch(http_request):
        if calls is not None:
            calls.append(http_request.url.path)
        return response

    def extract(prompt):
        ads = json.loads(
            prompt.to_messages()[-1].content.split("Postings JSON: ", 1)[1]
        )
        return {
            "batch_id": "batch-0001",
            "analysed_ids": [item["evidence_id"] for item in ads],
            "status": "complete",
            "observations": [
                {
                    "evidence_id": item["evidence_id"],
                    "relevant": True,
                    "reason": "Synthetic review",
                    "required_skills": ["SQL"],
                }
                for item in ads
            ],
        }

    def select(_):
        return {
            "demand": "recency",
            "compensation": "quartiles",
            "skills": "leading_skill",
            "summary_focus": "compensation",
        }

    client = httpx.Client(transport=httpx.MockTransport(fetch))
    graph, _ = collection_graph(
        client,
        target=3,
        extract=extract,
        select_brief=select,
        clarify="Engineer" in request,
        review_plan=review_plan,
        aliases=("Analytics Analyst",),
    )
    return session.begin_run(graph, request, client=client)


def test_clear_ui_shows_validated_report_and_reruns_do_not_fetch(monkeypatch):
    calls = []
    starter = Mock(
        side_effect=lambda *args, **kwargs: fixture_run(*args, **kwargs, calls=calls)
    )
    monkeypatch.setattr(session, "start_browser_run", starter)
    app = AppTest.from_file(APP, default_timeout=20).run()
    app.run()
    starter.assert_not_called()
    app.text_area[0].set_value("Data Analyst in Austin")
    app.button[0].click().run()
    assert not app.exception
    assert app.success[0].value == "Brief ready"
    run = app.session_state[RUN_KEY]
    brief = MarketBrief.model_validate(run.result.value["brief"])
    assert brief.run_notes.postings_relevant == 3
    assert app.metric[2].value == "3"
    assert len(app.get("plotly_chart")) == 3
    assert len(app.get("download_button")) == 2
    assert MarketBrief.model_validate_json(serialize_brief(brief)) == brief
    assert render_markdown(brief) == run.result.value["markdown"]
    assert "example.test/1" in str(app.dataframe[0].value)
    app.run()
    assert len(calls) == 1
    starter.assert_called_once()


def test_clarification_and_plan_review_survive_reruns_and_sessions_are_isolated(
    monkeypatch,
):
    calls = []
    monkeypatch.setattr(
        session,
        "start_browser_run",
        lambda *args, **kwargs: fixture_run(*args, **kwargs, calls=calls),
    )
    first = AppTest.from_file(APP, default_timeout=20).run()
    second = AppTest.from_file(APP, default_timeout=20).run()
    first.text_area[0].set_value("Engineer, Texas")
    first.checkbox[0].check()
    first.button[0].click().run()
    paused = first.session_state[RUN_KEY]
    thread = paused.config["configurable"]["thread_id"]
    assert paused.result.interrupts[0].value["type"] == "clarification"
    first.run()
    assert first.session_state[RUN_KEY].graph is paused.graph
    assert calls == []
    assert second.text_area[0].label == "Role and location"
    second.text_area[0].set_value("Data Analyst in Austin")
    second.button[0].click().run()
    assert not second.exception
    assert second.session_state[RUN_KEY].config["configurable"]["thread_id"] != thread
    assert len(calls) == 1

    first.text_area[0].set_value("Data Analyst in Austin")
    first.button[1].click().run()
    review = first.session_state[RUN_KEY]
    assert review.config["configurable"]["thread_id"] == thread
    assert review.result.interrupts[0].value["type"] == "plan_approval"
    assert len(calls) == 1
    first.multiselect[0].set_value([])
    first.button[1].click().run()
    assert not first.exception
    completed = first.session_state[RUN_KEY]
    assert completed.config["configurable"]["thread_id"] == thread
    assert completed.result.value["plan_approved"] is True
    assert completed.result.value["search_plan"]["title_variants"] == ["Data Analyst"]
    assert len(calls) == 2
    assert second.session_state[RUN_KEY].result.value["clarification_history"] == []
    first.button[0].click().run()
    assert first.text_area[0].label == "Role and location"
    assert len(calls) == 2
    first.text_area[0].set_value("Data Analyst in Austin")
    first.button[0].click().run()
    assert first.session_state[RUN_KEY].config["configurable"]["thread_id"] != thread
    assert len(calls) == 3


@pytest.mark.parametrize("mode", ["empty", "blocked"])
def test_sparse_and_blocked_ui_states_hide_unavailable_data(monkeypatch, mode):
    monkeypatch.setattr(
        session,
        "start_browser_run",
        lambda *args, **kwargs: fixture_run(*args, **kwargs, mode=mode),
    )
    app = AppTest.from_file(APP, default_timeout=20).run()
    app.text_area[0].set_value("Data Analyst in Austin")
    app.button[0].click().run()
    assert not app.exception
    assert not app.get("plotly_chart")
    if mode == "blocked":
        assert app.error[0].value == "Run blocked"
        assert not app.get("download_button")
        assert "synthetic-credential" not in str(app)
    else:
        assert app.warning[0].value == "Partial brief"
        assert len(app.get("download_button")) == 2
        assert any("no usable annualized pay" in info.value for info in app.info)


def test_plan_approval_rejects_out_of_scope_fields_before_transport():
    calls = []
    run = fixture_run(
        None, "google", "Data Analyst in Austin", review_plan=True, calls=calls
    )
    pending = run.result.interrupts[0]
    run.resume(
        interrupt_id=pending.id,
        kind="plan_approval",
        response={"title_variants": ["Data Analyst"], "location": "Dallas"},
    )
    assert run.result.value["status"] == "blocked"
    assert not run.result.value["plan_approved"]
    assert not calls
