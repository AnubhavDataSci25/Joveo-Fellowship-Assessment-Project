from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage

from src import smoke
from src.config import Settings


def test_missing_credentials_skip_without_starting_clients(monkeypatch, capsys):
    monkeypatch.setattr(smoke, "load_settings", Settings)
    for name in ("ChatGoogleGenerativeAI", "ChatGroq", "check_adzuna"):
        monkeypatch.setattr(smoke, name, Mock(side_effect=AssertionError))

    assert smoke.main(["all"]) == 1
    assert capsys.readouterr().out.count("SKIP") == 3
    smoke.ChatGoogleGenerativeAI.assert_not_called()
    smoke.ChatGroq.assert_not_called()
    smoke.check_adzuna.assert_not_called()


@pytest.mark.parametrize(
    ("provider", "constructor", "options"),
    [
        ("google", "ChatGoogleGenerativeAI", {"method": "json_schema"}),
        ("groq", "ChatGroq", {"method": "json_schema", "strict": True}),
    ],
)
def test_model_checks_tool_call_and_schema_separately(
    monkeypatch, provider, constructor, options
):
    tool_response = AIMessage(
        content="",
        tool_calls=[
            {"name": "echo_status", "args": {"status": "ok"}, "id": "synthetic-call"}
        ],
    )
    model = Mock()
    model.bind_tools.return_value.invoke.return_value = tool_response
    model.with_structured_output.return_value.invoke.return_value = smoke.SmokeReply(
        status="ok"
    )
    monkeypatch.setattr(smoke, constructor, Mock(return_value=model))
    settings = Settings(google_api_key="synthetic-key", groq_api_key="synthetic-key")

    assert smoke.run_provider(provider, settings, "in")
    model.bind_tools.assert_called_once_with([smoke.echo_status])
    model.with_structured_output.assert_called_once_with(smoke.SmokeReply, **options)


def test_unexpected_tool_call_fails(capsys):
    model = SimpleNamespace(
        bind_tools=lambda _: SimpleNamespace(invoke=lambda _: AIMessage(content="ok"))
    )
    assert not smoke.report("tool", lambda: smoke.check_tool_call(model))
    assert "unexpected provider response" in capsys.readouterr().out


@pytest.mark.parametrize("status", [200, 401])
def test_adzuna_reports_status_without_secrets_or_ads(monkeypatch, capsys, status):
    settings = Settings(adzuna_app_id="synthetic-id", adzuna_app_key="synthetic-key")

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "api.adzuna.com"
        assert request.url.path == "/v1/api/jobs/us/search/1"
        assert request.url.params["results_per_page"] == "1"
        assert request.url.params["app_key"] == "synthetic-key"
        return httpx.Response(status, json={"results": [{"id": "synthetic-job"}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        monkeypatch.setattr(smoke.httpx, "get", client.get)
        assert smoke.run_provider("adzuna", settings, "us") == (status == 200)

    output = capsys.readouterr().out
    assert (
        "US search returned 1 posting(s)" if status == 200 else "HTTP 401"
    ) in output
    assert "synthetic" not in output
