from unittest.mock import Mock

import httpx
import pytest
from langchain_core.exceptions import OutputParserException

from src.config import Settings
from src.prompts.intake import INTAKE_V1
from src.prompts.search import SEARCH_PLAN_V1
from src.schemas.common import ErrorKind
from src.schemas.hiring import IntakeResult, SearchPlan
from src.services import llm
from src.services.llm import StructuredCallError, invoke_structured


def test_sdk_native_retries_cannot_bypass_graph_attempt_counts(monkeypatch):
    google, groq = Mock(), Mock()
    monkeypatch.setattr(llm, "ChatGoogleGenerativeAI", google)
    monkeypatch.setattr(llm, "ChatGroq", groq)
    settings = Settings(
        google_api_key="synthetic", groq_api_key="synthetic", max_run_seconds=4
    )
    llm.create_chat_model(settings, "google")
    llm.create_chat_model(settings, "groq")
    assert google.call_args.kwargs["timeout"] == groq.call_args.kwargs["timeout"] == 4
    assert google.call_args.kwargs["max_retries"] == 1
    assert groq.call_args.kwargs["max_retries"] == 0


def test_injected_model_returns_validated_pydantic_data():
    prompt = INTAKE_V1.invoke(
        {
            "raw_request": "Engineer, Texas",
            "clarification_history": "[]",
        }
    )
    model = Mock()
    runnable = model.with_structured_output.return_value
    runnable.invoke.return_value = {
        "request": {"country_code": "US"},
        "missing_fields": ["role", "location"],
        "clarification_questions": ["Which engineering specialty and location?"],
    }
    config = {"tags": ["synthetic"]}
    result = invoke_structured(model, IntakeResult, prompt, config=config)

    assert isinstance(result, IntakeResult)
    assert result.request.country_code == "us"
    assert len(result.missing_fields) == 2
    assert "Engineer, Texas" in prompt.to_messages()[-1].content
    model.with_structured_output.assert_called_once_with(
        IntakeResult, method="json_schema"
    )
    runnable.invoke.assert_called_once_with(prompt, config=config)


@pytest.mark.parametrize("response", [None, "{}", {"target_postings": -1}])
def test_malformed_structured_return_is_rejected(response):
    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = response

    with pytest.raises(StructuredCallError) as error:
        invoke_structured(model, SearchPlan, "Synthetic prompt")
    assert error.value.kind == ErrorKind.INVALID_OUTPUT


@pytest.mark.parametrize(
    ("provider_error", "kind"),
    [
        (OutputParserException("synthetic-private-output"), ErrorKind.INVALID_OUTPUT),
        (httpx.ReadTimeout("synthetic-private-url"), ErrorKind.TRANSIENT),
    ],
)
def test_errors_are_classified_and_sanitized(provider_error, kind):
    model = Mock()
    model.with_structured_output.return_value.invoke.side_effect = provider_error

    with pytest.raises(StructuredCallError) as error:
        invoke_structured(model, SearchPlan, "Synthetic prompt")
    assert error.value.kind == kind
    assert "synthetic-private" not in str(error.value)
    assert error.value.__suppress_context__


def test_search_prompt_renders_constraints_as_data():
    request = '{"role": "Data Analyst", "location": "Austin", "country_code": "us"}'
    prompt = SEARCH_PLAN_V1.invoke(
        {
            "request": request,
            "target_postings": 100,
            "lookback_days": 30,
        }
    )
    messages = prompt.to_messages()
    assert "Preserve the request's country, location" in messages[0].content
    assert request in messages[-1].content
    assert "Configured target: 100" in messages[-1].content
