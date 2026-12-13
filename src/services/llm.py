"""Construction and schema validation for single model calls."""

from collections.abc import Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
from typing import Literal, TypeVar

from google.genai.errors import APIError as GoogleAPIError
from groq import GroqError
from httpx import HTTPError
from langchain_core.exceptions import (
    ModelAuthenticationError,
    ModelConnectionError,
    ModelError,
    ModelNotFoundError,
    ModelPermissionDeniedError,
    ModelRateLimitError,
    ModelTimeoutError,
    OutputParserException,
)
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import BaseMessage, SystemMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langsmith import tracing_context
from pydantic import BaseModel, ValidationError

from src.config import ConfigurationError, Settings
from src.schemas.common import ErrorKind
from src.services.budget import RunBudget

ModelProvider = Literal["google", "groq"]
Reply = TypeVar("Reply", bound=BaseModel)
Result = TypeVar("Result")
PROVIDER_ERRORS = (GoogleAPIError, GroqError, HTTPError, ModelError)
FEEDBACK = "The previous reply was invalid. Return the requested schema and preserve the supplied constraints and evidence IDs."


class StructuredCallError(RuntimeError):
    """Model error with a safe category and no provider payload."""

    def __init__(self, kind: ErrorKind, *, retry_after: float | None = None):
        self.kind = kind
        self.retry_after = retry_after
        super().__init__(
            "Model reply failed schema validation."
            if kind == ErrorKind.INVALID_OUTPUT
            else "Model provider call failed."
        )


def create_chat_model(settings: Settings, provider: ModelProvider) -> BaseChatModel:
    """Build only the selected model and validate its credentials."""
    settings.require_credentials(provider)
    if provider == "google":
        return ChatGoogleGenerativeAI(
            model=settings.primary_model,
            api_key=settings.google_api_key,
            vertexai=False,
            timeout=min(settings.http_timeout_seconds, settings.max_run_seconds),
            # Google counts total SDK attempts, and zero selects its defaults.
            max_retries=1,
        )
    return ChatGroq(
        model=settings.fallback_model,
        api_key=settings.groq_api_key,
        timeout=min(settings.http_timeout_seconds, settings.max_run_seconds),
        max_retries=0,
    )


def configured_chat_models(
    settings: Settings,
    provider: ModelProvider,
    *,
    create: Callable[[Settings, ModelProvider], BaseChatModel] = create_chat_model,
) -> tuple[ModelProvider, BaseChatModel, tuple[ModelProvider, BaseChatModel] | None]:
    """Resolve the requested model and its configured alternate."""
    alternate: ModelProvider = "groq" if provider == "google" else "google"
    try:
        model = create(settings, provider)
    except ConfigurationError as primary_error:
        try:
            settings.require_credentials(alternate)
        except ConfigurationError:
            raise primary_error from None
        return alternate, create(settings, alternate), None
    alternate_key = (
        settings.groq_api_key if alternate == "groq" else settings.google_api_key
    )
    fallback = (
        (alternate, create(settings, alternate))
        if alternate_key.get_secret_value()
        else None
    )
    return provider, model, fallback


def provider_failure(exc: Exception, *, depth: int = 0) -> StructuredCallError:
    status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
    response = getattr(exc, "response", None)
    cause = exc.__cause__
    if response is None and cause is not None:
        response = getattr(cause, "response", None)
    if response is not None:
        status = status or getattr(response, "status_code", None)
    if isinstance(
        exc, (ModelAuthenticationError, ModelPermissionDeniedError, ModelNotFoundError)
    ) or status in (401, 403, 404):
        return StructuredCallError(ErrorKind.AUTHENTICATION)
    if isinstance(exc, ModelRateLimitError) or status == 429:
        header = (
            response.headers.get("Retry-After")
            if response is not None and hasattr(response, "headers")
            else None
        )
        delay = None
        if header:
            try:
                delay = float(header)
            except ValueError:
                try:
                    delay = (
                        parsedate_to_datetime(header) - datetime.now(UTC)
                    ).total_seconds()
                except (TypeError, ValueError, OverflowError):
                    pass
        return StructuredCallError(
            ErrorKind.RATE_LIMIT,
            retry_after=max(0.0, delay)
            if delay is not None and isfinite(delay)
            else None,
        )
    if (
        isinstance(exc, (ModelConnectionError, ModelTimeoutError))
        or status == 408
        or (isinstance(status, int) and 500 <= status <= 599)
    ):
        return StructuredCallError(ErrorKind.TRANSIENT)
    if isinstance(exc, HTTPError) and response is None:
        return StructuredCallError(ErrorKind.TRANSIENT)
    if status == 400 and getattr(exc, "code", None) in (
        "json_validate_failed",
        "tool_use_failed",
    ):
        return StructuredCallError(ErrorKind.INVALID_OUTPUT)
    if depth < 2 and isinstance(cause, PROVIDER_ERRORS) and cause is not exc:
        return provider_failure(cause, depth=depth + 1)
    return StructuredCallError(ErrorKind.PROVIDER)


def invoke_structured(
    model: BaseChatModel,
    schema: type[Reply],
    prompt: LanguageModelInput,
    *,
    config: RunnableConfig | None = None,
    strict: bool = False,
) -> Reply:
    """Use native JSON schema and check the returned fields with Pydantic."""
    options = {"strict": True} if strict else {}
    try:
        with tracing_context(enabled=False):
            response = model.with_structured_output(
                schema, method="json_schema", **options
            ).invoke(prompt, config=config)
        if isinstance(response, schema):
            return schema.model_validate(
                response.model_dump(round_trip=True, by_alias=True)
            )
        if isinstance(response, dict):
            return schema.model_validate(response)
    except (OutputParserException, ValidationError):
        raise StructuredCallError(ErrorKind.INVALID_OUTPUT) from None
    except PROVIDER_ERRORS as exc:
        raise provider_failure(exc) from None
    raise StructuredCallError(ErrorKind.INVALID_OUTPUT)


def invoke_tool_model(
    model: Runnable[LanguageModelInput, BaseMessage], prompt: LanguageModelInput
) -> BaseMessage:
    try:
        with tracing_context(enabled=False):
            return model.invoke(prompt)
    except PROVIDER_ERRORS as exc:
        raise provider_failure(exc) from None


def with_feedback(prompt: ChatPromptValue, feedback: str) -> ChatPromptValue:
    if not feedback:
        return prompt
    first, *rest = prompt.to_messages()
    return ChatPromptValue(
        messages=[SystemMessage(f"{first.content}\n{feedback}"), *rest]
    )


class ModelRun:
    """Bounded retries for one graph node using a checkpointed run budget."""

    def __init__(
        self,
        budget: RunBudget,
        stage: str,
        models: list[tuple[str, str | None, BaseChatModel]],
    ):
        self.budget = budget
        self.stage = stage
        self.models = models

    def call(self, operation: Callable[[BaseChatModel, str], Result]) -> Result:
        if self.budget.rate_limited:
            raise StructuredCallError(ErrorKind.RATE_LIMIT)
        models = sorted(self.models, key=lambda item: item[0] != self.budget.preferred)
        failure = StructuredCallError(ErrorKind.AUTHENTICATION)
        for provider, name, model in models:
            if provider in self.budget.disabled:
                continue
            feedback = ""
            for attempt in range(1, self.budget.settings.max_llm_attempts + 1):
                if not self.budget.reserve("model"):
                    raise StructuredCallError(ErrorKind.RUN_BUDGET)
                if name and name not in self.budget.used:
                    self.budget.used.append(name)
                started = self.budget.clock()
                try:
                    result = operation(model, feedback)
                except StructuredCallError as exc:
                    failure = exc
                    self.budget.record(
                        started,
                        stage=self.stage,
                        provider=provider,
                        model=name,
                        attempt=attempt,
                        outcome=exc.kind.value,
                    )
                else:
                    self.budget.record(
                        started,
                        stage=self.stage,
                        provider=provider,
                        model=name,
                        attempt=attempt,
                        outcome="ok",
                    )
                    self.budget.preferred = provider
                    return result

                if failure.kind == ErrorKind.AUTHENTICATION:
                    self.budget.disabled.append(provider)
                if failure.kind == ErrorKind.RATE_LIMIT:
                    delay = failure.retry_after
                    if (
                        delay is not None
                        and delay <= 20
                        and attempt < self.budget.settings.max_llm_attempts
                        and self.budget.available("model", after=delay)
                        and self.budget.wait(delay)
                    ):
                        continue
                    self.budget.rate_limited = True
                    raise failure
                if (
                    failure.kind == ErrorKind.TRANSIENT
                    and attempt < self.budget.settings.max_llm_attempts
                    and self.budget.wait(min(2, 0.25 * 2 ** min(attempt - 1, 3)))
                ):
                    continue
                if failure.kind == ErrorKind.INVALID_OUTPUT and not feedback:
                    feedback = FEEDBACK
                    continue
                break
        raise failure


def structured_step(
    model: BaseChatModel,
    schema: type[Reply],
    prompt: ChatPromptValue,
    *,
    runtime: ModelRun | None,
    validate: Callable[[Reply], Reply] | None = None,
) -> Reply:
    def call(selected: BaseChatModel, feedback: str) -> Reply:
        reply = invoke_structured(selected, schema, with_feedback(prompt, feedback))
        return validate(reply) if validate else reply

    return runtime.call(call) if runtime else call(model, "")
