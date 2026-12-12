"""Construction and schema validation for single model calls."""

from typing import Literal, TypeVar

from google.genai.errors import APIError as GoogleAPIError
from groq import GroqError
from httpx import HTTPError
from langchain_core.exceptions import ModelError, OutputParserException
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import BaseMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langsmith import tracing_context
from pydantic import BaseModel, ValidationError

from src.config import Settings
from src.schemas.common import ErrorKind

ModelProvider = Literal["google", "groq"]
Reply = TypeVar("Reply", bound=BaseModel)
PROVIDER_ERRORS = (GoogleAPIError, GroqError, HTTPError, ModelError)


class StructuredCallError(RuntimeError):
    """Model error with a safe category and no provider payload."""

    def __init__(self, kind: ErrorKind):
        self.kind = kind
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
            timeout=settings.http_timeout_seconds,
            max_retries=0,
        )
    return ChatGroq(
        model=settings.fallback_model,
        api_key=settings.groq_api_key,
        timeout=settings.http_timeout_seconds,
        max_retries=0,
    )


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
    except PROVIDER_ERRORS:
        raise StructuredCallError(ErrorKind.PROVIDER) from None
    raise StructuredCallError(ErrorKind.INVALID_OUTPUT)


def invoke_tool_model(
    model: Runnable[LanguageModelInput, BaseMessage], prompt: LanguageModelInput
) -> BaseMessage:
    try:
        with tracing_context(enabled=False):
            return model.invoke(prompt)
    except PROVIDER_ERRORS:
        raise StructuredCallError(ErrorKind.PROVIDER) from None
