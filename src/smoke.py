"""Opt-in live checks for Phase 1. Run from the repository root."""

import argparse
import logging
from collections.abc import Callable

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langsmith import tracing_context
from pydantic import BaseModel, ConfigDict

from src.config import (
    CREDENTIALS,
    ConfigurationError,
    Provider,
    Settings,
    load_settings,
)


class SmokeReply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: str


class SmokeCheckError(ValueError):
    """The provider returned an unexpected response."""


@tool
def echo_status(status: str) -> str:
    """Echo the supplied status as a local readiness check."""
    return status


def check_tool_call(model: BaseChatModel) -> str:
    reply = model.bind_tools([echo_status]).invoke(
        "Call the echo_status tool exactly once with status set to ok."
    )
    if reply.invalid_tool_calls or len(reply.tool_calls) != 1:
        raise SmokeCheckError
    call = reply.tool_calls[0]
    if call["name"] != echo_status.name or call["args"] != {"status": "ok"}:
        raise SmokeCheckError
    echo_status.invoke(call["args"])
    return "received and executed the expected local tool call"


def check_structured_output(model: BaseChatModel, *, strict: bool) -> str:
    options = {"strict": True} if strict else {}
    reply = model.with_structured_output(
        SmokeReply, method="json_schema", **options
    ).invoke("Set the status field to ok.")
    if not isinstance(reply, SmokeReply) or reply.status != "ok":
        raise SmokeCheckError
    return "validated the Pydantic reply"


def check_adzuna(settings: Settings, country: str) -> str:
    response = httpx.get(
        f"https://api.adzuna.com/v1/api/jobs/{country}/search/1",
        params={
            "app_id": settings.adzuna_app_id.get_secret_value(),
            "app_key": settings.adzuna_app_key.get_secret_value(),
            "results_per_page": 1,
            "what": "data analyst",
        },
        headers={"Accept": "application/json"},
        timeout=settings.http_timeout_seconds,
    )
    response.raise_for_status()
    payload = response.json()
    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise SmokeCheckError
    results = payload["results"]
    if len(results) > 1 or any(
        not isinstance(job, dict) or not job.get("id") for job in results
    ):
        raise SmokeCheckError
    return f"{country.upper()} search returned {len(results)} posting(s)"


def report(label: str, check: Callable[[], str]) -> bool:
    try:
        detail = check()
    except SmokeCheckError:
        print(f"FAIL {label} (unexpected provider response)")
    except httpx.HTTPStatusError as exc:
        print(f"FAIL {label} (HTTP {exc.response.status_code})")
    # This CLI boundary reports only the class even for SDK-specific exceptions.
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL {label} ({type(exc).__name__})")
    else:
        print(f"PASS {label} ({detail})")
        return True
    return False


def run_provider(provider: Provider, settings: Settings, country: str) -> bool:
    try:
        settings.require_credentials(provider)
    except ConfigurationError as exc:
        print(f"SKIP {provider} ({exc})")
        return False

    if provider == "adzuna":
        return report(provider, lambda: check_adzuna(settings, country))

    options = {"timeout": settings.http_timeout_seconds, "max_retries": 0}
    if provider == "google":
        model = ChatGoogleGenerativeAI(
            model=settings.primary_model,
            api_key=settings.google_api_key,
            vertexai=False,
            **options,
        )
    else:
        model = ChatGroq(
            model=settings.fallback_model,
            api_key=settings.groq_api_key,
            **options,
        )
    tool_ok = report(f"{provider} tool calling", lambda: check_tool_call(model))
    schema_ok = report(
        f"{provider} structured output",
        lambda: check_structured_output(model, strict=provider == "groq"),
    )
    return tool_ok and schema_ok


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("provider", choices=[*CREDENTIALS, "all"])
    parser.add_argument("--adzuna-country", choices=["in", "us"], default="in")
    args = parser.parse_args(argv)

    try:
        settings = load_settings()
    except ConfigurationError as exc:
        print(f"FAIL configuration ({exc})")
        return 1

    results = []
    providers = CREDENTIALS if args.provider == "all" else [args.provider]
    previous_log_level = logging.root.manager.disable
    logging.disable(logging.CRITICAL)
    try:
        with tracing_context(enabled=False):
            for provider in providers:
                try:
                    results.append(
                        run_provider(provider, settings, args.adzuna_country)
                    )
                except Exception as exc:  # noqa: BLE001 - redact SDK setup errors, too
                    print(f"FAIL {provider} setup ({type(exc).__name__})")
                    results.append(False)
    finally:
        logging.disable(previous_log_level)
    return 0 if all(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
