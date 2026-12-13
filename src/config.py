"""Load and validate local settings without including values in error messages."""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal, Self

from dotenv import dotenv_values
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PositiveInt,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

Provider = Literal["google", "groq", "adzuna"]

CREDENTIALS = {
    "google": ("google_api_key",),
    "groq": ("groq_api_key",),
    "adzuna": ("adzuna_app_id", "adzuna_app_key"),
}


class ConfigurationError(ValueError):
    """Configuration could not be loaded safely."""


class Settings(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, hide_input_in_errors=True)

    google_api_key: SecretStr = Field(default=SecretStr(""), exclude=True, repr=False)
    groq_api_key: SecretStr = Field(default=SecretStr(""), exclude=True, repr=False)
    adzuna_app_id: SecretStr = Field(default=SecretStr(""), exclude=True, repr=False)
    adzuna_app_key: SecretStr = Field(default=SecretStr(""), exclude=True, repr=False)
    primary_model: str = Field(default="gemini-3.1-flash-lite", min_length=1)
    fallback_model: str = Field(default="openai/gpt-oss-20b", min_length=1)
    target_postings: PositiveInt = 100
    min_relevant_postings: PositiveInt = 30
    max_search_retries: int = Field(default=2, ge=0, le=2)
    max_clarification_rounds: PositiveInt = 2
    initial_lookback_days: PositiveInt = 30
    batch_size: PositiveInt = 25
    batch_token_budget: int = Field(default=8000, ge=3000)
    max_batch_concurrency: PositiveInt = 2
    max_tool_calls_per_search: PositiveInt = 8
    http_timeout_seconds: PositiveInt = 20
    max_http_attempts: PositiveInt = 3
    max_llm_attempts: PositiveInt = 2
    max_run_model_calls: PositiveInt = 50
    max_run_http_calls: PositiveInt = 24
    max_run_seconds: PositiveInt = 180
    outlook_min_recent: PositiveInt = 10
    outlook_high_recent: PositiveInt = 30
    outlook_min_employers: PositiveInt = 3
    enable_plan_approval: bool = False

    @field_validator(
        "google_api_key",
        "groq_api_key",
        "adzuna_app_id",
        "adzuna_app_key",
        mode="before",
    )
    @classmethod
    def strip_credentials(cls, value: object) -> object:
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        return value.strip() if isinstance(value, str) else value

    @model_validator(mode="after")
    def check_posting_thresholds(self) -> Self:
        if self.min_relevant_postings > self.target_postings:
            raise ValueError("MIN_RELEVANT_POSTINGS must not exceed TARGET_POSTINGS")
        if self.outlook_high_recent <= self.outlook_min_recent:
            raise ValueError("OUTLOOK_HIGH_RECENT must exceed OUTLOOK_MIN_RECENT")
        return self

    def require_credentials(self, provider: Provider) -> None:
        missing = [
            name.upper()
            for name in CREDENTIALS[provider]
            if not getattr(self, name).get_secret_value()
        ]
        if missing:
            raise ConfigurationError(f"Missing credentials ({', '.join(missing)}).")


def load_settings(
    env_file: Path = Path(".env"), *, defaults: Mapping[str, object] | None = None
) -> Settings:
    """Read a local file, with process environment variables taking precedence."""
    try:
        values = dotenv_values(env_file, interpolate=False, encoding="utf-8-sig")
    except (OSError, UnicodeError):
        raise ConfigurationError("Could not read the local .env file.") from None

    settings = {}
    for name in Settings.model_fields:
        key = name.upper()
        value = os.environ.get(key, values.get(key, (defaults or {}).get(key)))
        if value is not None:
            settings[name] = value

    try:
        return Settings.model_validate(settings)
    except ValidationError as exc:
        details = [
            (".".join(map(str, error["loc"])).upper() or "SETTINGS")
            + f" ({error['msg']})"
            for error in exc.errors(include_input=False, include_context=False)
        ]
        raise ConfigurationError(
            f"Invalid configuration. {', '.join(details)}."
        ) from None
