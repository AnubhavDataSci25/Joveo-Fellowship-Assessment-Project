import pytest

from src.config import ConfigurationError, Settings, load_settings


def test_loads_local_settings_with_environment_precedence(tmp_path, monkeypatch):
    env = tmp_path / ".env"
    env.write_text(
        "TARGET_POSTINGS=75\nMIN_RELEVANT_POSTINGS=25\nGOOGLE_API_KEY=synthetic-file-key",
        encoding="utf-8-sig",
    )
    monkeypatch.delenv("TARGET_POSTINGS", raising=False)
    monkeypatch.delenv("MIN_RELEVANT_POSTINGS", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "synthetic-environment-key")

    settings = load_settings(env)

    assert settings.target_postings == 75
    assert settings.min_relevant_postings == 25
    assert settings.google_api_key.get_secret_value() == "synthetic-environment-key"
    assert "synthetic" not in repr(settings)
    assert "google_api_key" not in settings.model_dump()


def test_missing_credentials_names_only_missing_fields():
    settings = Settings(adzuna_app_id="synthetic-app-id", adzuna_app_key=" ")

    with pytest.raises(
        ConfigurationError, match="^Missing credentials \\(ADZUNA_APP_KEY\\)"
    ):
        settings.require_credentials("adzuna")


@pytest.mark.parametrize(
    ("variable", "value", "expected"),
    [
        ("MAX_SEARCH_RETRIES", "3", "MAX_SEARCH_RETRIES"),
        ("BATCH_SIZE", "synthetic-invalid-input", "BATCH_SIZE"),
        ("MIN_RELEVANT_POSTINGS", "101", "must not exceed TARGET_POSTINGS"),
    ],
)
def test_invalid_settings_report_field_without_input(
    tmp_path, monkeypatch, variable, value, expected
):
    monkeypatch.setenv("TARGET_POSTINGS", "100")
    monkeypatch.setenv(variable, value)

    with pytest.raises(ConfigurationError, match=expected) as error:
        load_settings(tmp_path / ".env")
    assert "synthetic-invalid-input" not in str(error.value)
