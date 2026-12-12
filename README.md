# Talent Market Scout

A Joveo Fellowship project to turn a hiring request into a talent market brief backed by job ads. The repository includes provider readiness checks, validated data contracts and the typed state that will drive the workflow.

## Windows setup

From the repository root in PowerShell, create and activate a Python 3.11 environment and install the pinned dependencies.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
```

If the launcher cannot find Python 3.11, run `python --version` and use `python -m venv .venv` if it reports 3.11. If activation is unavailable, use `.\.venv\Scripts\python.exe` in place of `python` in the remaining commands.

## Local checks

```powershell
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
```

The tests use synthetic responses and do not need API accounts.

## Live provider checks

Copy `.env.example` to `.env` if one does not exist. Edit `.env` locally and set `GOOGLE_API_KEY`, `GROQ_API_KEY`, `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` for the providers you want to check. Use credentials from a free-tier project or organization. Process environment variables take precedence over the file.

```powershell
python -m src.smoke all --adzuna-country in
python -m src.smoke adzuna --adzuna-country us
```

Use `google`, `groq` or `adzuna` to check one provider. Each model is checked with one tool-call request and a separate native JSON-schema request parsed by Pydantic. Adzuna checks one search page for the selected country and requests at most one ad. The command emits check results and counts without retaining listings. Missing credentials skip that provider. A skipped or failed check causes a nonzero exit code.

See [Phase 1 progress](docs/PROGRESS.md) for documented provider coverage, terms, and account checks still pending.

See [Phase 2 progress](docs/PROGRESS.md#phase-2--typed-state-schemas-and-service-abstractions) for the state fields, reducer behavior and provider helper.
