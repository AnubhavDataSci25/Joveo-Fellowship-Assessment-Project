# Talent Market Scout

A Joveo Fellowship project that turns a hiring request into a talent market brief backed by job ads. The CLI clarifies requests, collects Adzuna postings, and can analyse them and export an evidence-linked brief.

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

## Run the search and analysis CLI

Set `GOOGLE_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` in your local `.env` or shell environment. Use free-tier credentials for the following commands.

```powershell
python main.py "Data Analyst in Austin, Texas, United States"
python main.py "Engineer, Texas"
python main.py "Data Analyst in Bengaluru, India" --plan-only
```

Answer any clarification questions in the same terminal. If required details are still missing after `MAX_CLARIFICATION_ROUNDS`, the CLI exits with the missing fields. To use Groq, set `GROQ_API_KEY` and pass `--provider groq`. The `--plan-only` option prints the validated plan and needs only the selected model's credentials.

Collection reports fetched rows, unique ads, and relevant ads. A partial result identifies sparse coverage or an interrupted search and preserves what was retrieved. An authentication failure with no evidence exits as blocked. Search state lives in memory for the life of the CLI process. See the [graph and state lifecycle](docs/ARCHITECTURE.md) and [Adzuna API terms](https://developer.adzuna.com/docs/terms_of_service).

Use `--analyse` when your data source and account allow the selected model provider to process the posting excerpts. This mode shows review coverage, annual salary quartiles for one currency when available, and the most frequent extracted skills.

```powershell
python main.py "Data Analyst in Austin, Texas, United States" --analyse
```

`BATCH_SIZE` and `BATCH_TOKEN_BUDGET` limit each extraction batch. The token estimate includes allowances for prompt framing, schema and output. A failed batch is reported as partial coverage and successful results remain available.

Use `--brief` for the full analysis and Markdown brief. The same data-source permissions as `--analyse` apply. Adding `--output-dir` saves `brief.json` and `brief.md` together in a new directory named for the run.

```powershell
python main.py "Data Analyst in Austin, Texas, United States" --brief --output-dir artifacts
```

The brief shows confidence, supporting source IDs, and a directional outlook for the sampled employer activity. A sparse search can produce a provisional outlook and a null salary band. See the [brief policies](docs/ARCHITECTURE.md#brief-synthesis-and-export).

### Reliability and manual verification

Use `--log-events` to see JSON events on stderr while keeping report output on stdout. Events include the node, provider, attempt, elapsed time, and outcome. If both model keys are configured, the CLI can fall back from the selected model after bounded retries. Exhausted model quota stops further model calls for that run.

The default run allows 50 model attempts, 24 Adzuna HTTP attempts, and 180 seconds of provider work and retry waits. Set `MAX_RUN_MODEL_CALLS`, `MAX_RUN_HTTP_CALLS`, and `MAX_RUN_SECONDS` in `.env` to use smaller limits or match your plan. Time spent answering clarification questions is outside this budget.

```powershell
# Verify clarification and search planning.
python main.py "Engineer, Texas" --plan-only --log-events

# Verify a complete evidence-linked brief when source terms permit model processing.
python main.py "Data Analyst in Austin, Texas, United States" --brief --output-dir artifacts --log-events
```

The normal test suite uses synthetic responses. To opt into the small live test, use configured free-tier credentials and confirm that your data access permits sending excerpts to the selected provider.

```powershell
$env:TALENT_SCOUT_LIVE_TESTS = "1"
python -m pytest -q tests/test_live.py
Remove-Item Env:TALENT_SCOUT_LIVE_TESTS
```

## Streamlit demo

Install the pinned dependencies, configure the model and Adzuna credentials, then start the app on loopback.

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

- Submit a clear role and location to see the brief, employer and skill charts, and compensation evidence.
- Try `Engineer, Texas` to see clarification. Answer in the same tab and continue.
- Enable **Review the search plan before collection** to pause before Adzuna search. Keep the requested title and select which of the proposed aliases to include. `ENABLE_PLAN_APPROVAL=true` also enables this review for all UI runs.
- Download the validated JSON and its matching Markdown from the completed or partial brief. **New run** starts a fresh thread.

The server also accepts flat Streamlit secret keys such as `GOOGLE_API_KEY`, `GROQ_API_KEY`, `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY` in the ignored `.streamlit/secrets.toml`. Browser sessions hold independent in-memory checkpoints. Closing or reloading the browser session can discard its checkpoint.

The demo runs locally. Cloud deployment and live provider checks are pending. Use the configured accounts only for permitted model processing of excerpts. [Streamlit session state](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state) · [Adzuna API terms](https://developer.adzuna.com/docs/terms_of_service)

## Live provider checks

Copy `.env.example` to `.env` if one does not exist. Edit `.env` locally and set `GOOGLE_API_KEY`, `GROQ_API_KEY`, `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` for the providers you want to check. Use credentials from a free-tier project or organization. Process environment variables take precedence over the file.

```powershell
python -m src.smoke all --adzuna-country in
python -m src.smoke adzuna --adzuna-country us
```

Use `google`, `groq` or `adzuna` to check one provider. Each model is checked with one tool-call request and a separate native JSON-schema request parsed by Pydantic. Adzuna checks one search page for the selected country and requests at most one ad. The command emits check results and counts without retaining listings. Missing credentials skip that provider. A skipped or failed check causes a nonzero exit code.

See [Phase 1 progress](docs/PROGRESS.md) for documented provider coverage, terms, and account checks still pending.

See [Phase 2 progress](docs/PROGRESS.md#phase-2--typed-state-schemas-and-service-abstractions) for the state fields, reducer behavior and provider helper.
