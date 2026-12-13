# Talent Market Scout

Talent Market Scout turns a hiring request into an evidence-linked brief on job-ad demand, advertised compensation, and skills. It asks follow-up questions when the request is unclear, searches Adzuna within the agreed scope, and produces a report through a Streamlit dashboard or CLI.

[Quick start](#quick-start) · [Streamlit demo](#streamlit-demo) · [Architecture](#architecture) · [Tech stack](#tech-stack) · [Repository structure](#repository-structure) · [Verification](#reliability-and-manual-verification)

## Streamlit demo

The dashboard shows retrieved, unique, relevant, and reviewed postings, with employer and skill charts, pay evidence, and source links. The screenshots use labelled synthetic data. [Brief overview](docs/screenshots/streamlit-brief.png) · [Clarification form](docs/screenshots/streamlit-clarification.png)

![Streamlit dashboard with posting counts, employer and skills charts, and brief download buttons using synthetic data](docs/screenshots/streamlit-demand-and-skills.png)

## Quick start

Run these commands in PowerShell with Python 3.11.

```powershell
git clone https://github.com/AnubhavDataSci25/Joveo-Fellowship-Assessment-Project.git
cd Joveo-Fellowship-Assessment-Project
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

For an existing checkout, skip the clone and copy `.env.example` only if you need a new `.env`. If the `py` launcher is unavailable, check that `python --version` reports 3.11 and use `python -m venv .venv`. If activation is unavailable, use `.\.venv\Scripts\python.exe` in place of `python`.

Set the credentials in the ignored `.env`. Process environment variables take precedence. Streamlit also accepts the same keys in the ignored `.streamlit/secrets.toml`. [Environment template](.env.example)

| Variable | Used for |
| --- | --- |
| `GOOGLE_API_KEY` | Gemini, the default model provider |
| `GROQ_API_KEY` | Groq as the selected provider or as a fallback when both keys are set |
| `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` | Job search, analysis, and full brief runs |

Start the local dashboard and open [localhost:8501](http://127.0.0.1:8501).

```powershell
python -m streamlit run app.py --server.address 127.0.0.1
```

Enter a role and location, then select **Generate brief**. Try `Engineer, Texas` to see clarification and answer in the same tab. With **Review the search plan before collection** enabled, you can review title aliases before the first Adzuna request. Download JSON or Markdown from the finished report. **New run** starts a fresh thread. Session checkpoints are held in memory.

## Run the search and analysis CLI

```powershell
python main.py "Data Analyst, Bangalore" --plan-only
python main.py "Engineer, Texas"
python main.py "Data Analyst in Austin, Texas, United States" --analyse
python main.py "Data Analyst, Bangalore" --brief --record-interaction --output-dir artifacts
```

| Mode | Result |
| --- | --- |
| `--plan-only` | Validated search plan. Uses a model key and makes zero Adzuna requests. |
| Default | Posting collection and coverage summary. Answer clarification prompts in the same terminal. |
| `--analyse` | Review coverage, pay quartiles when available, and frequently mentioned skills. |
| `--brief` | Full evidence-linked report. With `--output-dir`, writes `brief.json` and `brief.md` in a unique run directory. |
| `--record-interaction` | Adds `interaction.json` to the brief export with the original request, exact questions and replies, and elapsed wall time. |

Use `--provider groq` to select Groq, or `--log-events` to send sanitized diagnostic events to stderr. Use analysis and brief modes with job-ad excerpts your account permits the selected model provider to process.

## Architecture

The Streamlit app and CLI run the same typed LangGraph workflow. Each request gets a thread and an in-memory checkpoint, so clarification resumes the pending run.

```mermaid
flowchart TD
    Input["Streamlit or CLI"] --> Intake{"Role and location clear?"}
    Intake -->|Missing details| Clarify["Pause for clarification"]
    Clarify -->|Resume same thread| Intake
    Intake -->|Clear| Plan["Validate search plan"]
    Plan -->|Optional| Approval["Review title aliases"]
    Plan -->|Proceed| Search["Model selects an eligible Adzuna query"]
    Approval --> Search
    Search --> Assess{"Evidence coverage"}
    Assess -->|Sparse and budget remains| Broaden["Broaden within approved scope"]
    Broaden --> Search
    Assess -->|Enough evidence or budget reached| Analysis["Batch extraction and Python metrics"]
    Analysis --> Brief["Validated brief with confidence and source links"]
    Brief --> Export["Streamlit charts, JSON and Markdown"]
```

1. **Clarify and plan.** Intake validates the role, location, and supplied constraints. If required details are missing, the graph asks targeted questions and resumes on the original thread.
2. **Collect.** The model selects an eligible LangChain tool call. Python validates it before querying Adzuna, then screens and deduplicates postings. Bounded broadening can add approved title aliases or extend a default date window while preserving explicit constraints.
3. **Analyse.** The model reviews bounded batches for relevance and explicit skills. Python computes posting counts, skill frequencies, and salary quartiles from eligible annualized ranges in one currency.
4. **Report.** The brief includes source links, confidence, query history, and coverage caveats. Partial results preserve available evidence. Sparse pay evidence can leave the salary band empty.

[Full graph, routes, state and metric rules](docs/ARCHITECTURE.md) · [One-page design write-up](docs/WRITEUP.md)

## Tech stack

| Layer | Technology |
| --- | --- |
| Runtime and orchestration | Python 3.11, LangGraph, LangChain |
| Models | Gemini and Groq |
| Job search and transport | Adzuna Jobs API, HTTPX |
| Contracts and metrics | Pydantic, NumPy |
| Dashboard and charts | Streamlit, Plotly |
| Verification | pytest, Ruff |

## Repository structure

```text
.
├── app.py                  # Streamlit entry point
├── main.py                 # CLI entry point
├── .env.example            # Local configuration template
├── .streamlit/config.toml  # Streamlit appearance
├── requirements.txt        # Pinned dependencies
├── src/
│   ├── agent/              # State, graph nodes, routing, and brief synthesis
│   ├── analysis/           # Normalization, batching, and deterministic metrics
│   ├── prompts/            # Model instructions for intake, search, and analysis
│   ├── schemas/            # Pydantic request, posting, and brief contracts
│   ├── services/           # Provider clients and run budgets
│   ├── tools/              # Model-bound job search
│   ├── ui/                 # Session management and charts
│   ├── utils/              # Export and diagnostic messages
│   ├── config.py           # Settings and credentials
│   └── smoke.py            # Minimal live provider checks
├── tests/                  # Unit, graph, and UI regression tests
├── docs/                   # Architecture, write-up, walkthrough, and checks
│   └── screenshots/        # Streamlit screenshots with synthetic data
└── samples/                # Genuine sample status and capture guide
```

## Reliability and manual verification

The automated suite uses synthetic provider responses by default. Run the checks with zero API requests.

```powershell
python -m pytest -q -rs
python -m ruff check .
python -m ruff format --check .
python -m pip check
```

Gemini and Groq passed live tool calling and structured output checks. A single Adzuna smoke check returned one posting from the India catalogue. Gemini also produced the Bangalore search plan with zero Adzuna calls. The two genuine end-to-end sample bundles are pending. [Verification record](docs/PROGRESS.md#phase-10--genuine-sample-runs-documentation-and-submission-package)

To verify only your Adzuna key, this command makes one HTTP request with no retries and prints a count. Use `google` or `groq` in place of `adzuna` to check a model provider independently.

```powershell
python -m src.smoke adzuna --adzuna-country in
```

For a quota-limited end-to-end test, set `$env:MAX_RUN_HTTP_CALLS = '1'` before starting the CLI or Streamlit. One request can yield a partial report. Clear the override with `Remove-Item Env:MAX_RUN_HTTP_CALLS`. The default limits are 24 Adzuna HTTP attempts, 50 model attempts, and 180 seconds of provider work and retry waits per run. [Run limits and failure handling](docs/ARCHITECTURE.md#provider-failures-and-run-limits)

## Data coverage and attribution

Adzuna supplies the job-ad evidence. Posting counts describe a sample of the executed queries, and pay quartiles cover ads with usable disclosed ranges. The outlook describes sampled employer activity. Candidate availability and time-to-hire are unmeasured.

Check the applicable account terms for excerpt processing, retention, public display, and linked attribution. Pending Adzuna registrations may have a 25-call test allowance. Gemini and Groq quotas vary by account. [Adzuna API terms](https://developer.adzuna.com/docs/terms_of_service) · [Adzuna test allowance](https://developer.adzuna.com/signup/success) · [Gemini rate limits](https://aistudio.google.com/docs/rate-limits) · [Groq rate limits](https://console.groq.com/docs/rate-limits)

## Submission materials

- [Genuine sample status and capture commands](samples/README.md)
- [2:45 walkthrough script and interview rehearsal](docs/DEMO.md)
- [Submission checklist](docs/SUBMISSION.md)
