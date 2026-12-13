# Project progress

## Phase 1 — Environment, repository and provider readiness

**Status** `blocked` for live acceptance. The local implementation is available for review.

Phase 1 adds a pinned Python 3.11 environment, Git exclusions, a blank credential template, validated settings and an opt-in readiness command for Gemini, Groq and Adzuna. The model probes separate local tool calling from native structured output. The Adzuna probe requests one result and reports only the count, without saving ads.

### Provider documentation reviewed on December 12, 2026

| Provider | Public documentation | Account checks pending |
| --- | --- | --- |
| Gemini Developer API | `gemini-3.1-flash-lite` lists free standard input/output and supports function calling and structured responses. Google lists India as an available region. Google publishes May 7, 2027 as the shutdown date for this model and lists `gemini-3.5-flash-lite` as its successor. [Model card](https://aistudio.google.com/docs/models/gemini-3.1-flash-lite) · [Pricing](https://ai.google.dev/gemini-api/docs/pricing) · [Regions](https://aistudio.google.com/docs/available-regions) · [Deprecations](https://aistudio.google.com/docs/deprecations) | Confirm project model access, active free-tier RPM, TPM and RPD in [AI Studio](https://aistudio.google.com/rate-limit). |
| Groq | `openai/gpt-oss-20b` supports local tools and strict JSON schema in separate calls. Published free-plan limits are 30 requests/minute, 1,000 requests/day, 8,000 tokens/minute and 200,000 tokens/day. Groq documents support for India customers. [Model card](https://console.groq.com/docs/model/openai/gpt-oss-20b) · [Structured output](https://console.groq.com/docs/structured-outputs) · [Rate limits](https://console.groq.com/docs/rate-limits) · [India billing FAQ](https://console.groq.com/docs/billing-faqs) | Confirm organization access from the working region and actual limits in the [Groq console](https://console.groq.com/settings/limits). |
| Adzuna Search API | The public search endpoint lists India (`in`) and the United States (`us`). Search takes a page number and supports `results_per_page`, `what`, `where` and `max_days_old`. Registered users can obtain a free evaluation key and see their quotas in the account. [Search specification](https://developer.adzuna.com/swagger/spec/test2.json) · [API terms](https://developer.adzuna.com/docs/terms_of_service) | Confirm quota and authenticate a one-result search for each country. Document any terms attached to the account. |

Adzuna search defines `salary_min` and `salary_max` in local currency. `salary_is_predicted` identifies Jobsworth estimates. The search schema has no per-ad salary period field, and a non-predicted flag alone does not establish employer disclosure. Job descriptions can be excerpts. [Search specification](https://developer.adzuna.com/swagger/spec/test2.json) · [Search guide](https://developer.adzuna.com/docs/search)

Adzuna's terms specify linked attribution for published ads and salary estimates, and attribution for published research. Commercial analysis requires written agreement. The organization evaluation provision is limited to 14 days, with continued use governed by the terms and any agreement. The public API terms require removal from websites on termination and do not specify a general retention period. Confirm permitted retention, third-party LLM processing and public sample redistribution for this account and use case before retaining, forwarding or publishing data. [API terms](https://developer.adzuna.com/docs/terms_of_service)

### Verification

Tested on Windows with Python 3.11.9. The Windows launcher did not find the installed interpreter, so the environment was created with `python -m venv .venv`. Requirements pin the packages resolved in the clean environment, including transitive dependencies. The pins were checked against that environment with `python -m pip install --no-index -r requirements.txt --quiet`.

| Check (using the virtual environment) | Result |
| --- | --- |
| `python -m pip check` | Passed. No broken requirements. |
| `python -m pytest -q` | 11 passed, 0 failed, 0 skipped. Provider responses in tests are synthetic. |
| `python -m ruff check .` and `python -m ruff format --check .` | Both passed. |
| Local LangChain and LangGraph imports, plus tool and schema binding construction with synthetic keys | Passed for both SDKs. No API requests. |
| `git diff --check` and `git check-ignore .env .venv/pyvenv.cfg assessment.pdf raw_api_dumps/smoke.json` | Passed. Git lists no tracked credentials or assessment PDF. |
| `python -m src.smoke all --adzuna-country in` | 0 provider calls. Google, Groq and Adzuna skipped due to missing credentials. Command exited with code 1 as intended. |

The README documents how to configure the keys locally and run the India and US probes. Live model availability, account quotas, region access and usable Adzuna responses remain unverified.

## Phase 2 — Typed state, schemas and service abstractions

**Status** `ready_for_commit`. Phase 2 acceptance was verified offline.

The contracts cover hiring intake, search plans, normalized postings, batch observations, metrics and the market brief. Evidence counts must match distinct IDs, relevant sources must resolve, and unknown pay fields can stay null. The model factory builds only the selected provider. The structured-call helper accepts a model instance, requests native JSON Schema and validates the result with Pydantic. The Phase 1 smoke command uses the same factory and helper. Intake and search each have a versioned prompt paired with their response schema.

### State fields

| Fields | Role |
| --- | --- |
| `run_id`, `raw_request`, `request` | Stable run identifier, original input and current validated hiring draft or request |
| `missing_fields`, `clarification_questions`, `clarification_history`, `clarification_rounds`, `request_clear` | Pending questions, completed exchanges, rounds used and intake outcome |
| `search_plan`, `plan_approved`, `search_attempt`, `search_history` | Current plan, approval flag, zero-based search attempt and attempt records |
| `messages`, `tool_call_count` | LangChain message history and cumulative tool usage |
| `postings`, `relevant_posting_ids` | Normalized evidence records and the IDs selected for relevance |
| `batches`, `batch_results`, `metrics` | Batch inputs by posting ID, validated extraction results and aggregated evidence metrics |
| `warnings`, `assumptions`, `errors` | Coverage notes, methodological assumptions and typed, sanitized error records |
| `brief`, `markdown`, `status` | Validated report payload, rendered report text and run status |

Persist validated Pydantic contracts with `model_dump(mode="json")`. LangGraph's message reducer updates messages by ID. Posting and batch reducers replace the entire record for an existing ID and preserve its first position. A retried write for the same ID therefore updates one record. Model clients and credentials belong outside state, and the thread ID belongs in the graph invocation configuration. [LangGraph message reducer](https://reference.langchain.com/python/langgraph/graph/message/add_messages) · [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)

### Verification

| Check (using the virtual environment) | Result |
| --- | --- |
| `python -m pytest -q` | 42 passed, 0 failed, 0 skipped, including the 11 Phase 1 regression cases. Posting data and model responses were synthetic. |
| `python -m ruff check .`, `python -m ruff format --check .` and `python -m pip check` | All passed. |
| Local native JSON-schema bindings for `IntakeResult`, `SearchPlan` and `MarketBrief` | Constructed successfully with both installed SDKs using synthetic credentials. Zero API calls. |
| `git diff --check` | Passed. |

The Phase 1 live readiness items remain pending. Phase 2 verifies contract validation, serialization and local SDK bindings. Runtime orchestration and the interpretation of claims in generated prose are addressed in later phases.

## Phase 3 — StateGraph and human-in-the-loop

**Status** `ready_for_commit`. Phase 3 acceptance was verified with synthetic model responses.

The CLI runs a compiled LangGraph `StateGraph` with an `InMemorySaver`. Clear requests go straight to planning. Ambiguous requests pause for up to three targeted questions per round and resume on the same thread after the CLI checks the exact pending interrupt ID. Earlier questions and replies go back through intake. Once the clarification budget is exhausted, the CLI reports the remaining fields. The terminal `plan_ready` result contains a plan validated against the request and configured budget. See the [graph diagram and state lifecycle](ARCHITECTURE.md).

### Verification

| Check (using the virtual environment) | Result |
| --- | --- |
| `python -m pytest -q tests/test_graph.py` | 15 passed. Covers clear and ambiguous paths, pause/resume, replays, wrong-thread and duplicate answers, bounded follow-up, scope checks, and the CLI. |
| `python -m pytest -q` | 57 passed, 0 failed, 0 skipped. Includes 42 tests from Phases 1 and 2. |
| `python -m ruff check .`, `python -m ruff format --check .` and `python -m pip check` | All passed. |
| `python main.py --help` and `python main.py "Data Analyst in Austin, Texas, United States"` | Help rendered. The request exited with code 2 and the expected missing-key message. Zero live calls. |
| Mermaid topology generated locally from the compiled graph; `git diff --check` | Verified; whitespace check passed. |

Live CLI validation remains pending because this checkout has neither a Google nor a Groq API key. Checkpoints last for the life of the CLI process. The optional plan-approval interrupt is deferred to the UI phase.

## Phase 4 — Adzuna tool, collection and bounded search

**Status** `ready_for_commit`. The model and HTTP integration passed offline tests with synthetic responses.

The collection graph binds `search_jobs` to the selected LLM and executes only a model-selected query that matches an eligible page. It retains the tool call ID and compact tool response in the message history. Each successful page contributes normalized posting records with stable Adzuna IDs. Records deduplicate by provider, country, and provider job ID. Retrieval counts are separate from unique and screened counts. Provider totals stay attached to individual queries.

The search checks relevance before deciding whether to stop or broaden. The attempt budget is `MAX_TOOL_CALLS_PER_SEARCH` pages per scope, with up to two broader scopes. Broadening can introduce approved aliases and extend the default lookback. Geographic scope and explicit dates carry through every attempt. HTTP retries use a separate budget and honor a bounded `Retry-After` wait. A provider error preserves earlier evidence and reports partial or blocked status according to the evidence available. See the [collection graph and screening rules](ARCHITECTURE.md).

Live verification is pending because this checkout has no configured model or Adzuna credentials. Real posting IDs and account quotas remain unverified. The [CLI instructions](../README.md#run-the-search-and-analysis-cli) cover local setup and the collection command.

### Verification

| Check (using the virtual environment) | Result |
| --- | --- |
| `python -m pytest -q` | 79 passed, 0 failed, 0 skipped. Includes 22 new tests for HTTP handling, tool selection and the full collection graph. |
| `python -m ruff check .`, `python -m ruff format --check .` and `python -m pip check` | All passed. |
| Local SDK binding for `search_jobs` and `python main.py --help` | Gemini and Groq bindings both constructed with synthetic credentials. CLI help rendered. |
| `python -m src.smoke all --adzuna-country in` | Google, Groq, and Adzuna skipped because credentials are missing. Zero live calls. |
| `git diff --check` | Passed. |

## Phase 5 — Data cleaning, normalization and evidence tracking

**Status** `ready_for_commit`. Phase 5 acceptance was verified offline.

Collection now resolves duplicate identities by source ID, canonical URL, or a conservative fingerprint and preserves all distinct source and query observations. It records duplicates removed, normalizes comparison keys, and keeps posting timestamps in UTC when the source supplies a timezone. Curated skill aliases can be applied once per posting when extracted skills are available.

Employer-disclosed, predicted, unknown and missing pay are tracked separately. Valid closed pay ranges are annualized into native-currency cohorts with the original quote and conversion factor. Raw provider fields and normalization issues remain available for review. See the [identity and compensation rules](ARCHITECTURE.md#posting-identity-and-compensation).

The first observation supplies the canonical ad fields. Later observations retain their source and query links. Explicitly labeled pay statements are required for annualized cohorts, so informally phrased or truncated pay can remain unusable. No live ads were used to verify this phase.

| Check (using the virtual environment) | Result |
| --- | --- |
| `python -m pytest -q` | 106 passed, 0 failed, 0 skipped, including all Phase 4 regression cases. |
| `python -m ruff check .`, `python -m ruff format --check .`, `python -m pip check` and `git diff --check` | All passed. |

## Phase 6 — LLM batch analysis and deterministic aggregation

**Status** `ready_for_commit`. Phase 6 acceptance was verified offline.

The `--analyse` CLI path submits bounded batches sequentially, validates the returned batch and evidence IDs, and checks extracted skills against the excerpt. Deterministic metrics use unique posting-level evidence. Salary Q1, median and Q3 use NumPy 2.4.6 over individual annualized midpoints in one currency cohort. The phase adds metric-specific coverage for reviewed and screened-only ads, missing evidence, clipped input, and partial or failed batches. See the [batch and metric rules](ARCHITECTURE.md#batch-analysis-and-metric-coverage).

| Check (using the virtual environment) | Result |
| --- | --- |
| `python -m pytest -q` | 118 passed, 0 failed, 0 skipped. The suite exercises 201 synthetic postings, validates partial and failed batches, and checks independent expected quartiles. |
| `python -m ruff check .`, `python -m ruff format --check .`, `python -m pip check` and `git diff --check` | All passed. |
| `python main.py --help` and local `BatchAnalysis` schema binding | Help shows `--analyse`. Both SDK bindings constructed with synthetic keys. Zero live calls. |

Live extraction remains unverified because neither a model key nor Adzuna credentials are configured. Use the [analysis CLI](../README.md#run-the-search-and-analysis-cli) with data permitted for model processing.

## Phase 7 — Structured market brief and confidence

**Status** `ready_for_commit`. Phase 7 acceptance was verified offline.

The `--brief` CLI path produces a Pydantic brief with a two-sentence summary, evidence-backed insights, confidence and support counts, recommendations, one employer-side outlook, and run notes with source links. Python fixes the claims and numbers. The model selects from available findings, and invalid selections fall back to the deterministic draft. Unlinked ads stay in collection totals and are excluded from report metrics. A successful empty search yields a provisional outlook and null salary band. A blocked search ends before synthesis.

`--output-dir` writes matching JSON and Markdown to a new run directory. Windows export tests exercise existing-directory protection and cleanup after a failed write. See the [brief policies](ARCHITECTURE.md#brief-synthesis-and-export).

| Check (using the virtual environment) | Result |
| --- | --- |
| `python -m pytest -q` | 139 passed, 0 failed, 0 skipped. Includes 21 Phase 7 cases covering clear and ambiguous CLI paths, empty versus blocked searches, confidence, outlook, fallback, evidence validation, and paired export. |
| `python -m ruff check .`, `python -m ruff format --check .`, `python -m pip check` and `git diff --check` | All passed. |
| `python main.py --help` and local brief schema binding | CLI options rendered. Both provider SDKs constructed the selection binding with synthetic keys. |

No live run was made because model and Adzuna credentials are absent. The assessment fixtures and tests use synthetic provider responses.

## Phase 8 — Reliability and end-to-end hardening

**Status** `ready_for_commit`. The offline acceptance suite passed.

Intake, planning, tool selection, extraction, and synthesis share bounded retry and fallback logic. Invalid output receives one safe correction attempt per provider. Authentication failures disable the failing model for the run. An exhausted model quota stops further model calls for that run. HTTP and model attempts share an active-time budget and have independent count limits. Provider calls and retry waits count toward the budget. Human clarification wait time is excluded.

`--log-events` emits structured records with provider, node, duration, attempt, counts and a sanitized outcome. The report records models used and request counts. Partial and blocked outcomes retain the available evidence and surface actionable errors. See the [failure-mode reference](ARCHITECTURE.md#provider-failures-and-run-limits) and the [manual verification commands](../README.md#reliability-and-manual-verification).

| Check (using the virtual environment) | Result |
| --- | --- |
| `python -m pytest -q -rs` | 150 passed, 0 failed, 1 skipped. Added synthetic tests cover both-provider failure, fallback, rate limits, budget isolation and exhaustion, prompt injection, and sanitized events. The live test skipped because it is opt-in. |
| `TALENT_SCOUT_LIVE_TESTS=1` with `python -m pytest -q -rs tests/test_live.py` | One skip because Adzuna and model credentials are absent. Zero live calls. |
| `python -m ruff check .`, `python -m ruff format --check .`, `python -m pip check` and `git diff --check` | All passed. |

## Phase 9 — Streamlit interface

**Status** `ready_for_commit`. The local UI was verified with synthetic providers.

The Streamlit app runs the existing graph through intake, clarification, collection, analysis and brief synthesis. Optional review pauses before collection and lets the user remove proposed aliases while preserving the requested title and search scope. Each session maintains its own checkpoint. The dashboard shows actual collection and review counts, confidence and sources, employer and skill charts, and the available salary quartiles. Downloads use the validated brief and its deterministic Markdown.

| Check | Result |
| --- | --- |
| `python -m pytest -q -rs` | 155 passed, 0 failed, 1 opt-in live test skipped. Includes five Phase 9 tests. Streamlit AppTest required loopback access on Windows. |
| Two headless Chrome contexts against a local Streamlit server | Passed. One session paused while the other completed. Clarification and plan approval resumed in the original session, both formats downloaded and matched, and restarting one run preserved the other session. |
| `python -m ruff check .`, `python -m ruff format --check .`, `python -m pip check` and `git diff --check` | All passed. Verified with Streamlit 1.68.0 and Plotly 7.2.0. |

Deployment status is local demo only. Model and Adzuna credentials are absent, so no live provider run was attempted. See the [Streamlit demo instructions](../README.md#streamlit-demo).

## Phase 10 — Genuine sample runs, documentation and submission package

**Status** `blocked`. The submission materials and capture workflow are ready for review. Credentials are configured and passed live smoke checks. Both genuine runs are pending confirmation of permitted model processing, retention and public sharing. The ambiguous run also needs the user's answers to the questions it actually asks. The sample folders contain no synthetic bundles.

The CLI can opt into exporting a JSON interaction record with the matching validated brief and Markdown. It preserves the original request, questions and replies, and wall-clock timing. The brief retains query history and source references. The [sample guide](../samples/README.md), [one-page write-up](WRITEUP.md), [walkthrough and interview rehearsal](DEMO.md) and [submission checklist](SUBMISSION.md) cover the handoff. The demo recording, upload and final public revision verification remain pending.

| Check | Result |
| --- | --- |
| `python -m pytest -q -rs` | 156 passed and 1 opt-in live test skipped. Includes the clear and ambiguous synthetic export checks and an unfamiliar Manchester request rehearsal. |
| `python -m src.smoke all --adzuna-country in` | Gemini and Groq both passed tool calling and structured output. A single Adzuna request returned one posting from the India catalogue. The check retained no listing data and sent no excerpts to either model. |
| `python main.py "Data Analyst, Bangalore" --plan-only` | Live Gemini planning returned a validated Bangalore plan for the India catalogue without a clarification prompt or an Adzuna request. |
| Streamlit browser verification with isolated synthetic fixtures | Verified clarification, plan approval, session isolation, charts and matching JSON and Markdown downloads. Captured the [overview](screenshots/streamlit-brief.png), [demand and skills](screenshots/streamlit-demand-and-skills.png), and [clarification](screenshots/streamlit-clarification.png) screens. The browser check used zero provider requests. |
| `python -m ruff check .`, `python -m ruff format --check .`, `python -m pip check` and `git diff --check` | Passed in the working checkout. |
| Anonymous GitHub clone and clean Windows setup | Cloned the published Phase 9 commit `e15cb9d928b14d9bef7b84cb2b3b0d303e3963fe` with credential prompts and helpers disabled. Installed pinned dependencies in a fresh Python 3.11 environment. `pip check` and `main.py --help` passed. Phase 10 is local. |
| Repository and history review | A pattern scan found zero matching credential indicators across 10 reachable commits and the intended working files. No PDF or private configuration paths appeared in history. |

Adzuna's published terms describe permitted uses, attribution and removal obligations. Account-specific permission for this project's proposed third-party model processing and public sample sharing remains unverified. [Adzuna API terms](https://developer.adzuna.com/docs/terms_of_service)
