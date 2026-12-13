# Search planning, posting collection, and batch analysis

By default, the CLI continues from a validated plan into Adzuna search. The `--plan-only` path ends with the validated plan.

```mermaid
flowchart TD
    start([START]) --> intake["intake"]
    intake -->|Clear request| plan["plan_search"]
    intake -->|Missing details and rounds remain| request["request_clarification"]
    intake -->|Missing details at round limit| exhausted["clarification_exhausted"]
    intake -->|Intake error| finish([END])
    request --> clarify["clarify"]
    clarify -->|"interrupt() · Command(resume=…)"| intake
    exhausted --> finish
    plan -->|Plan only or blocked| finish
    plan -->|Review off| search["start_search"]
    plan -->|Review requested| approval["approve_plan"]
    approval -->|Approved aliases| search
    approval -->|Invalid approval| finish
    search -->|Unsupported country| finish
    search -->|Supported country| select["select_jobs_tool"]
    select -->|Model selected an eligible page| execute["execute_jobs_tool"]
    select -->|Stop or model error| assess["assess_postings"]
    execute --> assess
    assess -->|Eligible pages and budget remain| select
    assess -->|Sparse and scope can broaden| broaden["broaden_search"]
    broaden --> select
    assess -->|Enough evidence, exhausted or failed| collection["finish_collection"]
    collection -->|Collection only or blocked| finish
    collection -->|Analysis requested| prepare["prepare_analysis"]
    prepare -->|Batch pending| analyse["analyse_batch"]
    prepare -->|No candidates| aggregate["aggregate_analysis"]
    analyse -->|More batches| analyse
    analyse -->|All batches attempted| aggregate
    aggregate -->|Metrics only| finish
    aggregate -->|Brief requested| brief["synthesize_brief"]
    brief --> finish
```

- **Intake** validates the original request and the ordered question-and-answer history with `IntakeResult`. For a blank initial request, it asks for the role and location directly. A blank reply consumes a round and leaves prior questions pending without another model call.
- **Clarification** records `awaiting_input` in a separate node. The `clarify` node reads the current questions from state and suspends. The CLI passes the answer to `Command(resume=...)` with the same thread ID and the exact pending interrupt ID. On replay, the node records the completed exchange once and sends it back to intake. [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- **Search planning** checks the proposed title variants, geography, filters, date window and posting target against the validated request and configured defaults. The JSON plan is available when the status is `plan_ready`. Invalid model output or a provider error produces a `blocked` status and a sanitized error category.
- **Collection** binds `search_jobs` to the selected model. Each reply may pick one eligible query. The execution node links the tool result to the model call ID. Only counts and status go back to the model, while normalized evidence remains in state. [LangChain tools](https://docs.langchain.com/oss/python/langchain/tools)
- **Search limits** allow up to `MAX_TOOL_CALLS_PER_SEARCH` pages per attempt with at most `MAX_SEARCH_RETRIES` broadenings. The initial attempt uses the requested title. A broader attempt adds approved aliases if available, then another attempt can double a default lookback. Explicit date ranges and geographic constraints carry through every attempt. HTTP retries run within each page request. An exhausted HTTP failure stops retrieval and preserves earlier hits.
- **Relevance screening** uses whole title tokens and approved variants. Explicit work mode and seniority require a matching title label. Explicit date ranges require a usable posting date inside the range. Adzuna applies the requested locality via `where` and the oldest age via `max_days_old`. A historical date range may require paging through more recent results first. [Adzuna search specification](https://developer.adzuna.com/swagger/spec/test2.json)

### State lifecycle

The [state field reference](PROGRESS.md#state-fields) lists the full shared state.

| Fields | Behavior |
| --- | --- |
| `run_id`, `raw_request` | Assigned once when the CLI initializes a run. The CLI uses the run ID as the thread ID in the invocation config. |
| `request`, `request_clear` | Intake writes the extracted draft or validated hiring request and records whether all required fields are clear. |
| `missing_fields`, `clarification_questions` | Intake updates both after each interpretation. The interrupt displays the questions, and the blocked CLI output lists missing fields. |
| `clarification_history`, `clarification_rounds` | Updated after the user answers, preserving the questions, actual answer and total consumed rounds. |
| `search_plan` | Written only after the proposed plan passes scope and budget validation. |
| `status`, `warnings`, `errors` | Track the run outcome, exhausted clarification, or a sanitized model failure. |
| `search_attempt`, `search_history`, `search_queries` | Track the active attempt, successive scope changes, and per-page parameters, retries and outcome. |
| `messages`, `tool_call_count`, `search_action` | Preserve model/tool pairs, count accepted page calls, and drive the collection routes. |
| `postings`, `relevant_posting_ids`, `collection_counts`, `duplicates_removed` | Keep canonical ads and their source observations, screened IDs, fetched/unique/relevant totals, and the number of duplicate observations removed. Provider totals stay attached to individual queries. |
| `pay_cohorts` | Groups relevant posting IDs with usable annualized pay by native currency. |
| `batches`, `batch_index`, `batch_results` | Store ordered batches with their estimated cost and excerpt limits, the processing position, and validated outcomes keyed by batch ID. |
| `metrics`, `analysis_coverage` | Store demand, compensation and skill metrics alongside per-metric evidence counts and complete, partial and failed batch IDs. |
| `analysis_as_of`, `brief`, `markdown` | Record the reference time for recency, the validated report, and its derived Markdown. |
| `run_budget` | Checkpoints attempts, accumulated provider time, provider availability, quota exhaustion, and the last successful model per thread. |

The compiled graph holds the injected model and an `InMemorySaver` outside the serialized state. Each thread has its own checkpoint history, and restarting the process clears that history. [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)

### Streamlit session lifecycle

Each browser session owns its compiled graph, thread ID and latest graph outcome. A request or answer is sent only after its form is submitted. The resume handler checks the interrupt ID and type. Optional plan review keeps the requested title and allows the user to remove approved aliases before the first Adzuna request. The graph enforces these limits again on resume.

Charts and download bytes come from the validated brief. Employer and skills charts show posting counts. The compensation chart shows Q1–Q3 and the median when the chosen cohort has usable pay. Previewing the output and downloading either format leave the graph idle. Each new run creates its own thread and closes the previous run's HTTP client. [Streamlit session state](https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state) · [Streamlit download button](https://docs.streamlit.io/develop/api-reference/widgets/st.download_button)

### Provider failures and run limits

| Outcome | Behaviour |
| --- | --- |
| Malformed schema or invalid evidence | The same model gets at most one correction attempt with safe feedback. The alternate model can try if configured and within budget. |
| Model authentication, permission or unavailable model | The failing provider is disabled for this run. An available alternate handles subsequent model work. |
| Transient model failure | Retries use bounded backoff. The alternate can take over if attempts are exhausted. |
| Model rate limit | Only the same provider can retry, with a usable bounded `Retry-After`. Otherwise the run stops model calls and preserves deterministic results. |
| Adzuna auth or invalid request | The request stops without a retry. |
| Adzuna connection, timeout, server or quota failure | Transport retries use a separate ceiling and respect bounded `Retry-After` waits. Earlier pages remain available. |
| Run limit exhausted | Intake or planning can end blocked. Collection, analysis and brief synthesis preserve available evidence and report partial coverage when possible. |

The active-time budget is checked at the provider boundaries. HTTP timeouts use remaining time and model admission reserves room for the configured request timeout. Human wait time and local processing are outside this budget. SDK request timeouts and the request-count ceilings provide additional bounds. The last successful provider stays preferred on the same thread. Tool-selection context uses portable query summaries so fallback does not need other providers' tool annotations.

The event stream contains attempt metadata and counts, with provider errors reduced to a safe category. The CLI enables it with `--log-events`.

### Batch analysis and metric coverage

- `--analyse` sends only the bounded request context and one batch at a time. The estimate uses UTF-8 payload size with reserves for framing, schema and generated fields. It is an estimate rather than a provider token count. A single oversized excerpt is clipped and tracked by evidence ID. A record whose minimum input still exceeds the budget gets an explicit failed batch.
- Pydantic and the graph validate the batch ID, evidence IDs and coverage status. Malformed responses receive up to one retry with validation feedback. Skills require literal support in the submitted excerpt and aliases count once per ad. Salary observations can only echo Phase 5 disclosures.
- Ads rejected by the model leave the demand cohort. Ads a failed or partial batch did not review stay in the screened cohort. Their deterministic dates, employer and Phase 5 pay evidence can still contribute. Skill coverage requires a successfully reviewed relevant ad and a usable excerpt. Reports carry reviewed, screened-only, rejected, dated, employer, pay and skill evidence IDs.
- Recency uses inclusive 7- and 30-day windows relative to the run's UTC reference time. Salary quartiles use linear interpolation over individual annualized salary midpoints. The requested currency is used if available. When currency is unspecified, the largest cohort is selected, with an alphabetical tie-break. Currencies stay separate and an empty cohort yields a null distribution.

### Brief synthesis and export

- Python assembles grounded finding options and fixes their numbers, source IDs, confidence and wording before synthesis. The model selects one available finding per dimension and a summary focus using a Pydantic selection schema. A failed or invalid selection uses the same deterministic findings and records the fallback in the run notes.
- Each insight cites reviewed postings that support its claim. High confidence requires at least 50 supporting ads and 80% metric coverage. Medium requires at least 15 and 50%. Compensation also requires at least 50% or 20% disclosure, respectively. An upstream partial result downgrades High or Medium by one level.
- The title recommendation uses observed title frequency in reviewed, source-linked ads. Skills come from the verified skill ranking. A salary recommendation uses Q1–Q3 for one native-currency cohort and requires at least three reviewed ads with usable pay in that cohort.
- The employer-side outlook uses 30-day activity, employer spread and recurring skills. Defaults require at least 10 recent postings and three employers, with 30 recent postings as the high-activity threshold. Adequate date, employer and review coverage is required for a directional label. Sparse evidence yields provisional Competitive. The policy has no candidate-supply or time-to-hire inputs.
- The brief recalculates report metrics over linkable postings when an ad has no primary or alternate URL. Run notes preserve raw collection counts, clarification questions and answers, and query-level history. A successful empty search can produce a provisional brief. A blocked search stops before synthesis.
- JSON serializes the validated brief, and the Markdown renderer uses the same object. With `--output-dir`, both UTF-8 files go in a new run directory. If a write fails, the exporter cleans up the files it created.
- CLI runs with `--record-interaction` write a third file in the same directory. It records the original request, UTC timestamps, elapsed wall time and the clarification transcript from the validated brief. The exporter checks that the transcript and run ID match the brief before writing the bundle.

### Posting identity and compensation

- Matching uses an existing source ID first, then a canonical URL with known tracking parameters removed. The fingerprint fallback requires matching normalized title, employer, locality, UTC posting day and a description of at least 80 characters. It leaves ads distinct when IDs or available URLs conflict, or when the candidate is ambiguous. The first observed evidence ID and ad fields stay canonical. Alternate source IDs, URLs, retrieval timestamps and query IDs are retained together.
- Comparison keys normalize Unicode, case and whitespace while the displayed employer and title retain their source text. Posting timestamps with an explicit offset are stored in UTC. Missing, invalid and timezone-free posting dates stay null. The skill alias table uses exact matches and deduplicates input labels while preserving distinctions such as Java versus JavaScript and C# versus C++.
- Adzuna salary bounds use local currency. Its prediction flag identifies provider estimates. A false flag alone leaves provenance unknown, and the search response has no per-ad salary period. An explicit salary statement in the ad excerpt can establish disclosure, with a recognized currency code or unambiguous symbol. Conflicting or invalid statements, ambiguous currency symbols, unknown periods, and open bounds stay outside annualized cohorts. [Adzuna search specification](https://developer.adzuna.com/swagger/spec/test2.json)
- Annual quotes use a factor of 1, monthly quotes 12, weekly quotes 52, and hourly quotes 40 × 52 by default. Explicit labeled weekly hours and paid weeks override the applicable assumptions. Part-time or contract pay needs a supported schedule to annualize nonannual quotes. Each accepted quote keeps its unit, currency, and conversion factor. Currency cohorts stay separate.
