# Search planning and posting collection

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
    plan -->|Validated plan| search["start_search"]
    search -->|Unsupported country| finish
    search -->|Supported country| select["select_jobs_tool"]
    select -->|Model selected an eligible page| execute["execute_jobs_tool"]
    select -->|Stop or model error| assess["assess_postings"]
    execute --> assess
    assess -->|Eligible pages and budget remain| select
    assess -->|Sparse and scope can broaden| broaden["broaden_search"]
    broaden --> select
    assess -->|Enough evidence, exhausted or failed| collection["finish_collection"]
    collection --> finish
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
| `postings`, `relevant_posting_ids`, `collection_counts` | Keep the first valid record for each provider and country ID, the screened IDs, and fetched, unique, and relevant totals. Provider totals are scoped to one query and kept separately. |

The remaining fields support the later retrieval, analysis and reporting phases. The compiled graph holds the injected model and an `InMemorySaver` outside the serialized state. Each thread has its own checkpoint history, and restarting the process clears that history. [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
