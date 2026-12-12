# Search-planning graph

This diagram follows the compiled Phase 3 graph. The CLI stops when the search plan is ready or when intake or planning is blocked.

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
    plan --> finish
```

- **Intake** validates the original request and the ordered question-and-answer history with `IntakeResult`. For a blank initial request, it asks for the role and location directly. A blank reply consumes a round and leaves prior questions pending without another model call.
- **Clarification** records `awaiting_input` in a separate node. The `clarify` node reads the current questions from state and suspends. The CLI passes the answer to `Command(resume=...)` with the same thread ID and the exact pending interrupt ID. On replay, the node records the completed exchange once and sends it back to intake. [LangGraph interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)
- **Search planning** checks the proposed title variants, geography, filters, date window and posting target against the validated request and configured defaults. The JSON plan is available when the status is `plan_ready`. Invalid model output or a provider error produces a `blocked` status and a sanitized error category.

### State lifecycle

The [state field reference](PROGRESS.md#state-fields) lists the full shared state. Phase 3 uses these fields:

| Fields | Phase 3 behavior |
| --- | --- |
| `run_id`, `raw_request` | Assigned once when the CLI initializes a run. The CLI uses the run ID as the thread ID in the invocation config. |
| `request`, `request_clear` | Intake writes the extracted draft or validated hiring request and records whether all required fields are clear. |
| `missing_fields`, `clarification_questions` | Intake updates both after each interpretation. The interrupt displays the questions, and the blocked CLI output lists missing fields. |
| `clarification_history`, `clarification_rounds` | Updated after the user answers, preserving the questions, actual answer and total consumed rounds. |
| `search_plan` | Written only after the proposed plan passes scope and budget validation. |
| `status`, `warnings`, `errors` | Track the run outcome, exhausted clarification, or a sanitized model failure. |

The remaining fields support the later retrieval, analysis and reporting phases. The compiled graph holds the injected model and an `InMemorySaver` outside the serialized state. Each thread has its own checkpoint history, and restarting the process clears that history. [LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)
