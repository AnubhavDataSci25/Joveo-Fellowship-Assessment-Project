# Talent Market Scout

Hiring teams often start with a role and a location, then need a quick read on demand, advertised pay, and the skills other employers request. Talent Market Scout turns that request into a brief whose counts, recommendations, and caveats can be traced to the underlying job ads.

## Architecture

The application uses a typed LangGraph state to separate intake, retrieval, analysis, and reporting. Intake either produces a validated request or asks targeted questions. The graph saves an in-memory checkpoint and surfaces the questions to the CLI or Streamlit app. The answer resumes the exact pending interrupt on the same thread. Streamlit keeps this state per browser session. Optional plan review pauses before the first data request and lets the user remove proposed aliases while the requested role and search scope stay fixed.

During retrieval, the model selects a page from eligible Adzuna queries. The tool validates the selection before HTTP execution. The graph screens and deduplicates the results, then stops when enough evidence is available or expands the search within the configured bounds. Provider retries and the run budget are separate from search broadening. Request statuses distinguish a successful empty result from a provider failure.

Analysis uses sequential, token-aware batches. Model extraction supplies per-ad relevance and explicit skills. Python validates the IDs and computes demand, compensation, and skill counts from the eligible evidence. Pay estimates and unknown units stay outside the reported salary distribution. Quartiles use individual annualized midpoints within one currency. The final Pydantic brief fixes the wording, figures and citations before the model selects findings, and the JSON and Markdown exports derive from that same brief.

## Limits and next steps

Search results are a bounded, provider-specific sample. The relevance screen and shortened excerpts can miss legitimate ads or skills. Disclosed salary describes the observed cohort. Missing pay, uncertain periods and thin samples affect coverage and can leave the salary recommendation empty. The hiring outlook is an employer-activity heuristic. Candidate supply and time-to-hire are unmeasured. Per-run budgets and fallback preserve evidence during provider failures, and confidence reflects the resulting coverage.

The CLI, UI, and recovery paths have been exercised with synthetic provider responses. Live sample coverage and redistribution depend on the configured provider accounts and their terms. The next validation step is to compare authorised samples across markets and adjust thresholds using their actual coverage.

[Architecture and state reference](ARCHITECTURE.md) · [Verification log](PROGRESS.md)
