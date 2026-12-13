# Walkthrough and interview rehearsal

Target duration is **2 minutes 45 seconds**. Arrange the graph diagram, local CLI or Streamlit app, and an authorised genuine brief before recording. Keep secret files, account consoles, raw payloads and unrelated tabs off screen. If real evidence remains unavailable, explicitly label the walkthrough synthetic and leave the genuine sample deliverables pending.

| Time | Show | Say |
| --- | --- | --- |
| 0:00–0:25 | README and the request form | “A hiring request becomes an evidence-linked brief on job-ad demand, pay, and skills. LangGraph routes the run, Adzuna supplies the ads, and Pydantic validates the results.” |
| 0:25–0:55 | Architecture diagram and the state table | “Intake either proceeds or pauses for missing information. The model selects an eligible Adzuna query, and a validated tool call fetches the page. The graph checks relevant evidence before it decides to broaden.” |
| 0:55–1:35 | Submit `Engineer, Texas`, answer the questions the model actually asks, then resume | “The same checkpoint carries the request and the clarification history. The answer resumes the pending interrupt on the original thread. The requested geography carries through any broadening.” |
| 1:35–2:15 | An authorised brief plus its JSON and Markdown downloads | “Read these fetched, unique, relevant, and reviewed totals from the brief. Pay shows the selected currency cohort and usable sample size. Skills count explicit mentions, and the source IDs support the claims.” Point out a real caveat and open a cited source if permitted. |
| 2:15–2:45 | The run notes, confidence and outlook | “The outlook describes employer-side pressure in this sample. Candidate availability and time-to-hire are unmeasured. Provider failures can produce partial coverage, and the budget limits retries.” |

Record locally and upload the finished walkthrough through the platform allowed by the assessment. Verify the recording link from a signed-out browser before submission.

## Interview practice

Use a fresh thread for **Senior Data Engineer in Manchester, United Kingdom, with pay in GBP**. Before running it, predict the country code, location, title variants, seniority filter, and selected currency. Inspect the planned query and the actual evidence afterward. The automated rehearsal verifies that the UK path preserves Manchester and GBP, normalises Postgres to PostgreSQL, and leaves the pay band empty when the synthetic posting has no usable salary.

| Interview question | Answer to practise |
| --- | --- |
| Where does classification happen? | Intake returns validated missing fields and routes either to an interrupt or planning. The graph separately checks evidence after collection and records each allowed broadening. |
| What makes the search model-driven? | The model picks a call from the eligible query menu. Python validates its arguments against the plan before the tool reaches Adzuna. |
| How does resume avoid duplicated work? | The same graph, thread, and interrupt ID are required. The clarification node pauses before provider work and records each submitted answer afterward. |
| How are pay and skills counted? | Python recomputes quartiles from annualized midpoint observations in one currency. It merges explicit skill aliases and counts each canonical skill once per ad. |
| What if the model or jobs provider fails? | Bounded retries and fallback cover eligible model failures. An exhausted budget preserves available evidence. A transport failure before any successful collection is blocked, while a successful empty result can produce a provisional brief. |
| What does “Hard to fill” establish? | It is an employer-side heuristic based on recent posting activity, employer spread, and recurring skills. Direct evidence of candidate supply or time-to-hire would be needed for a stronger conclusion. |
