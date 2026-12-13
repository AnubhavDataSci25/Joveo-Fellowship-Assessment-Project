# Genuine sample runs

Both genuine bundles are pending. Synthetic regression data stays in the tests.

| Scenario | Intended bundle | Status |
| --- | --- | --- |
| Clear request `Data Analyst, Bangalore` | `samples/clear_request/` | Awaiting a permitted live run and usable source evidence |
| Ambiguous request `Engineer, Texas` | `samples/ambiguous_request/` | Awaiting a permitted live run and actual clarification answers |

Configure free-tier credentials locally and confirm that the intended model processing, retention, and sharing are permitted for the account. Capture to an ignored staging directory first.

```powershell
python main.py "Data Analyst, Bangalore" --brief --record-interaction --output-dir artifacts/live-clear
python main.py "Engineer, Texas" --brief --record-interaction --output-dir artifacts/live-ambiguous
```

Add `--provider groq` to select Groq when using `GROQ_API_KEY`.

Answer the questions the agent actually asks for the ambiguous case. For example, an intended hiring scope could be software engineering in Austin. If Bangalore coverage is too sparse, document the observed limitation and capture a clear request in a supported location.

Each run directory contains `brief.json`, `brief.md`, and `interaction.json`. The interaction records the original request, actual questions and replies in order, the UTC start and end times, and elapsed wall time including the clarification wait. Query history and traceable source references are in the brief. A successful empty run is useful diagnostics. A submission sample needs actual permitted posting evidence.

Review the files before promoting a bundle into `samples/`. Keep raw ad payloads and credentials private. Follow the applicable display and attribution terms and confirm account-specific permission for public sharing. [Adzuna API terms](https://developer.adzuna.com/docs/terms_of_service)
