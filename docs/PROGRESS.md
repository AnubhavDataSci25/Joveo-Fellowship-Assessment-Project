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
