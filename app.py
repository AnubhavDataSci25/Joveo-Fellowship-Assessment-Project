"""Streamlit entry point for Talent Market Scout."""

import streamlit as st
from pydantic import ValidationError
from streamlit.errors import StreamlitSecretNotFoundError

from src.agent.graph import MissingClarificationError
from src.config import ConfigurationError, load_settings
from src.schemas.brief import MarketBrief
from src.schemas.common import RunStatus
from src.schemas.hiring import SearchPlan
from src.ui.charts import frequency_chart, pay_chart
from src.ui.session import BrowserRun, start_browser_run
from src.utils.export import markdown_text, render_markdown, serialize_brief
from src.utils.messages import ERROR_ACTIONS

RUN_KEY = "talent_scout_run"
CHART_CONFIG = {"displayModeBar": False}


def _server_settings():
    try:
        defaults = st.secrets.to_dict()
    except StreamlitSecretNotFoundError:
        defaults = {}
    return load_settings(defaults=defaults)


def _request_form() -> None:
    with st.form("hiring_request"):
        st.subheader("Hiring request")
        request = st.text_area(
            "Role and location",
            placeholder="Data Analyst in Austin, Texas",
            height=112,
            max_chars=4000,
            help="You can include seniority, work mode, preferred currency, or date constraints.",
        )
        provider = st.selectbox(
            "Model provider",
            ["google", "groq"],
            format_func={"google": "Gemini", "groq": "Groq"}.__getitem__,
        )
        review = st.checkbox("Review the search plan before collection")
        st.caption("Analysis sends permitted job-ad excerpts to the model provider.")
        submitted = st.form_submit_button("Generate brief", type="primary")

    if not submitted:
        return
    if not request.strip():
        st.warning("Enter a hiring request to start.")
        return
    try:
        with st.spinner("Preparing your search and brief…"):
            st.session_state[RUN_KEY] = start_browser_run(
                _server_settings(),
                provider,
                request.strip(),
                review_plan=review,
            )
    except ConfigurationError as exc:
        st.error(markdown_text(str(exc)))
        return
    except Exception:  # noqa: BLE001 - never render secrets from an SDK or server exception
        st.error(
            "The run could not start. Check the server configuration and provider access."
        )
        return
    st.rerun()


def _pending_form(run: BrowserRun) -> None:
    pending = run.result.interrupts[0]
    payload = pending.value
    kind = payload["type"]
    with st.form(f"pending_{pending.id}"):
        if kind == "clarification":
            st.subheader("Clarify the request")
            for question in payload["questions"]:
                st.markdown(markdown_text(question))
            response = st.text_area("Your answer", max_chars=4000)
            submitted = st.form_submit_button("Continue", type="primary")
        else:
            st.subheader("Review the search plan")
            plan = SearchPlan.model_validate(payload["plan"])
            required_title = next(
                title
                for title in plan.title_variants
                if title.casefold() == payload["required_title"].casefold()
            )
            st.markdown(f"**Requested title** {markdown_text(required_title)}")
            st.markdown(
                f"**Location** {markdown_text(plan.location)} ({plan.country_code.upper()})"
            )
            if plan.date_range:
                st.markdown(
                    f"**Dates** {plan.date_range.start} to {plan.date_range.end}"
                )
            else:
                st.markdown(f"**Lookback** {plan.lookback_days} days")
            st.markdown(f"**Posting target** {plan.target_postings}")
            aliases = [
                title for title in plan.title_variants if title != required_title
            ]
            chosen = (
                st.multiselect("Additional titles", aliases, default=aliases)
                if aliases
                else []
            )
            response = {"title_variants": [required_title, *chosen]}
            submitted = st.form_submit_button("Approve and search", type="primary")

    if not submitted:
        return
    if isinstance(response, str) and not response.strip():
        st.warning("Enter an answer to continue.")
        return
    try:
        with st.spinner("Continuing the run…"):
            run.resume(interrupt_id=pending.id, kind=kind, response=response)
    except MissingClarificationError:
        st.error("This checkpoint has expired. Start a new run to continue.")
        return
    except Exception:  # noqa: BLE001 - preserve a safe error boundary around external calls
        run.close()
        st.session_state.pop(RUN_KEY, None)
        st.error("The run could not continue. Start a new run to retry.")
        return
    st.rerun()


def _overview(brief: MarketBrief) -> None:
    outlook = brief.hiring_outlook
    suffix = " · provisional" if outlook.provisional else ""
    with st.container(border=True):
        st.subheader("Hiring outlook")
        st.markdown(f"**{outlook.label.value}{suffix}**")
        st.markdown(markdown_text(outlook.reason))
    st.subheader("Insights")
    for insight in brief.insights:
        with st.container(border=True):
            st.markdown(f"**{insight.dimension.value.title()}**")
            st.markdown(markdown_text(insight.finding))
            st.caption(
                f"{insight.confidence.value} confidence · {insight.supporting_postings} supporting postings"
            )
            if insight.caveat:
                st.caption(markdown_text(insight.caveat))
            if insight.evidence_ids:
                with st.expander("Supporting source IDs"):
                    st.text(", ".join(insight.evidence_ids))

    rec = brief.recommendations
    st.subheader("Recommendations")
    st.markdown(
        f"**Job title** {markdown_text(rec.suggested_title or 'Insufficient evidence')}"
    )
    st.markdown(
        f"**Skills** {markdown_text(', '.join(rec.top_skills) or 'Insufficient evidence')}"
    )
    if band := rec.salary_band:
        st.markdown(
            f"**Salary band** {band.currency} {band.minimum:,.2f}–{band.maximum:,.2f} "
            f"({band.period.value})"
        )
    else:
        st.markdown("**Salary band** Insufficient evidence")
    st.caption(markdown_text(rec.rationale))


def _market_charts(brief: MarketBrief) -> None:
    metrics = brief.metrics
    left, right = st.columns(2)
    with left:
        st.subheader("Top employers")
        if metrics.demand.top_employers:
            st.plotly_chart(
                frequency_chart(metrics.demand.top_employers), config=CHART_CONFIG
            )
        else:
            st.caption("Employer names were unavailable in the retained ads.")
    with right:
        st.subheader("Top skills")
        if metrics.skills.top_skills:
            st.plotly_chart(
                frequency_chart(metrics.skills.top_skills), config=CHART_CONFIG
            )
        else:
            st.caption("The reviewed excerpts did not support any skill counts.")
    if metrics.demand.recency:
        st.markdown("**Recent postings**")
        st.text(
            " · ".join(
                f"{bucket.days} days: {bucket.count}"
                for bucket in metrics.demand.recency
            )
        )


def _compensation(brief: MarketBrief) -> None:
    pay = brief.metrics.compensation
    counts = st.columns(3)
    counts[0].metric("Pay disclosures", pay.disclosed.count)
    counts[1].metric(
        "Disclosure share",
        "—" if pay.disclosure_share_pct is None else f"{pay.disclosure_share_pct:.1f}%",
    )
    counts[2].metric("Usable salary ranges", pay.usable.count)
    if distribution := pay.distribution:
        st.subheader("Annualized salary midpoints")
        st.plotly_chart(pay_chart(distribution), config=CHART_CONFIG)
        st.text(
            f"{distribution.currency} · Q1 {distribution.q1:,.2f} · "
            f"Median {distribution.median:,.2f} · Q3 {distribution.q3:,.2f}"
        )
    else:
        st.info("The selected currency cohort has no usable annualized pay.")


def _sources(brief: MarketBrief) -> None:
    if brief.sources:
        st.dataframe(
            [
                {
                    "Source ID": item.evidence_id,
                    "Provider": item.provider,
                    "Posting": str(item.url),
                }
                for item in brief.sources
            ],
            hide_index=True,
            column_config={
                "Posting": st.column_config.LinkColumn(
                    "Posting", display_text="Open posting"
                )
            },
        )
    else:
        st.info("This brief has no source-linked postings.")
    with st.expander("Run details"):
        st.text(f"Run ID {brief.run_id}")
        for attempt in brief.run_notes.search_attempts:
            st.markdown(
                markdown_text(
                    f"Search {attempt.attempt + 1} · {attempt.postings_retrieved} fetched · {', '.join(attempt.plan.title_variants)}"
                )
            )
        for exchange in brief.run_notes.questions_and_answers:
            for question in exchange.questions:
                st.markdown(markdown_text(question))
            st.text(exchange.answer)
        for assumption in brief.run_notes.assumptions:
            st.caption(markdown_text(assumption))


def _report(brief: MarketBrief) -> None:
    st.subheader(markdown_text(f"{brief.request.role} · {brief.request.location}"))
    st.markdown(markdown_text(brief.summary))
    notes = brief.run_notes
    for column, label, value in zip(
        st.columns(4),
        ["Retrieved", "Unique", "Relevant", "Reviewed"],
        [
            notes.postings_retrieved,
            notes.postings_unique,
            notes.postings_relevant,
            notes.postings_analysed,
        ],
        strict=True,
    ):
        column.metric(label, value, border=True)
    overview, market, pay, sources = st.tabs(
        ["Overview", "Demand and skills", "Compensation", "Sources"]
    )
    with overview:
        _overview(brief)
    with market:
        _market_charts(brief)
    with pay:
        _compensation(brief)
    with sources:
        _sources(brief)
    json_download, markdown_download = st.columns(2)
    json_download.download_button(
        "Download JSON",
        serialize_brief(brief),
        file_name="brief.json",
        mime="application/json",
        on_click="ignore",
        width="stretch",
    )
    markdown_download.download_button(
        "Download Markdown",
        render_markdown(brief),
        file_name="brief.md",
        mime="text/markdown",
        on_click="ignore",
        width="stretch",
    )


def _show_run(run: BrowserRun) -> None:
    if run.result.interrupts:
        _pending_form(run)
        return
    state = run.result.value
    if state["status"] == RunStatus.BLOCKED:
        st.error("Run blocked")
        if missing := state.get("missing_fields"):
            st.text("Missing details: " + ", ".join(missing))
    elif state["status"] == RunStatus.PARTIAL:
        st.warning("Partial brief")
    else:
        st.success("Brief ready")
    for warning in state.get("warnings", []):
        st.caption(markdown_text(warning))
    for error in state.get("errors", []):
        st.caption(
            ERROR_ACTIONS.get(
                error["kind"], "Review the run details and retry if needed."
            )
        )
    if state.get("brief"):
        try:
            brief = MarketBrief.model_validate(state["brief"])
        except ValidationError:
            st.error("The saved brief is invalid. Start a new run to regenerate it.")
        else:
            _report(brief)


def main() -> None:
    st.set_page_config(page_title="Talent Market Scout", layout="wide")
    with st.container(width=1120):
        heading, actions = st.columns([4, 1], vertical_alignment="center")
        heading.title("Talent Market Scout")
        run = st.session_state.get(RUN_KEY)
        if run is None:
            st.caption("Turn a hiring request into an evidence-linked market brief.")
            _request_form()
            return
        if actions.button("New run", width="stretch"):
            run.close()
            del st.session_state[RUN_KEY]
            st.rerun()
        _show_run(run)


main()
