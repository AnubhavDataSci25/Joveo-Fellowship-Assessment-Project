"""Conservative compensation extraction and native-currency annualization."""

import re
from collections.abc import Iterable
from html import unescape
from math import isfinite

from src.schemas.common import SalaryPeriod
from src.schemas.postings import (
    AnnualPay,
    CompensationEvidence,
    NormalizedPosting,
    PayEvidence,
    SalaryIssue,
    SalaryProvenance,
)

CURRENCY_SYMBOLS = {
    "£": "GBP",
    "€": "EUR",
    "₹": "INR",
    "US$": "USD",
    "CA$": "CAD",
    "AU$": "AUD",
}
EXPLICIT_CURRENCIES = frozenset(
    {
        "GBP",
        "USD",
        "EUR",
        "AUD",
        "BRL",
        "CAD",
        "CHF",
        "INR",
        "MXN",
        "NZD",
        "PLN",
        "SGD",
        "ZAR",
    }
)
CURRENCY_TOKEN = r"[A-Z]{3}\b|US\$|CA\$|AU\$|[£€₹]"
NUMBER = r"-?(?:\d{1,2}(?:,\d{2})+,\d{3}|\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?"
PERIODS = {
    "per hour": SalaryPeriod.HOURLY,
    "hourly": SalaryPeriod.HOURLY,
    "/hr": SalaryPeriod.HOURLY,
    "per week": SalaryPeriod.WEEKLY,
    "weekly": SalaryPeriod.WEEKLY,
    "/wk": SalaryPeriod.WEEKLY,
    "per month": SalaryPeriod.MONTHLY,
    "monthly": SalaryPeriod.MONTHLY,
    "/mo": SalaryPeriod.MONTHLY,
    "per year": SalaryPeriod.ANNUAL,
    "annually": SalaryPeriod.ANNUAL,
    "annual": SalaryPeriod.ANNUAL,
    "/yr": SalaryPeriod.ANNUAL,
    "per annum": SalaryPeriod.ANNUAL,
}
PERIOD_TOKEN = "|".join(map(re.escape, PERIODS))
LABEL = r"(?:^|[\n.;])\s*(?:base pay|salary|compensation|pay)\s*:"
DISCLOSURE_LABEL = re.compile(LABEL, re.IGNORECASE)
DISCLOSURE = re.compile(
    rf"(?:^|[\n.;])\s*(?P<quote>(?:base pay|salary|compensation|pay)\s*:\s*"
    rf"(?:(?P<bound>from|up to)\s+)?(?P<currency>{CURRENCY_TOKEN})\s*(?P<low>{NUMBER})"
    rf"(?:\s*(?:to|[-–—])\s*(?P<other_currency>{CURRENCY_TOKEN})?\s*(?P<high>{NUMBER}))?"
    rf"(?:\s*(?P<period>{PERIOD_TOKEN}))?)[ \t]*(?=$|[\n;]|\.(?!\d))",
    re.IGNORECASE,
)
ANNUAL_FACTORS = {
    SalaryPeriod.ANNUAL: 1,
    SalaryPeriod.MONTHLY: 12,
    SalaryPeriod.WEEKLY: 52,
    SalaryPeriod.HOURLY: 40 * 52,
}
WEEKLY_HOURS = re.compile(
    r"(?:^|[\n.;])\s*(?:working )?hours\s*:\s*(\d{1,3}(?:\.\d{1,2})?)\s+(?:hours?\s+)?per week\b",
    re.IGNORECASE,
)
PAID_WEEKS = re.compile(
    r"(?:^|[\n.;])\s*paid weeks\s*:\s*(\d{1,2}(?:\.\d{1,2})?)\s+(?:weeks?\s+)?per year\b",
    re.IGNORECASE,
)


def clean_provider_bounds(
    low: object, high: object
) -> tuple[float | None, float | None, bool]:
    """Keep missing bounds distinct from invalid provider amounts."""
    if any(
        value is not None
        and (
            type(value) not in (int, float)
            or not 0 <= value <= 1e308
            or not isfinite(value)
        )
        for value in (low, high)
    ) or (low is not None and high is not None and low > high):
        return None, None, True
    return (
        float(low) if low is not None else None,
        float(high) if high is not None else None,
        False,
    )


def _disclosure(match: re.Match[str]) -> PayEvidence | None:
    currency_token = match["currency"].upper()
    currency = CURRENCY_SYMBOLS.get(currency_token, currency_token)
    other_token = (match["other_currency"] or currency_token).upper()
    other_currency = CURRENCY_SYMBOLS.get(other_token, other_token)
    lower = float(match["low"].replace(",", ""))
    upper = float(match["high"].replace(",", "")) if match["high"] else lower
    low, high, invalid = clean_provider_bounds(lower, upper)
    if invalid or currency not in EXPLICIT_CURRENCIES or other_currency != currency:
        return None
    bound = (match["bound"] or "").casefold()
    if bound and match["high"]:
        return None
    return PayEvidence(
        salary_min=None if bound == "up to" else low,
        salary_max=None if bound == "from" else high,
        currency=currency,
        salary_period=PERIODS.get((match["period"] or "").casefold()),
    )


def normalize_compensation(posting: NormalizedPosting) -> CompensationEvidence:
    issues = [SalaryIssue.INVALID_PROVIDER_PAY] if posting.provider_pay_invalid else []
    provider_amount_present = (
        posting.salary_min is not None or posting.salary_max is not None
    )
    if posting.salary_is_predicted is True:
        return CompensationEvidence(
            provenance=SalaryProvenance.PREDICTED, issues=issues
        )

    description = unescape(posting.description or "")
    matches = list(DISCLOSURE.finditer(description))
    valid: list[tuple[PayEvidence, str]] = []
    for match in matches:
        pay = _disclosure(match)
        if pay is None:
            issues.append(SalaryIssue.INVALID_DISCLOSURE)
        else:
            valid.append((pay, match["quote"]))

    if len(matches) < len(DISCLOSURE_LABEL.findall(description)):
        issues.append(SalaryIssue.INVALID_DISCLOSURE)
    if valid and any(pay != valid[0][0] for pay, _ in valid[1:]):
        issues.append(SalaryIssue.AMBIGUOUS_DISCLOSURE)
    if valid and not {
        SalaryIssue.INVALID_DISCLOSURE,
        SalaryIssue.AMBIGUOUS_DISCLOSURE,
    }.intersection(issues):
        pay, quote = valid[0]
        result = CompensationEvidence(
            provenance=SalaryProvenance.DISCLOSED,
            disclosure=pay,
            quote=quote,
            issues=issues,
        )
        return _annualize(posting, result, pay, description)

    if provider_amount_present or issues:
        return CompensationEvidence(
            provenance=SalaryProvenance.UNKNOWN,
            issues=list(dict.fromkeys([*issues, SalaryIssue.UNKNOWN_PROVENANCE])),
        )
    return CompensationEvidence(provenance=SalaryProvenance.MISSING)


def _annualize(
    posting: NormalizedPosting,
    result: CompensationEvidence,
    pay: PayEvidence,
    description: str,
) -> CompensationEvidence:
    if pay.salary_period is None:
        result.issues.append(SalaryIssue.MISSING_PERIOD)
    if pay.salary_min is None or pay.salary_max is None:
        result.issues.append(SalaryIssue.OPEN_RANGE)
    if pay.salary_period is None or pay.salary_min is None or pay.salary_max is None:
        return result
    factor = ANNUAL_FACTORS[pay.salary_period]
    uncertain_schedule = (posting.contract_time or "").casefold() == "part_time" or (
        posting.employment_type or ""
    ).casefold() in {"part_time", "contract"}
    if pay.salary_period in (SalaryPeriod.HOURLY, SalaryPeriod.WEEKLY):
        hours = (
            {float(value) for value in WEEKLY_HOURS.findall(description)}
            if pay.salary_period == SalaryPeriod.HOURLY
            else set()
        )
        weeks = {float(value) for value in PAID_WEEKS.findall(description)}
        if (
            len(hours) > 1
            or len(weeks) > 1
            or any(not 0 < value <= 168 for value in hours)
            or any(not 0 < value <= 52 for value in weeks)
        ):
            result.issues.append(SalaryIssue.UNCERTAIN_SCHEDULE)
            return result
        if weeks and (pay.salary_period == SalaryPeriod.WEEKLY or hours):
            uncertain_schedule = False
        factor = next(iter(weeks), 52)
        if pay.salary_period == SalaryPeriod.HOURLY:
            factor *= next(iter(hours), 40)
    if factor != 1 and uncertain_schedule:
        result.issues.append(SalaryIssue.UNCERTAIN_SCHEDULE)
        return result
    annual_min, annual_max = pay.salary_min * factor, pay.salary_max * factor
    if not isfinite(annual_min) or not isfinite(annual_max):
        result.issues.append(SalaryIssue.CONVERSION_OVERFLOW)
        return result
    result.annual_pay = AnnualPay(
        salary_min=annual_min, salary_max=annual_max, currency=pay.currency
    )
    result.annualization_factor = factor
    return result


def currency_cohorts(postings: Iterable[NormalizedPosting]) -> dict[str, list[str]]:
    cohorts: dict[str, dict[str, None]] = {}
    for posting in postings:
        annual_pay = posting.compensation.annual_pay if posting.compensation else None
        if annual_pay is not None:
            cohorts.setdefault(annual_pay.currency, {})[posting.evidence_id] = None
    return {currency: list(ids) for currency, ids in sorted(cohorts.items())}
