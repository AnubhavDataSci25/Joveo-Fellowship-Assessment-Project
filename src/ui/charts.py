"""Charts derived from validated brief data."""

from html import escape
from math import ceil

import plotly.graph_objects as go

from src.schemas.brief import NamedCount, PayDistribution

TEAL = "#147767"
GOLD = "#B66123"


def frequency_chart(items: list[NamedCount]) -> go.Figure:
    ranked = items[:8]
    step = max(1, ceil(max((item.count for item in ranked), default=0) / 5))
    chart = go.Figure(
        go.Bar(
            x=[item.count for item in ranked],
            y=[escape(item.name) for item in ranked],
            orientation="h",
            marker_color=TEAL,
            width=0.62,
            text=[item.count for item in ranked],
            textposition="auto",
            hovertemplate="%{y}<br>%{x} postings<extra></extra>",
        )
    )
    chart.update_layout(
        height=max(235, 52 + 32 * len(ranked)),
        margin={"l": 0, "r": 18, "t": 8, "b": 28},
        yaxis={"autorange": "reversed", "automargin": True},
        xaxis={
            "rangemode": "tozero",
            "tickformat": ",d",
            "dtick": step,
            "title": "Postings",
        },
    )
    return chart


def pay_chart(distribution: PayDistribution) -> go.Figure:
    currency = distribution.currency
    chart = go.Figure()
    chart.add_scatter(
        x=[distribution.q1, distribution.q3],
        y=[0, 0],
        mode="lines+markers",
        name="Middle 50%",
        line={"color": TEAL, "width": 13},
        marker={"size": 12},
        hovertemplate=f"{currency} %{{x:,.2f}}<extra>Quartile</extra>",
    )
    chart.add_scatter(
        x=[distribution.median],
        y=[0],
        mode="markers",
        name="Median",
        marker={"color": GOLD, "size": 17, "symbol": "diamond"},
        hovertemplate=f"{currency} %{{x:,.2f}}<extra>Median</extra>",
    )
    chart.update_layout(
        height=185,
        margin={"l": 8, "r": 16, "t": 22, "b": 34},
        xaxis={
            "tickformat": "~s",
            "title": f"{currency} · {distribution.period.value}",
        },
        yaxis={"visible": False, "fixedrange": True, "range": [-1, 1]},
        legend={"orientation": "h", "x": 0, "y": 1.12},
    )
    return chart
