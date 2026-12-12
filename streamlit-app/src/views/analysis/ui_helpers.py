"""
Small display helpers shared by the Stock Analysis page and its valuation tabs.
"""
import plotly.graph_objects as go

import stock_metrics as sm
from valuations import FAIR, NA, OVERVALUED, UNDERVALUED, Valuation

VERDICT_ICON = {UNDERVALUED: "🟢", FAIR: "🟡", OVERVALUED: "🔴", NA: "⚪"}


def layout(fig: go.Figure, height: int, pct_axis: bool = False) -> go.Figure:
    """House style for every chart on the page."""
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.18, title=None),
                      xaxis=dict(title=None), yaxis=dict(title=None))
    if pct_axis:
        fig.update_yaxes(tickformat=".1%")
    return fig


def fmt_price(value, stock: dict) -> str:
    """A per-share amount in the stock's quoted currency, e.g. '123.45 USD'."""
    return sm.format_value("week52_high", value, stock["currency"])


def verdict_label(v: Valuation) -> str:
    return f"{VERDICT_ICON[v.verdict]} {v.verdict}"
