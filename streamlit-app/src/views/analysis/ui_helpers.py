"""
Small display helpers shared by the Stock Analysis page and its valuation tabs.
"""
import json

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import stock_metrics as sm
from valuations import FAIR, NA, OVERVALUED, STYLE_ICON, UNDERVALUED, Valuation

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


def style_tags(method) -> str:
    """'Best for: 💰 Dividend · 🌱 Dividend growth' for a valuation Method."""
    if not method.best_for:
        return ""
    return "Best for: " + " · ".join(f"{STYLE_ICON[s]} {s}" for s in method.best_for)


def checks_table(stocks: list[dict], results: dict[str, Valuation]) -> pd.DataFrame:
    """Pass/fail checks of a Valuation (``.checks``) as a table: one row per check, a
    Rule column, and one column per stock with ✅ / ❌ before the value."""
    first = results[stocks[0]["symbol"]].checks
    table = pd.DataFrame({s["symbol"]: [
        ("✅ " if c["passed"] else "❌ " if c["passed"] is False else "") + c["value"]
        for c in results[s["symbol"]].checks] for s in stocks},
        index=[c["check"] for c in first])
    table.insert(0, "Rule", [c["rule"] for c in first])
    return table


def keep_height(key: str, reset_on: str = "") -> None:
    """Stop the page jumping when switching tabs inside ``st.container(key=key)``.

    Tabs of different heights make the page shorter or longer; near the bottom of the
    page the browser then scrolls to keep up, and the tab bar moves away from the mouse.
    This script remembers the tallest height the container has had and keeps it as its
    minimum height, so switching tabs never shrinks the page. The memory resets when
    ``reset_on`` changes (e.g. other tickers chosen)."""
    st.html(f"""<script>
(() => {{
  const sel = ".st-key-{key}", token = {json.dumps(reset_on)};
  const attach = (tries) => {{
    const el = document.querySelector(sel);
    if (!el) {{ if (tries > 0) setTimeout(() => attach(tries - 1), 200); return; }}
    if (el.dataset.keepHeightToken !== token) {{
      el.dataset.keepHeightToken = token;
      el.dataset.keepHeightMax = "0";
      el.style.minHeight = "";
    }}
    if (el._keepHeightObserver) return;
    el._keepHeightObserver = new ResizeObserver(() => {{
      const h = el.getBoundingClientRect().height;
      if (h > Number(el.dataset.keepHeightMax || 0)) {{
        el.dataset.keepHeightMax = String(h);
        el.style.minHeight = h + "px";
      }}
    }});
    el._keepHeightObserver.observe(el);
  }};
  attach(25);
}})();
</script>""", unsafe_allow_javascript=True)
