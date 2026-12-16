"""
Peter Lynch (growth at a reasonable price) tab of the Valuations section on the
Stock Analysis page. The calculation lives in valuations/lynch.py; this file
only draws it.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from valuations import lynch
from views.analysis.ui_helpers import fmt_price, layout, verdict_label


def _chart(stocks: list[dict], results: dict, color: dict[str, str]) -> go.Figure | None:
    """P/E against growth + yield, with the lines where Lynch's ratio is 1 and 2."""
    pts = [(s, results[s["symbol"]].details) for s in stocks if results[s["symbol"]].applicable]
    if not pts:
        return None
    top = max(max(d["fair_pe"], d["pe"]) for _, d in pts) * 1.15
    top = max(top, 10)
    fig = go.Figure()
    fig.add_scatter(x=[0, top], y=[0, top], mode="lines", name="Ratio 1 (fair)",
                    line=dict(color="#d64545", dash="dash", width=1.5), hoverinfo="skip")
    fig.add_scatter(x=[0, top], y=[0, top / lynch.LYNCH_GOOD_RATIO], mode="lines",
                    name=f"Ratio {lynch.LYNCH_GOOD_RATIO:g} (cheap)",
                    line=dict(color="#2ca25f", dash="dash", width=1.5), hoverinfo="skip")
    for s, d in pts:
        fig.add_scatter(x=[d["fair_pe"]], y=[d["pe"]], mode="markers+text", name=s["symbol"],
                        text=[s["symbol"]], textposition="top center", showlegend=False,
                        marker=dict(size=12, color=color[s["symbol"]]),
                        hovertemplate=f"{s['symbol']}<br>Growth + yield %{{x:.1f}}%<br>"
                                      "P/E %{y:.1f}<extra></extra>")
    fig = layout(fig, 320)
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(title="Growth % + dividend yield %", range=[0, top])
    fig.update_yaxes(title="P/E", range=[0, top])
    return fig


def render(stocks: list[dict], color: dict[str, str]) -> None:
    """Draw the Lynch tab for 1 or more stocks (``color``: symbol -> marker colour)."""
    single = len(stocks) == 1
    auto = {s["symbol"]: lynch.lynch_auto_growth(s) for s in stocks}
    c1, c2 = st.columns([1, 3])
    lo, hi = lynch.LYNCH_GROWTH_CAP
    with c1:
        own = st.toggle("Set growth myself", key="lynch_own_growth",
                        help="Off: each stock uses its own historical EPS growth (analyst "
                             f"estimate as fallback), capped at {lo:.0%}-{hi:.0%}. On: one "
                             "growth rate for every stock.")
    with c2:
        first = auto[stocks[0]["symbol"]][0]
        default_g = first * 100 if single and first is not None else 10.0
        growth = st.slider("Expected earnings growth per year", 0.0, 40.0,
                           round(default_g * 2) / 2, 0.5, format="%.1f%%", key="lynch_growth",
                           disabled=not own) / 100
    results = {s["symbol"]: lynch.compute(s, growth=growth if own else None) for s in stocks}

    if single:
        s, v = stocks[0], results[stocks[0]["symbol"]]
        if not v.applicable:
            st.info(v.reason)
            return
        det = v.details
        c = st.columns(4)
        c[0].metric("Lynch ratio", f"{det['ratio']:.2f}", border=True,
                    help=f"(growth {det['growth'] * 100:.1f} + yield "
                         f"{det['dividend_yield'] * 100:.1f}) / P/E {det['pe']:.1f}. Below 1 poor, "
                         f"1.5 okay, {lynch.LYNCH_GOOD_RATIO:g}+ what Lynch looked for.")
        c[1].metric("Fair value / share", fmt_price(v.fair_value, s), border=True,
                    help=f"EPS × fair P/E of {det['fair_pe']:.1f} (growth % + yield %): the "
                         "price at which the ratio is 1.")
        c[2].metric("Upside", f"{v.upside:+.0%}" if v.upside is not None else "–", border=True,
                    help=f"Fair value / price ({fmt_price(v.price, s)}) - 1.")
        c[3].metric("Verdict", verdict_label(v), border=True,
                    help=f"Undervalued at a ratio of {lynch.LYNCH_GOOD_RATIO:g}+ (price below "
                         f"{fmt_price(v.buy_below, s)}), fair from 1 to "
                         f"{lynch.LYNCH_GOOD_RATIO:g}, overvalued below 1.")
        peg = f"{det['peg']:.2f}" if det["peg"] is not None else "–"
        st.caption(f"Growth {det['growth']:.1%} ({det['growth_source']}) · dividend yield "
                   f"{det['dividend_yield']:.1%} · P/E {det['pe']:.1f} · classic PEG {peg} "
                   f"(below 1 is cheap) · Lynch category: **{det['category']}**.")
        if v.reason:
            st.caption(f"⚠️ {v.reason}")
    else:
        rows = {}
        for s in stocks:
            v = results[s["symbol"]]
            det = v.details
            rows[s["symbol"]] = {
                "Growth": f"{det['growth']:.1%}" if det else "–",
                "Yield": f"{det['dividend_yield']:.1%}" if det else "–",
                "P/E": f"{det['pe']:.1f}" if det else "–",
                "Lynch ratio": f"{det['ratio']:.2f}" if det else "–",
                "PEG": f"{det['peg']:.2f}" if det and det["peg"] is not None else "–",
                "Fair value": fmt_price(v.fair_value, s),
                "Price": fmt_price(v.price, s),
                "Verdict": verdict_label(v),
                "Category": det["category"] if det else "–",
                "Note": v.reason,
            }
        st.dataframe(pd.DataFrame(rows).T, width="stretch", column_config={
            "Lynch ratio": st.column_config.TextColumn(
                help="(Growth % + yield %) / P/E. Below 1 poor, 2+ what Lynch looked for."),
            "PEG": st.column_config.TextColumn(help="P/E / growth %. Below 1 is cheap."),
            "Growth": st.column_config.TextColumn(
                help="Historical EPS growth (analyst estimate as fallback), or your input.")})

    fig = _chart(stocks, results, color)
    if fig is not None:
        st.markdown("**P/E against growth**", help=(
            "Each dot is a stock. Below the red line the P/E is lower than growth + yield "
            "(ratio above 1); below the green line it is less than half (ratio above 2)."))
        st.plotly_chart(fig, width="stretch", key="lynch_chart")
