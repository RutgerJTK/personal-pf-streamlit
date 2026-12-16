"""
Charlie Munger (return on invested capital) tab of the Valuations section on the
Stock Analysis page. The calculation lives in valuations/munger.py; this file
only draws it.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import stock_metrics as sm
from valuations import munger
from views.analysis.ui_helpers import checks_table, fmt_price, layout, verdict_label


def render(stocks: list[dict], color: dict[str, str]) -> None:
    """Draw the Munger tab for 1 or more stocks (``color``: symbol -> line colour)."""
    single = len(stocks) == 1
    c1, c2 = st.columns(2)
    rate = c1.slider("Cost of capital (discount rate)", 5.0, 15.0,
                     munger.MUNGER_DEFAULTS["discount_rate"] * 100, 0.5, format="%.1f%%",
                     key="munger_rate", help="The return investors demand. ROIC above it "
                     "creates value, below it destroys value.") / 100
    with c2:
        own = st.toggle("Set growth myself", key="munger_own_growth",
                        help="Off: each stock's own operating-profit growth (revenue as "
                             "fallback), capped at 0-15%. On: one rate for all.")
        growth = st.slider("Growth years 1-5", -10.0, 30.0, 5.0, 0.5, format="%.1f%%",
                           key="munger_growth", disabled=not own,
                           label_visibility="collapsed") / 100
    results = {s["symbol"]: munger.compute(s, discount_rate=rate, growth=growth if own else None)
               for s in stocks}

    if single:
        s, v = stocks[0], results[stocks[0]["symbol"]]
        det = v.details
        if v.fair_value is None:
            st.info(v.reason)
        else:
            c = st.columns(4)
            c[0].metric("ROIC (3-yr avg)", f"{det['roic']:.1%}", border=True,
                        help=f"NOPAT / invested capital. {det['spread']:+.1%} versus the "
                             f"{rate:.1%} cost of capital.")
            c[1].metric("Fair value / share", fmt_price(v.fair_value, s), border=True,
                        help="Value-driver model: NOPAT × (1 - growth / ROIC), discounted, plus "
                             "cash minus debt, per share.")
            c[2].metric("Upside", f"{v.upside:+.0%}" if v.upside is not None else "–", border=True,
                        help=f"Fair value / price ({fmt_price(v.price, s)}) - 1.")
            c[3].metric("Verdict", verdict_label(v), border=True,
                        help=f"Undervalued at least {munger.DCF_MARGIN:.0%} below fair value "
                             f"(buy below {fmt_price(v.buy_below, s)}), overvalued above it.")
            ccy = det["statement_currency"] or s["major_currency"]
            st.caption(f"NOPAT {sm.compact(det['nopat'])} {ccy} a year (3-yr average), growth "
                       f"{det['growth']:.1%} ({det['growth_source']}), so "
                       f"{det['reinvestment']:.0%} of profit is reinvested and the rest goes to "
                       "owners.")
            if v.reason:
                st.caption(f"⚠️ {v.reason}")
    else:
        rows = {}
        for s in stocks:
            v = results[s["symbol"]]
            det = v.details
            rows[s["symbol"]] = {
                "ROIC (3-yr avg)": f"{det['roic']:.1%}" if "roic" in det else "–",
                "Reinvested": f"{det['reinvestment']:.0%}" if "reinvestment" in det else "–",
                "Fair value": fmt_price(v.fair_value, s),
                "Price": fmt_price(v.price, s),
                "Upside": f"{v.upside:+.0%}" if v.upside is not None else "–",
                "Verdict": verdict_label(v),
                "Note": v.reason,
            }
        st.dataframe(pd.DataFrame(rows).T, width="stretch", column_config={
            "Reinvested": st.column_config.TextColumn(
                help="Growth / ROIC: the share of profit needed to fund the growth.")})

    st.markdown("**Quality checks**", help=(
        "Munger wanted businesses that earn a high return on capital for a long time. "
        "Based on the years Yahoo has (about 4)."))
    st.dataframe(checks_table(stocks, results), width="stretch")

    tables = {s["symbol"]: results[s["symbol"]].details["table"]["roic"].dropna() for s in stocks}
    if not any(len(t) for t in tables.values()):
        return
    st.markdown("**ROIC per year**", help="Return on invested capital at each fiscal year end. "
                "The dashed line is the cost of capital.")
    fig = go.Figure()
    for s in stocks:
        r = tables[s["symbol"]]
        if r.empty:
            continue
        fig.add_scatter(x=r.index.year, y=r.values, name=s["symbol"], mode="lines+markers",
                        line=dict(color=color[s["symbol"]], width=2),
                        hovertemplate=f"{s['symbol']} %{{y:.1%}}<extra></extra>")
    fig.add_hline(y=rate, line=dict(color="#d64545", dash="dash", width=1.5),
                  annotation_text=f"Cost of capital {rate:.1%}", annotation_position="bottom right")
    fig = layout(fig, 280, pct_axis=True)
    fig.update_xaxes(type="linear", dtick=1, tickformat="d")
    st.plotly_chart(fig, width="stretch", key="munger_chart")
