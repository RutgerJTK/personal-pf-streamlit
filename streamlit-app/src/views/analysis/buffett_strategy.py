"""
Warren Buffett (owner earnings) tab of the Valuations section on the Stock Analysis
page. The calculation lives in valuations/buffett.py; this file only draws it.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import stock_metrics as sm
from valuations import buffett
from views.analysis.ui_helpers import checks_table, fmt_price, layout, verdict_label


def render(stocks: list[dict], color: dict[str, str]) -> None:
    """Draw the Buffett tab for 1 or more stocks (``color``: symbol -> bar colour)."""
    single = len(stocks) == 1
    d = buffett.BUFFETT_DEFAULTS
    c1, c2, c3 = st.columns(3)
    rate = c1.slider("Discount rate", 5.0, 15.0, d["discount_rate"] * 100, 0.5, format="%.1f%%",
                     key="buffett_rate", help="The yearly return you demand. Buffett used the "
                     "long-term government bond rate plus a margin; 8-10% is common.") / 100
    maint = c2.slider("Maintenance share of capex", 50, 100, int(d["maintenance_share"] * 100), 5,
                      format="%d%%", key="buffett_maint",
                      help="The part of capital spending needed just to stay as strong as now. "
                           "100% is conservative; lower it for companies spending a lot on "
                           "growth (new stores, factories).") / 100
    with c3:
        own = st.toggle("Set growth myself", key="buffett_own_growth",
                        help="Off: each stock's own owner-earnings growth (net income or "
                             "revenue as fallback), capped at 0-15%. On: one rate for all.")
        growth = st.slider("Growth years 1-5", -10.0, 30.0, 5.0, 0.5, format="%.1f%%",
                           key="buffett_growth", disabled=not own,
                           label_visibility="collapsed") / 100
    results = {s["symbol"]: buffett.compute(s, discount_rate=rate, maintenance_share=maint,
                                            growth=growth if own else None) for s in stocks}

    if single:
        s, v = stocks[0], results[stocks[0]["symbol"]]
        det = v.details
        if v.fair_value is None:
            st.info(v.reason)
        else:
            oey = det.get("oe_yield")
            c = st.columns(4)
            c[0].metric("Fair value / share", fmt_price(v.fair_value, s), border=True,
                        help="Present value of future owner earnings, plus cash minus debt, per share.")
            c[1].metric("Owner-earnings yield", f"{oey:.1%}" if oey is not None else "–", border=True,
                        help=f"Owner earnings / market cap. Buffett liked about "
                             f"{buffett.BUFFETT_HURDLE:.0%} from the start.")
            c[2].metric("Upside", f"{v.upside:+.0%}" if v.upside is not None else "–", border=True,
                        help=f"Fair value / price ({fmt_price(v.price, s)}) - 1.")
            c[3].metric("Verdict", verdict_label(v), border=True,
                        help=f"Undervalued at least {buffett.DCF_MARGIN:.0%} below fair value "
                             f"(buy below {fmt_price(v.buy_below, s)}), overvalued above it.")
            ccy = det["statement_currency"] or s["major_currency"]
            st.caption(f"Owner earnings {sm.compact(det['base'])} {ccy} a year (average of the "
                       f"last {det['base_years']} fiscal years), growth {det['growth']:.1%} "
                       f"({det['growth_source']}), net cash {sm.compact(det['net_cash'])} {ccy}.")
            if v.reason:
                st.caption(f"⚠️ {v.reason}")
    else:
        rows = {}
        for s in stocks:
            v = results[s["symbol"]]
            det = v.details
            oey = det.get("oe_yield")
            rows[s["symbol"]] = {
                "Fair value": fmt_price(v.fair_value, s),
                "Price": fmt_price(v.price, s),
                "Upside": f"{v.upside:+.0%}" if v.upside is not None else "–",
                "Owner-earnings yield": f"{oey:.1%}" if oey is not None else "–",
                "Verdict": verdict_label(v),
                "Growth used": f"{det['growth']:.1%}" if "growth" in det else "–",
                "Note": v.reason,
            }
        st.dataframe(pd.DataFrame(rows).T, width="stretch", column_config={
            "Owner-earnings yield": st.column_config.TextColumn(
                help=f"Owner earnings / market cap. Buffett liked about {buffett.BUFFETT_HURDLE:.0%}.")})

    st.markdown("**Moat and quality checks**", help=(
        "Footprints of a durable competitive advantage in the numbers, from the years Yahoo "
        "has (about 4). The moat itself and management need your own judgement."))
    st.dataframe(checks_table(stocks, results), width="stretch")

    shown = [s for s in stocks if not results[s["symbol"]].details["table"].empty]
    if not shown:
        return
    if len(shown) == 1:
        pick = shown[0]
    else:
        # Ask once, then look the stock up (a widget inside the loop would be created per stock).
        chosen = st.selectbox("Owner earnings for", [s["symbol"] for s in shown], key="buffett_pick")
        pick = next(s for s in shown if s["symbol"] == chosen)
    t = results[pick["symbol"]].details["table"]
    st.markdown("**Net income and owner earnings per year**", help=(
        "Owner earnings = net income + depreciation & amortisation - maintenance capex + "
        "change in working capital. Well below net income means the profit needs heavy "
        "reinvestment just to keep the business going."))
    years = [str(y) for y in t.index.year]
    fig = go.Figure()
    fig.add_bar(x=years, y=t["net_income"], name="Net income", marker_color="#9aa5b1",
                hovertemplate="Net income %{y:.3s}<extra></extra>")
    fig.add_bar(x=years, y=t["owner_earnings"], name="Owner earnings",
                marker_color=color[pick["symbol"]],
                hovertemplate="Owner earnings %{y:.3s}<extra></extra>")
    fig = layout(fig, 280)
    fig.update_layout(barmode="group")
    fig.update_yaxes(tickformat=".2s")
    st.plotly_chart(fig, width="stretch", key="buffett_chart")
