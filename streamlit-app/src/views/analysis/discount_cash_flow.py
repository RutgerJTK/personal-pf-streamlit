"""
Discounted cash flow tab of the Valuations section on the Stock Analysis page.
The calculation itself lives in valuations/dcf.py; this file only draws it.
"""
import plotly.graph_objects as go
import pandas as pd
import streamlit as st

import stock_metrics as sm
from valuations import dcf
from views.analysis.ui_helpers import fmt_price, layout, verdict_label


def render(stocks: list[dict], color: dict[str, str]) -> None:
    """Draw the DCF tab for 1 or more stocks (``color``: symbol -> line colour)."""
    single = len(stocks) == 1
    d = dcf.DCF_DEFAULTS
    auto = {s["symbol"]: dcf.dcf_auto_growth(s) for s in stocks}
    c1, c2, c3, c4 = st.columns(4)
    rate = c1.slider("Discount rate", 5.0, 15.0, d["discount_rate"] * 100, 0.5, format="%.1f%%",
                     key="dcf_rate", help="The yearly return you demand. Higher gives a lower "
                     "fair value. 8-10% is common for large, stable companies.") / 100
    term = c2.slider("Terminal growth", 0.0, 4.0, d["terminal_growth"] * 100, 0.25,
                     format="%.2f%%", key="dcf_term", help="Growth forever after the last "
                     "projected year. Keep it near long-run inflation / GDP growth (2-3%).") / 100
    years = c3.slider("Years projected", 5, 20, d["years"], key="dcf_years",
                      help=f"Growth stays at the starting rate for the first "
                           f"{d['high_growth_years']} years, then fades to the terminal rate.")
    with c4:
        own = st.toggle("Set growth myself", key="dcf_own_growth",
                        help="Off: each stock uses its own historical free cash flow growth, "
                             "capped at 0-15%. On: one growth rate for every stock.")
        default_g = auto[stocks[0]["symbol"]][0] * 100 if single else 5.0
        growth = st.slider("Growth years 1-5", -10.0, 30.0, round(default_g * 2) / 2, 0.5,
                           format="%.1f%%", key="dcf_growth", disabled=not own,
                           label_visibility="collapsed") / 100
    params = dict(discount_rate=rate, terminal_growth=term, years=years,
                  high_growth_years=min(d["high_growth_years"], years),
                  growth=growth if own else None)
    if rate <= term:
        st.error("The discount rate must be higher than the terminal growth rate.")
        return
    results = {s["symbol"]: dcf.compute(s, **params) for s in stocks}

    if single:
        s, v = stocks[0], results[stocks[0]["symbol"]]
        if v.fair_value is None:
            st.info(v.reason)
            return
        c = st.columns(4)
        c[0].metric("Fair value / share", fmt_price(v.fair_value, s), border=True,
                    help="Present value of all future free cash flow, plus cash minus debt, "
                         "per share.")
        c[1].metric("Price", fmt_price(v.price, s), border=True)
        c[2].metric("Upside", f"{v.upside:+.0%}" if v.upside is not None else "–", border=True,
                    help="Fair value / price - 1. Positive means the price is below fair value.")
        c[3].metric("Verdict", verdict_label(v), border=True,
                    help=f"Undervalued when the price is at least {dcf.DCF_MARGIN:.0%} below "
                         f"fair value (buy below {fmt_price(v.buy_below, s)}).")
        if v.reason:
            st.caption(f"⚠️ {v.reason}")
    else:
        rows = {}
        for s in stocks:
            v = results[s["symbol"]]
            rows[s["symbol"]] = {
                "Fair value": fmt_price(v.fair_value, s),
                "Price": fmt_price(v.price, s),
                "Upside": f"{v.upside:+.0%}" if v.upside is not None else "–",
                "Verdict": verdict_label(v),
                "Growth used": f"{v.details['growth']:.1%}" if v.details else "–",
                "Note": v.reason,
            }
        st.dataframe(pd.DataFrame(rows).T, width="stretch", column_config={
            "Upside": st.column_config.TextColumn(help="Fair value / price - 1."),
            "Growth used": st.column_config.TextColumn(
                help="Growth for the first 5 years: each stock's own history, or your input.")})

    ok = [s for s in stocks if results[s["symbol"]].applicable]
    if not ok:
        return
    if len(ok) == 1:
        pick = ok[0]
    else:
        # Ask once, then look the stock up (calling the widget inside a loop would
        # create it again for every stock that doesn't match).
        chosen = st.selectbox("Details for", [s["symbol"] for s in ok], key="dcf_pick")
        pick = next(s for s in ok if s["symbol"] == chosen)
    v = results[pick["symbol"]]
    det = v.details
    ccy = det["statement_currency"] or pick["major_currency"]
    pv_flows = sum(f / (1 + rate) ** t for t, f in enumerate(det["flows"], 1))
    st.caption(
        f"{pick['symbol']}: starting free cash flow {sm.compact(det['base_fcf'])} {ccy} "
        f"(average of the last {det['base_years']} fiscal years), growth {det['growth']:.1%} "
        f"({det['growth_source']}), net cash {sm.compact(det['net_cash'])} {ccy}, "
        f"{sm.compact(det['shares'])} shares. The terminal value is "
        f"{det['pv_terminal'] / (det['pv_terminal'] + pv_flows):.0%} "
        "of the total, so the long-term assumptions matter most.")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Projected free cash flow**", help="Each year's expected free cash flow "
                    "(bars, by year from now) and what it is worth today (line).")
        yrs = list(range(1, det["years"] + 1))
        fig = go.Figure()
        fig.add_bar(x=yrs, y=det["flows"], name="Projected", marker_color=color[pick["symbol"]],
                    hovertemplate="Year %{x}: %{y:.3s}<extra></extra>")
        fig.add_scatter(x=yrs, y=[f / (1 + rate) ** t for t, f in zip(yrs, det["flows"])],
                        name="Worth today", mode="lines+markers", line=dict(color="#555"),
                        hovertemplate="Today: %{y:.3s}<extra></extra>")
        fig = layout(fig, 260)
        fig.update_xaxes(type="linear", dtick=1)
        fig.update_yaxes(tickformat=".2s")
        st.plotly_chart(fig, width="stretch", key="dcf_flows")
    with c2:
        st.markdown("**Sensitivity: fair value per share**",
                    help="Fair value for other discount rates (rows) and terminal growth rates "
                         "(columns), with your other inputs unchanged. Shows how much the "
                         "result depends on the assumptions.")
        rates = [r for r in (rate + k * 0.01 for k in (-2, -1, 0, 1, 2)) if r > 0]
        terms = [t for t in (term + k * 0.005 for k in (-1, 0, 1)) if t >= 0]
        table = dcf.dcf_sensitivity(pick, rates, terms, years=years,
                                   high_growth_years=params["high_growth_years"],
                                   growth=params["growth"])
        shown = table.map(lambda x: fmt_price(x, pick) if pd.notna(x) else "–")
        shown.index = [f"{r:.1%}" for r in rates]
        shown.columns = [f"g {t:.2%}" for t in terms]
        st.dataframe(shown, width="stretch")
        st.caption(f"Price now: {fmt_price(pick['price'], pick)}. Rows: discount rate.")
