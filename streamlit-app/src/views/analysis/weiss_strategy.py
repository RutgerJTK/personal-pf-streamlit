"""
Geraldine Weiss (dividend-yield theory) tab of the Valuations section on the
Stock Analysis page. The calculation itself lives in valuations/weiss.py; this
file only draws it.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from valuations import weiss
from views.analysis.ui_helpers import fmt_price, layout, verdict_label

LOOKBACKS = {"5Y": 5, "10Y": 10}


def render(stocks: list[dict], color: dict[str, str]) -> None:
    """Draw the Weiss tab for 1 or more stocks (``color``: symbol -> line colour)."""
    single = len(stocks) == 1
    lookback = st.segmented_control("Lookback", ["5Y", "10Y"], default="10Y", key="weiss_lookback",
                                    help="Years of history used for the high and low yield.") or "10Y"
    results = {s["symbol"]: weiss.compute(s, lookback_years=LOOKBACKS[lookback]) for s in stocks}

    # Quality first: Weiss only applied the yield bands to blue chips.
    st.markdown("**Blue-chip quality checks**", help=(
        "Geraldine Weiss only used the yield method on established dividend payers. These are "
        "the screens Yahoo data allows; her S&P rating, earnings (7 of 12 years up) and "
        "institutional-holder screens can't be checked here."))
    first = results[stocks[0]["symbol"]].checks
    table = pd.DataFrame({s["symbol"]: [
        ("✅ " if c["passed"] else "❌ " if c["passed"] is False else "") + c["value"]
        for c in results[s["symbol"]].checks] for s in stocks},
        index=[c["check"] for c in first])
    table.insert(0, "Rule", [c["rule"] for c in first])
    st.dataframe(table, width="stretch")
    st.caption("Yearly totals come from Yahoo's dividend history: special dividends, "
               "stock splits in old data or a change of payout currency can show up as a "
               "raise or cut.")

    st.markdown("**Yield bands**")
    if single:
        s, v = stocks[0], results[stocks[0]["symbol"]]
        if not v.applicable:
            st.info(v.reason)
            return
        det = v.details
        c = st.columns(4)
        c[0].metric("Current yield", f"{det['current_yield']:.2%}", border=True,
                    help=f"Dividends of the last 12 months ({fmt_price(det['dividend_ttm'], s)}) / price.")
        c[1].metric("Undervalued below", fmt_price(v.buy_below, s), border=True,
                    help=f"Current dividend / historically high yield ({det['yield_high']:.2%}, "
                         "95th percentile).")
        c[2].metric("Overvalued above", fmt_price(v.sell_above, s), border=True,
                    help=f"Current dividend / historically low yield ({det['yield_low']:.2%}, "
                         "5th percentile).")
        c[3].metric("Verdict", verdict_label(v), border=True, help=(
            f"Price {fmt_price(v.price, s)}. Undervalued within {det['near']:.0%} of the undervalued "
            f"price, overvalued within {det['near']:.0%} of the overvalued price."))
        st.caption(f"High yield {det['yield_high']:.2%} · low yield {det['yield_low']:.2%} · "
                   f"average {det['yield_avg']:.2%} (since {det['from']:%b %Y}). Price "
                   f"{fmt_price(v.price, s)}, dividend last 12 months {fmt_price(det['dividend_ttm'], s)}.")
    else:
        rows = {}
        for s in stocks:
            v = results[s["symbol"]]
            det = v.details
            rows[s["symbol"]] = {
                "Price": fmt_price(v.price, s),
                "Current yield": f"{det['current_yield']:.2%}" if det else "–",
                "High yield": f"{det['yield_high']:.2%}" if det else "–",
                "Low yield": f"{det['yield_low']:.2%}" if det else "–",
                "Undervalued below": fmt_price(v.buy_below, s),
                "Overvalued above": fmt_price(v.sell_above, s),
                "Verdict": verdict_label(v),
                "Note": v.reason,
            }
        st.dataframe(pd.DataFrame(rows).T, width="stretch")

    shown = [s for s in stocks if results[s["symbol"]].applicable]
    per_row = 1 if len(shown) == 1 else 2
    for i in range(0, len(shown), per_row):
        row = st.columns(per_row)
        for c, s in zip(row, shown[i:i + per_row]):
            with c:
                b = results[s["symbol"]].details["bands"]
                fig = go.Figure()
                fig.add_scatter(x=b.index, y=b["overvalued"], name="Overvalued (low yield)",
                                mode="lines", line=dict(color="#d64545", width=1.5, dash="dash"),
                                hovertemplate="Overvalued above %{y:,.2f}<extra></extra>")
                fig.add_scatter(x=b.index, y=b["undervalued"], name="Undervalued (high yield)",
                                mode="lines", line=dict(color="#2ca25f", width=1.5, dash="dash"),
                                hovertemplate="Undervalued below %{y:,.2f}<extra></extra>")
                fig.add_scatter(x=b.index, y=b["price"], name=s["symbol"], mode="lines",
                                line=dict(color=color[s["symbol"]], width=2),
                                hovertemplate="Price %{y:,.2f} " + (s["currency"] or "")
                                + "<extra></extra>")
                if not single:
                    st.markdown(f"**{s['symbol']}**")
                st.plotly_chart(layout(fig, 380 if single else 300), width="stretch",
                                key=f"weiss_{s['symbol']}")
    if shown:
        st.caption("The dashed lines are each day's trailing 12-month dividend divided by the "
                   "high and low yield, so they step up when the dividend is raised. Price near "
                   "the green line: historically cheap. Near the red line: historically expensive.")
