"""
John Templeton (forward P/E, maximum pessimism) tab of the Valuations section on
the Stock Analysis page. The calculation lives in valuations/templeton.py; this
file only draws it.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from valuations import templeton
from views.analysis.ui_helpers import checks_table, fmt_price, layout, verdict_label

LOOKBACKS = {"3Y": 3, "5Y": 5, "10Y": 10}


def render(stocks: list[dict], color: dict[str, str]) -> None:
    """Draw the Templeton tab for 1 or more stocks (``color``: symbol -> line colour)."""
    single = len(stocks) == 1
    lookback = st.segmented_control(
        "Lookback", list(LOOKBACKS), default="5Y", key="templeton_lookback",
        help="Years of history for the usual P/E and the recent high. Yahoo has about 4-5 "
             "years of annual earnings, so 10Y mostly adds nothing to the P/E.") or "5Y"
    results = {s["symbol"]: templeton.compute(s, lookback_years=LOOKBACKS[lookback]) for s in stocks}
    band = templeton.TEMPLETON_DEFAULTS["band"]

    if single:
        s, v = stocks[0], results[stocks[0]["symbol"]]
        det = v.details
        if not v.applicable:
            st.info(v.reason)
        else:
            c = st.columns(4)
            c[0].metric("Forward P/E", f"{det['pe_used']:.1f}", border=True,
                        help=f"Price / {det['eps_source']} earnings per share "
                             f"({fmt_price(det['eps'], s)}).")
            c[1].metric("Usual P/E", f"{det['median_pe']:.1f}", border=True,
                        help=f"Median P/E ({det['median_source']}).")
            c[2].metric("Fair value / share", fmt_price(v.fair_value, s), border=True,
                        help="Forward EPS × usual P/E.")
            c[3].metric("Verdict", verdict_label(v), border=True,
                        help=f"Price {fmt_price(v.price, s)}. Undervalued more than {band:.0%} "
                             f"below fair value (below {fmt_price(v.buy_below, s)}), overvalued "
                             f"more than {band:.0%} above (above {fmt_price(v.sell_above, s)}).")
            if v.reason:
                st.caption(f"⚠️ {v.reason}")
    else:
        rows = {}
        for s in stocks:
            v = results[s["symbol"]]
            det = v.details
            rows[s["symbol"]] = {
                "Forward P/E": f"{det['pe_used']:.1f}" if v.applicable else "–",
                "Usual P/E": f"{det['median_pe']:.1f}" if det.get("median_pe") else "–",
                "Fair value": fmt_price(v.fair_value, s),
                "Price": fmt_price(v.price, s),
                "Upside": f"{v.upside:+.0%}" if v.upside is not None else "–",
                "Fall from high": f"{det['drawdown']:.0%}" if det.get("drawdown") is not None else "–",
                "Verdict": verdict_label(v),
                "Note": v.reason,
            }
        st.dataframe(pd.DataFrame(rows).T, width="stretch", column_config={
            "Usual P/E": st.column_config.TextColumn(help="The stock's own median P/E over the lookback."),
            "Fall from high": st.column_config.TextColumn(help="Price versus the highest close in the lookback.")})

    st.markdown("**Pessimism signals**", help=(
        "Templeton bought when others had given up. ✅ means the sign of pessimism is there; "
        "the more signals, the closer to 'maximum pessimism'."))
    st.dataframe(checks_table(stocks, results), width="stretch")

    shown = [s for s in stocks if len(results[s["symbol"]].details["pe_history"])]
    per_row = 1 if len(shown) == 1 else 2
    for i in range(0, len(shown), per_row):
        row = st.columns(per_row)
        for c, s in zip(row, shown[i:i + per_row]):
            det = results[s["symbol"]].details
            pe = det["pe_history"]
            with c:
                fig = go.Figure()
                fig.add_scatter(x=pe.index, y=pe.values, name="P/E", mode="lines",
                                line=dict(color=color[s["symbol"]], width=2),
                                hovertemplate="P/E %{y:.1f}<extra></extra>")
                if det.get("median_pe"):
                    fig.add_hline(y=det["median_pe"], line=dict(color="#555", dash="dash", width=1.5),
                                  annotation_text=f"Usual {det['median_pe']:.1f}",
                                  annotation_position="top left")
                if det.get("pe_forward"):
                    fig.add_hline(y=det["pe_forward"], line=dict(color="#2ca25f", dash="dot", width=1.5),
                                  annotation_text=f"Forward {det['pe_forward']:.1f}",
                                  annotation_position="bottom left")
                if not single:
                    st.markdown(f"**{s['symbol']}**")
                fig = layout(fig, 320 if single else 260)
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, width="stretch", key=f"templeton_{s['symbol']}")
    if shown:
        st.caption("Daily P/E: price / the latest annual earnings per share published by then. "
                   "Dashed: the usual (median) P/E. Dotted green: today's forward P/E.")
