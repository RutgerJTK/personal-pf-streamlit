"""
Benjamin Graham tab of the Valuations section on the Stock Analysis page: the
Graham number, his defensive checks and the net-net test. The calculation lives
in valuations/graham.py; this file only draws it.
"""
import pandas as pd
import streamlit as st

from valuations import graham
from views.analysis.ui_helpers import checks_table, fmt_price, verdict_label


def _net_net_text(nn: dict | None, s: dict) -> str:
    if nn is None:
        return "–"
    if nn["ncav"] <= 0:
        return f"No (NCAV {fmt_price(nn['ncav'], s)})"
    return ("✅ " if nn["passed"] else "❌ ") + f"buy below {fmt_price(nn['buy_below'], s)}"


def render(stocks: list[dict], color: dict[str, str]) -> None:
    """Draw the Graham tab for 1 or more stocks (``color`` is unused: no charts)."""
    single = len(stocks) == 1
    results = {s["symbol"]: graham.compute(s) for s in stocks}
    d = graham.GRAHAM_DEFAULTS

    if single:
        s, v = stocks[0], results[stocks[0]["symbol"]]
        det = v.details
        if not v.applicable:
            st.info(v.reason)
        else:
            c = st.columns(4)
            c[0].metric("Graham number", fmt_price(v.fair_value, s), border=True,
                        help=f"√({d['max_pe'] * d['max_pb']:g} × EPS {fmt_price(det['eps'], s)} × "
                             f"book value per share {fmt_price(det['bvps'], s)}). The most a "
                             "defensive investor should pay.")
            c[1].metric("Price", fmt_price(v.price, s), border=True,
                        help=f"P/E {det['pe']:.1f}, P/B {det['pb']:.2f}, "
                             f"P/E × P/B {det['pe'] * det['pb']:.1f} (limit "
                             f"{d['max_pe'] * d['max_pb']:g}).")
            c[2].metric("Price vs Graham number", f"{v.price / v.fair_value - 1:+.0%}", border=True,
                        help="Price / Graham number - 1. Negative means the price is below it.")
            c[3].metric("Verdict", verdict_label(v), border=True,
                        help="Undervalued at or below the Graham number, overvalued above it.")
    else:
        rows = {}
        for s in stocks:
            v = results[s["symbol"]]
            rows[s["symbol"]] = {
                "Graham number": fmt_price(v.fair_value, s),
                "Price": fmt_price(v.price, s),
                "vs Graham number": f"{v.price / v.fair_value - 1:+.0%}" if v.applicable else "–",
                "Verdict": verdict_label(v),
                "Net-net": _net_net_text(v.details["net_net"], s),
                "Note": v.reason,
            }
        st.dataframe(pd.DataFrame(rows).T, width="stretch", column_config={
            "vs Graham number": st.column_config.TextColumn(
                help="Price / Graham number - 1. Negative means the price is below it."),
            "Net-net": st.column_config.TextColumn(
                help="Buy below 2/3 of net current asset value (current assets - all "
                     "liabilities, per share).")})

    st.markdown("**Defensive investor checks**", help=(
        "Graham's checks for the defensive investor (The Intelligent Investor, ch. 14) "
        "that Yahoo data allows. He asked for 10 years of earnings; Yahoo has about 4."))
    st.dataframe(checks_table(stocks, results), width="stretch")

    if single:
        s = stocks[0]
        nn = results[s["symbol"]].details["net_net"]
        st.markdown("**Net-net test**", help=(
            "Net current asset value (NCAV) = current assets - all liabilities. Graham "
            "bought below 2/3 of NCAV per share: the liquid assets alone cover the price."))
        if nn is None:
            st.caption("Needs the balance sheet in the same currency the stock trades in.")
        else:
            c = st.columns(3)
            c[0].metric("NCAV / share", fmt_price(nn["ncav"], s), border=True)
            c[1].metric("Net-net buy below", fmt_price(nn["buy_below"], s) if nn["buy_below"]
                        else "–", border=True, help="2/3 of NCAV per share.")
            c[2].metric("Passes", "✅ Yes" if nn["passed"] else "❌ No", border=True)
            if nn["ncav"] <= 0:
                st.caption("Liabilities exceed current assets, as for most large companies today, "
                           "so the net-net test can't pass.")
