"""
Overview tab of the Valuations section on the Stock Analysis page: every method's
verdict for every chosen stock in one table, with each method's default settings.
"""
import pandas as pd
import streamlit as st

import valuations as va
from views.analysis.ui_helpers import VERDICT_ICON, style_tags


def _cell(v: va.Valuation) -> str:
    """'🟢 +32%' (verdict icon and upside), or '⚪ n/a' when the method doesn't apply."""
    if v.verdict == va.NA:
        return f"{VERDICT_ICON[va.NA]} n/a"
    return VERDICT_ICON[v.verdict] + (f" {v.upside:+.0%}" if v.upside is not None else "")


def render(stocks: list[dict]) -> None:
    """Draw the overview table: stocks top to bottom, methods left to right."""
    results = {s["symbol"]: va.compute_all(s) for s in stocks}
    rows = {}
    for s in stocks:
        res = results[s["symbol"]]
        row = {va.short_name(m): _cell(res[m.key]) for m in va.METHODS}
        under, given = va.tally(res)
        row["Undervalued"] = f"{under} of {given} 🟢" if given else "–"
        rows[s["symbol"]] = row
    config = {va.short_name(m): st.column_config.TextColumn(
        help=f"{m.label}. {style_tags(m)}. {m.summary}") for m in va.METHODS}
    config["Undervalued"] = st.column_config.TextColumn(
        help="Methods that say undervalued, out of the methods that gave a verdict.")
    st.dataframe(pd.DataFrame(rows).T, width="stretch", column_config=config)
    st.caption("🟢 undervalued · 🟡 fair value · 🔴 overvalued · ⚪ not applicable. The percentage "
               "is the upside to each method's fair value (for Graham: to the Graham number). "
               "Columns run from dividend (left) to growth investing (right). All methods use "
               "their default settings here; the sliders in the other tabs don't change this table.")

    reasons = [(s["symbol"], va.short_name(m), results[s["symbol"]][m.key].reason)
               for s in stocks for m in va.METHODS
               if results[s["symbol"]][m.key].verdict == va.NA and results[s["symbol"]][m.key].reason]
    if reasons:
        with st.expander("Why some methods don't apply"):
            st.markdown("\n".join(f"- **{sym} · {name}**: {why}" for sym, name, why in reasons))

    st.info(
        "**Cheap on every method is a reason to dig, not proof of a bargain.** Six of the seven "
        "methods look backwards, at past earnings, cash flow and dividends. A cyclical company at "
        "peak earnings, or a business about to be disrupted, can look undervalued everywhere "
        "right before its profits fall. Before buying, find out *why* the market is pessimistic: "
        "read the latest annual report and earnings call, check whether the problem is temporary "
        "or hits the core business, and look at the red flags under Metrics → Dividends.",
        icon="🔍")
