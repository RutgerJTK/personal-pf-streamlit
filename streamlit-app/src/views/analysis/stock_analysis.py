"""
Stock Analysis: Screening and Valuation.

Look up one ticker, or compare up to stock_metrics.MAX_COMPARE side by side.
The page always works on a list of tickers; one ticker is just a list of one,
so single view and comparison share all the code below.

Public Yahoo data only: no user data, no S3, nothing stored per user.
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import red_flags as rf
import stock_metrics as sm
import valuations as va
from views.analysis import (buffett_strategy, discount_cash_flow, graham_strategy, lynch_strategy,
                            munger_strategy, overview, templeton_strategy, weiss_strategy)
from views.analysis.ui_helpers import keep_height, layout, style_tags

COLORS = ["#2a78d6", "#eb6834", "#2ca25f", "#8e5bd0", "#d4a017", "#e0457b"]
SUGGESTIONS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "KO", "JNJ", "PG", "O",
               "ASML.AS", "SHEL.L", "NESN.SW", "MC.PA", "SAP.DE"]
PERIODS = {"1Y": 1, "3Y": 3, "5Y": 5, "10Y": 10}


def _metric_help_md(metrics: list[sm.Metric]) -> str:
    return "\n\n".join(f"**{m.label}**: {m.help}" for m in metrics)


def _flag_text(row: dict) -> str:
    return ("🚩 " if row["flag"] else "✅ " if row["flag"] is False else "") + row["value"]


def _red_flags_card(stocks: list[dict]) -> None:
    """Altman Z, Piotroski F and Beneish M for stocks without a dividend safety grade
    (non-payers), where the red flags would otherwise not show up."""
    if not stocks:
        return
    st.markdown("**Red flags**", help=(
        "Accounting warning signs in the spirit of Steve Eisman, from the last two annual "
        "statements. For dividend payers they are part of the dividend safety grade; these "
        "stocks have no grade, so they are shown here. Altman Z: risk of financial distress. "
        "Piotroski F: is the business getting financially stronger (9 tests)? Beneish M: "
        "statistical sign of earnings manipulation; a hint to dig deeper, not proof."))
    if len(stocks) == 1:
        rows = rf.summary(stocks[0].get("red_flags"))
        with st.container(border=True):
            st.caption(f"{stocks[0]['symbol']} pays no dividend, so it has no dividend safety grade.")
            cols = st.columns(len(rows))
            for c, row in zip(cols, rows):
                c.metric(row["check"], _flag_text(row), help=row["rule"])
        return
    rows = {s["symbol"]: rf.summary(s.get("red_flags")) for s in stocks}
    first = rows[stocks[0]["symbol"]]
    table = pd.DataFrame({sym: [_flag_text(r) for r in rs] for sym, rs in rows.items()},
                         index=[r["check"] for r in first])
    table.insert(0, "Rule", [r["rule"] for r in first])
    st.dataframe(table, width="stretch")
    st.caption("These stocks pay no dividend, so they have no dividend safety grade. 🚩 is a "
               "red flag, ✅ is fine.")


def _dividend_details(stocks: list[dict]) -> None:
    """Payment months and the dividend safety breakdown, then the red flags for
    stocks without a dividend (and so without a safety grade)."""
    _dividend_tables(stocks)
    _red_flags_card([s for s in stocks if not s["safety"]])


def _dividend_tables(stocks: list[dict]) -> None:
    """Payment months and the dividend safety breakdown, one column per stock."""
    payers = [s for s in stocks if s["dividend_months"]]
    if not payers:
        st.caption("None of these stocks paid a dividend in the last 3 years.")
        return

    st.markdown("**Dividend months**", help=(
        "Months with an ex-dividend date in the last 3 full calendar years. You must own the "
        "stock before the ex-date to get the dividend; the cash usually arrives 2-6 weeks "
        "later. ● every year or most years, ○ only once in those 3 years."))
    months = pd.DataFrame(
        {m: ["●" if s["dividend_months"][i] >= 0.5 else "○" if s["dividend_months"][i] > 0 else ""
             for s in payers] for i, m in enumerate(sm.MONTHS)},
        index=[s["symbol"] for s in payers],
    )
    months.insert(0, "Per year", [s["payments_per_year"] or "–" for s in payers])
    st.dataframe(months.astype(str), width="stretch",
                 column_config={"Per year": st.column_config.TextColumn(
                     "Payments / yr", help="Usual number of payments a year (last 3 full years).")})

    rated = [s for s in payers if s["safety"]]
    if not rated:
        return
    st.markdown("**Dividend safety breakdown**", help=sm.METRIC_BY_KEY["dividend_safety"].help)
    names, rules = [], {}
    for s in rated:
        for c in s["safety"]["checks"]:
            if c["check"] not in rules:
                names.append(c["check"])
                rules[c["check"]] = c["rule"]
    table = pd.DataFrame(index=names, columns=[s["symbol"] for s in rated], dtype=object)
    for s in rated:
        for c in s["safety"]["checks"]:
            table.loc[c["check"], s["symbol"]] = f"{c['value']}  ·  {c['points']}/2"
    beneish = {s["symbol"]: rf.summary(s.get("red_flags"))[-1] for s in rated}
    table.loc["Beneish M-score (info)"] = [_flag_text(beneish[s["symbol"]]) for s in rated]
    rules["Beneish M-score (info)"] = (f"Earnings manipulation risk above {rf.BENEISH_THRESHOLD}; "
                                       "not counted in the grade")
    table.loc["Grade (score)"] = [
        f"{s['safety']['grade']} ({s['safety']['score']:.0f})" if s["safety"]["score"] is not None
        else "– (too little data)" for s in rated]
    table.insert(0, "Rule", [rules.get(n, "A ≥ 80, B ≥ 65, C ≥ 50, D ≥ 35, else F") for n in table.index])
    st.dataframe(table.fillna("–"), width="stretch")
    st.caption("Each check gives 0-2 points; the score is the share of points earned. Checks "
               "without data are left out. Payout and debt figures are from the latest fiscal year. "
               "Altman Z, Piotroski F and Beneish M are red-flag scores in the spirit of Steve "
               "Eisman; Altman Z is skipped for banks and insurers.")


st.title("🔎 Stock Analysis")
st.caption("Screening and valuation from Yahoo Finance data. Figures can be delayed, "
           "incomplete or differ from other sources; this is not investment advice.")

TICKER_HELP = (f"Pick one stock to analyse, or up to {sm.MAX_COMPARE} to compare. Use Yahoo "
               "Finance symbols: US stocks without suffix, others with the exchange suffix "
               "(.AS Amsterdam, .DE Xetra, .PA Paris, .L London, .SW Swiss).")
with st.container(horizontal=True, vertical_alignment="center", gap="medium"):
    st.markdown("Tickers", help=TICKER_HELP, width="content")
    suggest = st.toggle("Show suggestions", value=False, key="sa_suggest",
                        help="Off: the field only takes what you type. On: clicking the field "
                             "shows a list of popular tickers.")
# With suggestions off, the options are just the tickers already chosen (they must stay
# valid options), and the empty "No results" dropdown is hidden; typing still shows "Add: …".
if not suggest:
    st.html('<style>[data-testid="stMultiSelectDropdown"]:has([role="listbox"][data-empty="true"])'
            '{display: none;}</style>')
raw_symbols = st.multiselect(
    "Tickers",
    options=SUGGESTIONS if suggest else list(st.session_state.get("sa_tickers", [])),
    key="sa_tickers",
    label_visibility="collapsed",
    max_selections=sm.MAX_COMPARE,
    accept_new_options=True,
    placeholder="Type a Yahoo Finance ticker, e.g. AAPL, ASML.AS, SHEL.L",
)
symbols = list(dict.fromkeys(s.strip().upper() for s in raw_symbols if s.strip()))

if not symbols:
    st.info("Choose a ticker above to get started.")
    st.stop()

stocks, failed, limited = [], [], []
with st.spinner("Fetching data from Yahoo Finance…"):
    for sym in symbols:
        try:
            data = sm.load(sym)
        except Exception as exc:
            if type(exc).__name__ != "YFRateLimitError":
                raise
            limited.append(sym)
            continue
        (stocks if data else failed).append(data or sym)
if limited:
    st.warning(f"Yahoo Finance is limiting requests right now, so {', '.join(limited)} could not "
               "be loaded. Wait a few minutes and reload; tickers already loaded stay cached.")
if failed:
    st.warning(f"No data found for: {', '.join(failed)}. Check the symbol on finance.yahoo.com.")
if not stocks:
    st.stop()

color = {s["symbol"]: COLORS[i % len(COLORS)] for i, s in enumerate(stocks)}
single = len(stocks) == 1

# --- 1. Profile cards ----------------------------------------------------------------
cols = st.columns(len(stocks))
for col, s in zip(cols, stocks):
    with col, st.container(border=True):
        st.markdown(f"<span style='color:{color[s['symbol']]}'>●</span> **{s['symbol']}**",
                    unsafe_allow_html=True)
        st.caption(s["name"])
        st.metric("Price", sm.format_value("week52_high", s["price"], s["currency"]),
                  delta=f"{s['change'] * 100:+.2f}%" if s["change"] is not None else None)
        st.caption(" · ".join(x for x in (s["sector"], s["industry"], s["country"]) if x) or " ")
        st.caption(f"Market cap {sm.format_value('market_cap', s['current']['market_cap'], s['major_currency'])}")
        if not s["same_currency"]:
            st.caption(f"⚠️ Reports in {s['financial_currency']} but trades in {s['currency']}: "
                       "historical valuation ratios are not shown.")

if single and stocks[0]["summary"]:
    with st.expander("About the company"):
        st.write(stocks[0]["summary"])

# --- 2. Price chart --------------------------------------------------------------------
st.subheader("Price")
c1, c2 = st.columns([3, 2])
with c1:
    period = st.segmented_control("Period", list(PERIODS), default="5Y", key="sa_period",
                                  label_visibility="collapsed") or "5Y"
with c2:
    # No key on purpose: the default flips with the number of stocks.
    rebased = st.toggle("Show as % return", value=not single,
                        help="Start every line at 0% so stocks with different prices and "
                             "currencies can be compared. Prices are not adjusted for dividends.")
start = pd.Timestamp.today().normalize() - pd.DateOffset(years=PERIODS[period])
fig = go.Figure()
for s in stocks:
    p = s["prices"].copy()
    p.index = sm._naive(p.index)
    p = p[p.index >= start]
    if p.empty:
        continue
    y = p / p.iloc[0] - 1 if rebased else p
    fig.add_scatter(x=p.index, y=y, name=s["symbol"], mode="lines",
                    line=dict(color=color[s["symbol"]], width=2),
                    hovertemplate=("%{y:.1%}" if rebased else "%{y:,.2f} " + (s["currency"] or ""))
                    + f"<extra>{s['symbol']}</extra>")
st.plotly_chart(layout(fig, 380, pct_axis=rebased), width="stretch")

# --- 3. Metrics per group ------------------------------------------------------------------
st.subheader("Metrics")
st.caption("Hover over ❔ or a column header for what a metric means. "
           "Latest values are Yahoo's trailing-12-month figures where available.")

for tab, group in zip(st.tabs(sm.GROUPS), sm.GROUPS):
    metrics = sm.metrics_in(group)
    with tab:
        # Latest values: cards for one stock, a table for a comparison.
        if single:
            s = stocks[0]
            per_row = 4
            for i in range(0, len(metrics), per_row):
                row = st.columns(per_row)
                for c, m in zip(row, metrics[i:i + per_row]):
                    cur = s["major_currency"] if m.fmt == "money" else s["currency"]
                    c.metric(m.label, sm.format_value(m, s["current"][m.key], cur), help=m.help,
                             border=True)
        else:
            table = pd.DataFrame(
                {m.label: [sm.format_value(m, s["current"][m.key],
                                           s["major_currency"] if m.fmt == "money" else s["currency"])
                           for s in stocks] for m in metrics},
                index=[s["symbol"] for s in stocks],
            )
            col_cfg = {m.label: st.column_config.TextColumn(
                m.label + (" ↑" if m.better == "higher" else " ↓" if m.better == "lower" else ""),
                help=m.help + ({"higher": " (Higher is usually better.)",
                                "lower": " (Lower is usually better.)"}.get(m.better, "")))
                for m in metrics}
            st.dataframe(table, column_config=col_cfg, width="stretch")
            st.caption("↑ higher is usually better, ↓ lower is usually better. "
                       "Always compare within the same industry.")

        if group == "Dividends":
            _dividend_details(stocks)

        with st.expander("What do these metrics mean?"):
            st.markdown(_metric_help_md(metrics))

        # History: one small chart per metric, one line per stock.
        hist_metrics = [m for m in metrics if m.has_history]
        if not hist_metrics:
            continue
        st.markdown("**History** (fiscal years, from annual reports)")
        per_row = 3
        for i in range(0, len(hist_metrics), per_row):
            row = st.columns(per_row)
            for c, m in zip(row, hist_metrics[i:i + per_row]):
                with c:
                    fig = go.Figure()
                    any_data = False
                    for s in stocks:
                        h = s["history"]
                        if m.key not in h or h[m.key].dropna().empty:
                            continue
                        any_data = True
                        y = h[m.key].dropna().sort_index()
                        years = y.index.year          # numbers, not text: see the x-axis below
                        hover = "%{y:.1%}" if m.fmt == "pct" else "%{y:,.2f}"
                        if single:
                            fig.add_bar(x=years, y=y, name=s["symbol"],
                                        marker_color=color[s["symbol"]],
                                        hovertemplate=hover + "<extra></extra>")
                        else:
                            fig.add_scatter(x=years, y=y, name=s["symbol"],
                                            mode="lines+markers",
                                            line=dict(color=color[s["symbol"]], width=2),
                                            hovertemplate=hover + f"<extra>{s['symbol']}</extra>")
                    st.markdown(f"**{m.label}**", help=m.help)
                    if not any_data:
                        st.caption("No history available.")
                        continue
                    fig = layout(fig, 200, pct_axis=m.fmt == "pct")
                    fig.update_layout(showlegend=False, hovermode="x unified" if not single else "closest",
                                      # A numeric year axis keeps 2022 left of 2023 even when
                                      # the first stock's data starts later (a category axis
                                      # orders years by first appearance across all lines).
                                      xaxis=dict(type="linear", dtick=1, tickformat="d"))
                    if m.fmt == "money":
                        fig.update_yaxes(tickformat=".2s")
                    st.plotly_chart(fig, width="stretch", key=f"hist_{group}_{m.key}")
        if not single:
            st.caption("Line colours match the stock cards at the top.")

# --- 4. Valuations --------------------------------------------------------------------------
# One tab per method in valuations.METHODS. Each method has its calculation in
# valuations/<method>.py and its tab in views/analysis/<method>.py; TABS links the two.

TABS = {"dcf": discount_cash_flow.render, "weiss": weiss_strategy.render,
        "graham": graham_strategy.render, "lynch": lynch_strategy.render,
        "buffett": buffett_strategy.render, "munger": munger_strategy.render,
        "templeton": templeton_strategy.render}

st.subheader("Valuations")
st.caption("Estimates of what a share is worth by different methods. Each rests on assumptions; "
           "use them as a starting point for your own research, not as a price target. "
           "The Overview tab sums up all verdicts; the method tabs run from dividend investing "
           "(left) to growth investing (right).")
with st.expander("Which method fits my investing style?"):
    st.table(pd.DataFrame(
        {m.label: {**{f"{va.STYLE_ICON[st_]} {st_}": "✓" if st_ in m.best_for else ""
                      for st_ in va.STYLES}, "Why": m.why_style} for m in va.METHODS}).T)
    st.caption("💰 Dividend: income now from mature, high-yield payers. 🌱 Dividend growth: "
               "quality companies that raise their dividend every year. 🚀 Growth: companies "
               "reinvesting most of their profit, valued on future earnings.")
with st.container(key="valuation_tabs"):
    overview_tab, *method_tabs = st.tabs(["Overview"] + [m.label for m in va.METHODS])
    with overview_tab:
        st.caption("Every method's verdict at a glance. Open a method's tab for the details.")
        overview.render(stocks)
    for tab, method in zip(method_tabs, va.METHODS):
        with tab:
            st.caption(method.summary + (f" Method of {method.investor}." if method.investor else ""))
            if method.best_for:
                st.caption(style_tags(method))
            TABS[method.key](stocks, color)
            with st.expander("How does this work?"):
                st.markdown(method.explanation)
keep_height("valuation_tabs", reset_on=",".join(symbols))
