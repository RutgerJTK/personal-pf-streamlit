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

import stock_metrics as sm
import valuations as va

COLORS = ["#2a78d6", "#eb6834", "#2ca25f", "#8e5bd0", "#d4a017", "#e0457b"]
SUGGESTIONS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "KO", "JNJ", "PG", "O",
               "ASML.AS", "SHEL.L", "NESN.SW", "MC.PA", "SAP.DE"]
PERIODS = {"1Y": 1, "3Y": 3, "5Y": 5, "10Y": 10}


def _layout(fig: go.Figure, height: int, pct_axis: bool = False) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                      legend=dict(orientation="h", y=-0.18, title=None),
                      xaxis=dict(title=None), yaxis=dict(title=None))
    if pct_axis:
        fig.update_yaxes(tickformat=".1%")
    return fig


def _metric_help_md(metrics: list[sm.Metric]) -> str:
    return "\n\n".join(f"**{m.label}**: {m.help}" for m in metrics)


def _dividend_details(stocks: list[dict]) -> None:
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
    table.loc["Grade (score)"] = [
        f"{s['safety']['grade']} ({s['safety']['score']:.0f})" if s["safety"]["score"] is not None
        else "– (too little data)" for s in rated]
    table.insert(0, "Rule", [rules.get(n, "A ≥ 80, B ≥ 65, C ≥ 50, D ≥ 35, else F") for n in table.index])
    st.dataframe(table.fillna("–"), width="stretch")
    st.caption("Each check gives 0-2 points; the score is the share of points earned. Checks "
               "without data are left out. Payout and debt figures are from the latest fiscal year.")


st.title("🔎 Stock Analysis")
st.caption("Screening and valuation from Yahoo Finance data. Figures can be delayed, "
           "incomplete or differ from other sources; this is not investment advice.")

raw_symbols = st.multiselect(
    "Tickers",
    options=SUGGESTIONS,
    key="sa_tickers",
    max_selections=sm.MAX_COMPARE,
    accept_new_options=True,
    placeholder="Type a Yahoo Finance ticker, e.g. AAPL, ASML.AS, SHEL.L",
    help=f"Pick one stock to analyse, or up to {sm.MAX_COMPARE} to compare. Use Yahoo "
         "Finance symbols: US stocks without suffix, others with the exchange suffix "
         "(.AS Amsterdam, .DE Xetra, .PA Paris, .L London, .SW Swiss).",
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
st.plotly_chart(_layout(fig, 380, pct_axis=rebased), width="stretch")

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
                    fig = _layout(fig, 200, pct_axis=m.fmt == "pct")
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
# One tab per method in valuations.METHODS; RENDERERS maps a method key to the
# function that draws its tab. Adding a method = an entry in METHODS + a renderer.

VERDICT_ICON = {va.UNDERVALUED: "🟢", va.FAIR: "🟡", va.OVERVALUED: "🔴", va.NA: "⚪"}


def _price(value, s: dict) -> str:
    return sm.format_value("week52_high", value, s["currency"])


def _verdict(v: va.Valuation) -> str:
    return f"{VERDICT_ICON[v.verdict]} {v.verdict}"


def _render_dcf(stocks: list[dict]) -> None:
    d = va.DCF_DEFAULTS
    auto = {s["symbol"]: va.dcf_auto_growth(s) for s in stocks}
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
    results = {s["symbol"]: va.dcf(s, **params) for s in stocks}

    if single:
        s, v = stocks[0], results[stocks[0]["symbol"]]
        if v.fair_value is None:
            st.info(v.reason)
            return
        c = st.columns(4)
        c[0].metric("Fair value / share", _price(v.fair_value, s), border=True,
                    help="Present value of all future free cash flow, plus cash minus debt, "
                         "per share.")
        c[1].metric("Price", _price(v.price, s), border=True)
        c[2].metric("Upside", f"{v.upside:+.0%}" if v.upside is not None else "–", border=True,
                    help="Fair value / price - 1. Positive means the price is below fair value.")
        c[3].metric("Verdict", _verdict(v), border=True,
                    help=f"Undervalued when the price is at least {va.DCF_MARGIN:.0%} below "
                         f"fair value (buy below {_price(v.buy_below, s)}).")
        if v.reason:
            st.caption(f"⚠️ {v.reason}")
    else:
        rows = {}
        for s in stocks:
            v = results[s["symbol"]]
            rows[s["symbol"]] = {
                "Fair value": _price(v.fair_value, s),
                "Price": _price(v.price, s),
                "Upside": f"{v.upside:+.0%}" if v.upside is not None else "–",
                "Verdict": _verdict(v),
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
        fig = _layout(fig, 260)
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
        table = va.dcf_sensitivity(pick, rates, terms, years=years,
                                   high_growth_years=params["high_growth_years"],
                                   growth=params["growth"])
        shown = table.map(lambda x: _price(x, pick) if pd.notna(x) else "–")
        shown.index = [f"{r:.1%}" for r in rates]
        shown.columns = [f"g {t:.2%}" for t in terms]
        st.dataframe(shown, width="stretch")
        st.caption(f"Price now: {_price(pick['price'], pick)}. Rows: discount rate.")


def _render_weiss(stocks: list[dict]) -> None:
    lookback = st.segmented_control("Lookback", ["5Y", "10Y"], default="10Y", key="weiss_lookback",
                                    help="Years of history used for the high and low yield.") or "10Y"
    results = {s["symbol"]: va.weiss(s, lookback_years=PERIODS[lookback]) for s in stocks}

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
                    help=f"Dividends of the last 12 months ({_price(det['dividend_ttm'], s)}) / price.")
        c[1].metric("Undervalued below", _price(v.buy_below, s), border=True,
                    help=f"Current dividend / historically high yield ({det['yield_high']:.2%}, "
                         "95th percentile).")
        c[2].metric("Overvalued above", _price(v.sell_above, s), border=True,
                    help=f"Current dividend / historically low yield ({det['yield_low']:.2%}, "
                         "5th percentile).")
        c[3].metric("Verdict", _verdict(v), border=True, help=(
            f"Price {_price(v.price, s)}. Undervalued within {det['near']:.0%} of the undervalued "
            f"price, overvalued within {det['near']:.0%} of the overvalued price."))
        st.caption(f"High yield {det['yield_high']:.2%} · low yield {det['yield_low']:.2%} · "
                   f"average {det['yield_avg']:.2%} (since {det['from']:%b %Y}). Price "
                   f"{_price(v.price, s)}, dividend last 12 months {_price(det['dividend_ttm'], s)}.")
    else:
        rows = {}
        for s in stocks:
            v = results[s["symbol"]]
            det = v.details
            rows[s["symbol"]] = {
                "Price": _price(v.price, s),
                "Current yield": f"{det['current_yield']:.2%}" if det else "–",
                "High yield": f"{det['yield_high']:.2%}" if det else "–",
                "Low yield": f"{det['yield_low']:.2%}" if det else "–",
                "Undervalued below": _price(v.buy_below, s),
                "Overvalued above": _price(v.sell_above, s),
                "Verdict": _verdict(v),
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
                st.plotly_chart(_layout(fig, 380 if single else 300), width="stretch",
                                key=f"weiss_{s['symbol']}")
    if shown:
        st.caption("The dashed lines are each day's trailing 12-month dividend divided by the "
                   "high and low yield, so they step up when the dividend is raised. Price near "
                   "the green line: historically cheap. Near the red line: historically expensive.")


RENDERERS = {"dcf": _render_dcf, "weiss": _render_weiss}

st.subheader("Valuations")
st.caption("Estimates of what a share is worth by different methods. Each rests on assumptions; "
           "use them as a starting point for your own research, not as a price target.")
for tab, method in zip(st.tabs([m.label for m in va.METHODS]), va.METHODS):
    with tab:
        st.caption(method.summary + (f" Method of {method.investor}." if method.investor else ""))
        RENDERERS[method.key](stocks)
        with st.expander("How does this work?"):
            st.markdown(method.explanation)
