"""
Per-stock screening and valuation metrics from Yahoo Finance (yfinance).

Three layers, so the same code can later feed a multi-ticker screener or an
investor-strategy page (e.g. Geraldine Weiss dividend-yield bands):

  * METRICS / GROUPS   what each metric is, how to format it, and the short
                       explanation shown in the info bubbles;
  * pure functions     current_metrics(), history_metrics(),
                       dividend_growth_years(): plain pandas in, numbers out,
                       no network, so they are unit-testable;
  * fetch_stock() /    the only functions that talk to Yahoo. Cached for
    analyse()          everyone, keyed on the ticker only (no user data).

Units: percentages are stored as fractions (0.25 = 25%), ratios as plain
numbers, money in the stock's trading currency.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import pandas as pd
import streamlit as st

import red_flags as rf

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

MAX_COMPARE = 6
HISTORY_YEARS = 10           # price history fetched, enough for every chart period


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    group: str
    fmt: str                  # "ratio", "pct", "money", "years", "price", "score"
    help: str
    better: str | None = None  # "higher", "lower" or None (no general rule)
    has_history: bool = True


GROUPS = ["Valuation", "Financial health", "Profitability", "Dividends", "Risk & price"]

METRICS: list[Metric] = [
    # --- Valuation ---------------------------------------------------------------
    Metric("pe_trailing", "P/E (trailing)", "Valuation", "ratio",
           "Price / earnings per share over the last 12 months. How many euros/dollars you pay "
           "for 1 of yearly profit. Lower is cheaper, but compare within the same industry: "
           "fast growers usually trade at higher P/Es. Negative earnings give no P/E.", "lower"),
    Metric("pe_forward", "P/E (forward)", "Valuation", "ratio",
           "Price / analysts' expected earnings per share for the next year. Lower than the "
           "trailing P/E means profits are expected to grow. Only as good as the estimates.",
           "lower", has_history=False),
    Metric("pb", "P/B", "Valuation", "ratio",
           "Price / book value (equity on the balance sheet) per share. Below 1 means the "
           "market values the company below its accounting net worth. Most useful for banks, "
           "insurers and asset-heavy firms; less so for software or brands.", "lower"),
    Metric("ps", "P/S", "Valuation", "ratio",
           "Market cap / yearly revenue. Works even when a company has no profit yet. "
           "Compare with peers: margins differ a lot between industries.", "lower"),
    Metric("peg", "PEG", "Valuation", "ratio",
           "P/E divided by the expected yearly earnings growth (in %). Around 1 is often seen "
           "as fairly priced for its growth, below 1 as cheap. Relies on growth estimates.",
           "lower", has_history=False),
    Metric("ev_ebitda", "EV/EBITDA", "Valuation", "ratio",
           "Enterprise value (market cap + debt - cash) / earnings before interest, tax, "
           "depreciation and amortisation. Like P/E but neutral to how the company is "
           "financed, so better for comparing firms with different debt levels.", "lower"),
    Metric("earnings_yield", "Earnings yield", "Valuation", "pct",
           "Earnings per share / price, the inverse of P/E. Shows the profit you 'own' per "
           "unit invested, so it can be compared with bond yields or interest rates.", "higher"),
    # --- Financial health ----------------------------------------------------------
    Metric("current_ratio", "Current ratio", "Financial health", "ratio",
           "Current assets / current liabilities: can the company pay what is due within a "
           "year? Above 1 is generally comfortable, below 1 can signal tight liquidity "
           "(normal for some retailers and utilities).", "higher"),
    Metric("quick_ratio", "Quick ratio", "Financial health", "ratio",
           "Like the current ratio but without inventory, which can be hard to sell fast. "
           "Above 1 means short-term debts are covered by cash and receivables alone.", "higher"),
    Metric("debt_equity", "Debt / equity", "Financial health", "ratio",
           "Total debt / shareholders' equity. Higher means more leverage: profits get "
           "amplified, but so does risk. Can look extreme when equity is tiny or negative "
           "after big buybacks.", "lower"),
    Metric("net_debt_ebitda", "Net debt / EBITDA", "Financial health", "ratio",
           "(Debt - cash) / EBITDA: roughly how many years of operating cash profit it would "
           "take to pay off the debt. Below 2 is comfortable, above 3.5 is heavy. Negative "
           "means the company has more cash than debt.", "lower"),
    Metric("interest_coverage", "Interest coverage", "Financial health", "ratio",
           "Operating profit (EBIT) / interest expense: how many times the company can pay "
           "its interest. Below about 1.5 is a warning sign; above 5 is comfortable. "
           "Empty when the company reports no interest expense.", "higher"),
    # --- Profitability -------------------------------------------------------------
    Metric("roe", "Return on equity (ROE)", "Profitability", "pct",
           "Net income / shareholders' equity: profit made with the owners' money. "
           "15%+ sustained is often seen as a quality sign. High debt also inflates ROE, "
           "so check it together with debt/equity.", "higher"),
    Metric("roa", "Return on assets (ROA)", "Profitability", "pct",
           "Net income / total assets: how efficiently all assets produce profit, regardless "
           "of financing. Asset-light firms score higher than banks or utilities.", "higher"),
    Metric("gross_margin", "Gross margin", "Profitability", "pct",
           "(Revenue - cost of goods sold) / revenue. A high, stable gross margin suggests "
           "pricing power.", "higher"),
    Metric("operating_margin", "Operating margin", "Profitability", "pct",
           "Operating profit / revenue: what is left after running costs such as wages, R&D "
           "and marketing, before interest and tax.", "higher"),
    Metric("net_margin", "Net margin", "Profitability", "pct",
           "Net income / revenue: the share of each sale that ends up as profit for "
           "shareholders, after everything including interest and tax.", "higher"),
    # --- Dividends -----------------------------------------------------------------
    Metric("dividend_yield", "Dividend yield", "Dividends", "pct",
           "Dividends per share over the last 12 months / price. A very high yield can mean "
           "the market expects a dividend cut. Historical bars use the 12 months up to each "
           "fiscal year end.", "higher"),
    Metric("payout_ratio", "Payout ratio", "Dividends", "pct",
           "Dividends / net income: the share of profit paid out. Below ~60% leaves room to "
           "keep growing the dividend; above 100% means paying more than is earned.", None),
    Metric("fcf_payout", "FCF payout ratio", "Dividends", "pct",
           "Dividends paid / free cash flow (operating cash flow - capital spending). "
           "Dividends are paid in cash, not accounting profit, so this is often a better "
           "test than the normal payout ratio. Below ~70% is comfortable; above 100% means "
           "the dividend is funded with debt or savings.", None),
    Metric("dividend_safety", "Dividend safety", "Dividends", "score",
           "Simple grade (A best, F worst) from seven checks worth 0-2 points each: payout "
           "ratio, FCF payout ratio, net debt / EBITDA, years of dividend growth, the "
           "3-year profit trend, and two red-flag scores: Altman Z (distress risk) and "
           "Piotroski F (financial strength). See the breakdown below the cards. It is a rule of thumb, "
           "not a prediction; payout ratios read too high for REITs, and debt ratios mean "
           "little for banks and insurers.", "higher", has_history=False),
    Metric("dividend_growth_years", "Years of dividend growth", "Dividends", "years",
           "Consecutive full calendar years in which the dividend per share went up. "
           "25+ years is the 'dividend aristocrat' level. Based on Yahoo's dividend "
           "history, so special dividends or currency changes can break a streak.",
           "higher", has_history=False),
    Metric("dividend_per_share", "Dividend per share", "Dividends", "price",
           "Dividends per share over the last 12 months (for history: the 12 months up to "
           "each fiscal year end), summed from the actual payments Yahoo lists, in the "
           "stock's trading currency. If a payment date shifted so that one extra payment "
           "falls in the window, the oldest is left out.", "higher"),
    # --- Risk & price --------------------------------------------------------------
    Metric("beta", "Beta", "Risk & price", "ratio",
           "How strongly the stock moved with the overall (US) market, from about 5 years "
           "of monthly prices. 1 = moves with the market, above 1 = swings more, below 1 = "
           "calmer.", None, has_history=False),
    Metric("week52_low", "52-week low", "Risk & price", "price",
           "Lowest price in the past year.", None, has_history=False),
    Metric("week52_high", "52-week high", "Risk & price", "price",
           "Highest price in the past year.", None, has_history=False),
    Metric("from_high", "From 52-week high", "Risk & price", "pct",
           "How far the current price is below the 52-week high. A big drop can be an "
           "opportunity or a sign of trouble.", None, has_history=False),
    Metric("market_cap", "Market cap", "Risk & price", "money",
           "Share price x number of shares: what the market values the whole company at. "
           "Large caps are usually more stable, small caps more volatile. History uses the "
           "price at each fiscal year end.", None),
]

METRIC_BY_KEY = {m.key: m for m in METRICS}


def metrics_in(group: str) -> list[Metric]:
    return [m for m in METRICS if m.group == group]


# --- helpers ---------------------------------------------------------------------

def _num(x) -> float | None:
    """Float, or None for missing / NaN / inf / non-numeric (Yahoo returns 'Infinity')."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _div(a, b) -> float | None:
    a, b = _num(a), _num(b)
    if a is None or b is None or b == 0:
        return None
    return a / b


def _row(df: pd.DataFrame | None, *names: str) -> pd.Series:
    """First statement row that exists, as a float Series indexed by period end.
    Empty Series when none exists."""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    for n in names:
        if n in df.index:
            return pd.to_numeric(df.loc[n], errors="coerce").astype(float)
    return pd.Series(dtype=float)


def _naive(idx) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(idx)
    return idx.tz_localize(None) if idx.tz is not None else idx


def price_scale(currency: str | None) -> float:
    """Yahoo quotes some markets in minor units (GBp = pence). Multiply quoted
    prices by this to get the major currency the statements use."""
    return 0.01 if currency in ("GBp", "GBX", "ZAc", "ILA") else 1.0


def dividend_growth_years(dividends: pd.Series, today: pd.Timestamp | None = None) -> int | None:
    """Consecutive complete calendar years, counting back from last year, in which
    the summed dividend per share was higher than the year before.
    None when there is no dividend history at all."""
    if dividends is None or dividends.empty:
        return None
    s = dividends.copy()
    s.index = _naive(s.index)
    today = today or pd.Timestamp.today()
    yearly = s.groupby(s.index.year).sum()
    yearly = yearly[yearly.index < today.year]          # current year is incomplete
    if yearly.empty:
        return 0
    # Years without any payment count as 0, so a gap ends the streak.
    yearly = yearly.reindex(range(int(yearly.index.min()), today.year), fill_value=0.0)
    streak = 0
    for y in range(today.year - 1, int(yearly.index.min()), -1):
        if yearly[y] > yearly[y - 1] * 1.0001 and yearly[y - 1] > 0:
            streak += 1
        else:
            break
    return streak


def payments_per_year(dividends: pd.Series | None, end: pd.Timestamp) -> int | None:
    """Usual number of payments a year (median of the 3 full calendar years before
    ``end``), or None without enough history."""
    if dividends is None or dividends.empty:
        return None
    s = dividends.copy()
    s.index = _naive(s.index)
    years = range(end.year - 3, end.year)
    counts = [int((s.index.year == y).sum()) for y in years]
    counts = [c for c in counts if c > 0]
    return int(pd.Series(counts).median()) if counts else None


def _ttm_dividends(dividends: pd.Series, end: pd.Timestamp) -> float | None:
    """Dividends per share paid in the 12 months up to ``end``. When a shifted
    payment date puts more payments in the window than the usual yearly number
    (e.g. 5 for a quarterly payer), the oldest extra ones are dropped."""
    if dividends is None or dividends.empty:
        return None
    s = dividends.copy()
    s.index = _naive(s.index)
    s = s.sort_index()
    window = s[(s.index > end - pd.DateOffset(years=1)) & (s.index <= end)]
    freq = payments_per_year(s, end)
    if freq and len(window) > freq:
        window = window.iloc[-freq:]
    return float(window.sum())


MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def dividend_months(dividends: pd.Series | None, today: pd.Timestamp | None = None,
                    years: int = 3) -> list[float] | None:
    """For each calendar month (Jan..Dec), the share of the last ``years`` full
    years with an ex-dividend date in that month (1.0 = every year).
    None when nothing was paid in that period."""
    if dividends is None or dividends.empty:
        return None
    today = today or pd.Timestamp.today()
    s = dividends.copy()
    s.index = _naive(s.index)
    s = s[(s.index.year >= today.year - years) & (s.index.year < today.year)]
    if s.empty:
        return None
    hits = pd.DataFrame({"y": s.index.year, "m": s.index.month}).drop_duplicates()
    counts = hits.groupby("m").size()
    return [float(counts.get(m, 0)) / years for m in range(1, 13)]


def _price_at(prices: pd.Series, when: pd.Timestamp) -> float | None:
    """Last close on or before ``when`` (fiscal years can end on a weekend)."""
    if prices is None or prices.empty:
        return None
    p = prices.copy()
    p.index = _naive(p.index)
    p = p[p.index <= when].dropna()
    # Don't use a price from long before the period end (history too short).
    if p.empty or (when - p.index[-1]).days > 10:
        return None
    return float(p.iloc[-1])


# --- pure metric calculations ---------------------------------------------------------

def history_metrics(income: pd.DataFrame | None, balance: pd.DataFrame | None,
                    cashflow: pd.DataFrame | None, prices: pd.Series | None,
                    dividends: pd.Series | None, price_in_statement_ccy: bool = True,
                    scale: float = 1.0) -> pd.DataFrame:
    """
    One row per fiscal year end (oldest first), one column per metric key with
    history. Valuation and dividend-yield columns need prices; they are left
    empty when the trading and reporting currencies differ
    (``price_in_statement_ccy=False``, e.g. ADRs), because mixing them would
    give nonsense ratios. ``scale`` converts quoted prices to major units.
    """
    revenue = _row(income, "Total Revenue", "Operating Revenue")
    gross = _row(income, "Gross Profit")
    op_inc = _row(income, "Operating Income")
    ebit = _row(income, "EBIT", "Operating Income")
    ebitda = _row(income, "EBITDA", "Normalized EBITDA")
    net = _row(income, "Net Income Common Stockholders", "Net Income")
    eps = _row(income, "Diluted EPS", "Basic EPS")
    interest = _row(income, "Interest Expense", "Interest Expense Non Operating")
    avg_shares = _row(income, "Diluted Average Shares", "Basic Average Shares")

    assets = _row(balance, "Total Assets")
    cur_assets = _row(balance, "Current Assets")
    cur_liab = _row(balance, "Current Liabilities")
    inventory = _row(balance, "Inventory")
    equity = _row(balance, "Stockholders Equity", "Common Stock Equity")
    debt = _row(balance, "Total Debt")
    cash = _row(balance, "Cash Cash Equivalents And Short Term Investments",
                "Cash And Cash Equivalents")
    shares = _row(balance, "Ordinary Shares Number", "Share Issued")

    divs_paid = _row(cashflow, "Cash Dividends Paid", "Common Stock Dividend Paid")
    fcf = _row(cashflow, "Free Cash Flow")

    dates = set()
    for s in (revenue, net, assets, equity):
        dates.update(_naive(s.index))
    rows = []
    for d in sorted(dates):
        def g(s: pd.Series):
            if s.empty:
                return None
            s2 = s.copy()
            s2.index = _naive(s2.index)
            return _num(s2.get(d))

        rev, ni = g(revenue), g(net)
        eq, ta = g(equity), g(assets)
        if rev is None and ni is None and ta is None:
            continue   # Yahoo often adds an empty oldest column
        sh = g(shares) or g(avg_shares)
        row = {
            "date": d,
            "current_ratio": _div(g(cur_assets), g(cur_liab)),
            "quick_ratio": _div((g(cur_assets) or 0) - (g(inventory) or 0), g(cur_liab))
            if g(cur_assets) is not None else None,
            "debt_equity": _div(g(debt), eq) if (eq or 0) > 0 else None,
            "interest_coverage": _div(g(ebit), abs(g(interest)) if g(interest) else None),
            "roe": _div(ni, eq) if (eq or 0) > 0 else None,
            "roa": _div(ni, ta),
            "gross_margin": _div(g(gross), rev),
            "operating_margin": _div(g(op_inc), rev),
            "net_margin": _div(ni, rev),
            "payout_ratio": _div(abs(g(divs_paid)), ni)
            if g(divs_paid) is not None and (ni or 0) > 0 else None,
            "fcf_payout": _div(abs(g(divs_paid)), g(fcf))
            if g(divs_paid) and (g(fcf) or 0) > 0 else None,
            "net_debt_ebitda": _div((g(debt) or 0) - (g(cash) or 0), g(ebitda))
            if g(debt) is not None and (g(ebitda) or 0) > 0 else None,
        }
        quote = _price_at(prices, d)
        price = quote * scale if quote is not None else None
        dps = _ttm_dividends(dividends, d)
        row["dividend_per_share"] = dps if dps else None
        if price is not None:
            row["dividend_yield"] = _div(dps * scale, price) if dps else None
        if price is not None and price_in_statement_ccy:
            mcap = price * sh if sh else None
            # Yahoo's annual EPS row is often empty, so P/E comes from market cap /
            # net income (same thing for the whole company); EPS only as fallback.
            if mcap and ni is not None:
                pe_hist, ey_hist = (_div(mcap, ni) if ni > 0 else None), _div(ni, mcap)
            else:
                e = g(eps)
                pe_hist, ey_hist = (_div(price, e) if (e or 0) > 0 else None), _div(e, price)
            row.update({
                "market_cap": mcap,                              # major currency units
                "pe_trailing": pe_hist,
                "earnings_yield": ey_hist,
                "pb": _div(mcap, eq) if (eq or 0) > 0 else None,
                "ps": _div(mcap, rev),
                "ev_ebitda": _div(mcap + (g(debt) or 0) - (g(cash) or 0), g(ebitda))
                if mcap and (g(ebitda) or 0) > 0 else None,
            })
        rows.append(row)
    cols = ["date"] + [m.key for m in METRICS if m.has_history]
    if not rows:
        return pd.DataFrame(columns=cols).set_index("date")
    return pd.DataFrame(rows).reindex(columns=cols).set_index("date").astype(float)


def current_metrics(info: dict, history: pd.DataFrame | None = None,
                    dividends: pd.Series | None = None,
                    today: pd.Timestamp | None = None) -> dict[str, float | None]:
    """Latest value of every metric. Yahoo's own snapshot (``info``) first; the
    newest annual value from ``history`` fills the gaps."""
    info = info or {}
    price = _num(info.get("currentPrice")) or _num(info.get("regularMarketPrice")) \
        or _num(info.get("previousClose"))
    pe = _num(info.get("trailingPE"))
    eps = _num(info.get("trailingEps"))
    # Dividend per share: summed from the actual payments first (verifiable, and
    # Yahoo's trailingAnnualDividendRate is wrong for some non-US listings), then
    # Yahoo's trailing rate, then its forward rate.
    dps = None
    if dividends is not None and not dividends.empty:
        dps = _ttm_dividends(dividends, (today or pd.Timestamp.today()).normalize())
    if dps is None:
        dps = _num(info.get("trailingAnnualDividendRate")) or _num(info.get("dividendRate"))
    de = _num(info.get("debtToEquity"))
    high, low = _num(info.get("fiftyTwoWeekHigh")), _num(info.get("fiftyTwoWeekLow"))

    out = {
        "pe_trailing": pe,
        "pe_forward": _num(info.get("forwardPE")),
        "pb": _num(info.get("priceToBook")),
        "ps": _num(info.get("priceToSalesTrailing12Months")),
        "peg": _num(info.get("trailingPegRatio")) or _num(info.get("pegRatio")),
        "ev_ebitda": _num(info.get("enterpriseToEbitda")),
        "earnings_yield": (1 / pe) if pe and pe > 0 else _div(eps, price),
        "current_ratio": _num(info.get("currentRatio")),
        "quick_ratio": _num(info.get("quickRatio")),
        "debt_equity": de / 100 if de is not None else None,   # Yahoo reports it in %
        "net_debt_ebitda": _div((_num(info.get("totalDebt")) or 0) - (_num(info.get("totalCash")) or 0),
                                info.get("ebitda"))
        if _num(info.get("totalDebt")) is not None and (_num(info.get("ebitda")) or 0) > 0 else None,
        "interest_coverage": None,                             # not in info; from statements
        "roe": _num(info.get("returnOnEquity")),
        "roa": _num(info.get("returnOnAssets")),
        "gross_margin": _num(info.get("grossMargins")),
        "operating_margin": _num(info.get("operatingMargins")),
        "net_margin": _num(info.get("profitMargins")),
        # dividendYield changed from fraction to percent in 2025, so compute it ourselves.
        "dividend_yield": _div(dps, price) if dps else (0.0 if dps == 0 else None),
        "payout_ratio": _num(info.get("payoutRatio")),
        "dividend_growth_years": None,
        "dividend_per_share": dps,
        "fcf_payout": None,                                    # from statements
        "dividend_safety": None,                               # see dividend_safety()
        "beta": _num(info.get("beta")),
        "week52_low": low,
        "week52_high": high,
        "from_high": (price / high - 1) if price and high else None,
        # Own calculation in major units (GBP, not pence); Yahoo's marketCap as fallback.
        "market_cap": (price * price_scale(info.get("currency")) * _num(info.get("sharesOutstanding")))
        if price and _num(info.get("sharesOutstanding")) else _num(info.get("marketCap")),
    }
    if dividends is not None:
        out["dividend_growth_years"] = dividend_growth_years(dividends, today)
    if history is not None and not history.empty:
        for key, val in out.items():
            if val is None and key in history.columns:
                col = history[key].dropna()
                if not col.empty:
                    out[key] = float(col.iloc[-1])
    return out


# --- dividend safety --------------------------------------------------------------------

SAFETY_GRADES = [(80, "A"), (65, "B"), (50, "C"), (35, "D"), (0, "F")]


def grade_for(score: float) -> str:
    return next(g for floor, g in SAFETY_GRADES if score >= floor)


def _band(value, good, ok, lower_is_better=True) -> int:
    """2 points when within ``good``, 1 within ``ok``, else 0."""
    if lower_is_better:
        return 2 if value <= good else 1 if value <= ok else 0
    return 2 if value >= good else 1 if value >= ok else 0


def dividend_safety(current: dict, net_income: pd.Series | None = None,
                    flags: dict | None = None) -> dict | None:
    """
    Dividend safety score 0-100 and grade A-F from up to seven checks, each worth
    0-2 points: five dividend checks plus the Altman Z and Piotroski F red-flag scores
    from red_flags.red_flags() (``flags``). Checks without data are left out and the
    score is scaled over the rest; fewer than 3 usable checks gives no score. None for
    non-payers.

    Returns {"score", "grade", "checks": [{"check", "value", "points", "rule"}]}.
    """
    if not current.get("dividend_per_share"):
        return None
    checks = []

    def add(name, value, points, rule):
        checks.append({"check": name, "value": value, "points": points, "rule": rule})

    pr = current.get("payout_ratio")
    if pr is not None:
        add("Payout ratio", f"{pr:.0%}", 0 if pr < 0 else _band(pr, 0.6, 0.8),
            "2 pts ≤ 60%, 1 pt ≤ 80%")
    fp = current.get("fcf_payout")
    if fp is not None:
        add("FCF payout ratio", f"{fp:.0%}", _band(fp, 0.6, 0.8), "2 pts ≤ 60%, 1 pt ≤ 80%")
    nd = current.get("net_debt_ebitda")
    if nd is not None:
        add("Net debt / EBITDA", f"{nd:.1f}", _band(nd, 2.0, 3.5), "2 pts ≤ 2.0, 1 pt ≤ 3.5")
    yrs = current.get("dividend_growth_years")
    if yrs is not None:
        add("Years of dividend growth", f"{yrs}", _band(yrs, 10, 3, lower_is_better=False),
            "2 pts ≥ 10 yrs, 1 pt ≥ 3 yrs")
    if net_income is not None:
        ni = net_income.copy()
        ni.index = _naive(ni.index)
        ni = ni.dropna().sort_index()
        if len(ni) >= 3 and ni.iloc[0] > 0:
            change = ni.iloc[-1] / ni.iloc[0] - 1
            add("Profit trend", f"{change:+.0%} ({ni.index[0].year}→{ni.index[-1].year})",
                2 if change >= 0 else 1 if change >= -0.2 else 0,
                "2 pts if not lower, 1 pt if down < 20%")
    a = (flags or {}).get("altman")
    if a is not None:
        add(f"Altman Z-score ({a['model']})", f"{a['score']:.2f} ({a['zone']})",
            2 if a["zone"] == "safe" else 1 if a["zone"] == "grey" else 0,
            f"Distress risk: 2 pts ≥ {a['safe']}, 1 pt ≥ {a['distress']}")
    p = (flags or {}).get("piotroski")
    if p is not None:
        f9 = rf.piotroski_9(p)
        add("Piotroski F-score", f"{p['score']} of {p['max']}",
            2 if f9 >= rf.PIOTROSKI_STRONG else 1 if f9 > rf.PIOTROSKI_WEAK else 0,
            f"Financial strength: 2 pts ≥ {rf.PIOTROSKI_STRONG}/9, 1 pt ≥ {rf.PIOTROSKI_WEAK + 1}/9")
    if len(checks) < 3:
        return {"score": None, "grade": None, "checks": checks}
    score = 100 * sum(c["points"] for c in checks) / (2 * len(checks))
    return {"score": score, "grade": grade_for(score), "checks": checks}


# --- formatting ----------------------------------------------------------------------

def compact(x: float) -> str:
    for div, suf in ((1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "K")):
        if abs(x) >= div:
            return f"{x / div:,.2f}{suf}"
    return f"{x:,.0f}"


def format_value(metric: Metric | str, value, currency: str | None = None) -> str:
    m = METRIC_BY_KEY[metric] if isinstance(metric, str) else metric
    v = _num(value)
    if v is None:
        return "–"
    cur = f" {currency}" if currency else ""
    if m.fmt == "pct":
        return f"{v * 100:,.1f}%"
    if m.fmt == "money":
        return compact(v) + cur
    if m.fmt == "price":
        return f"{v:,.2f}{cur}"
    if m.fmt == "score":
        return f"{grade_for(v)} ({v:.0f})"
    if m.fmt == "years":
        return f"{int(v)}"
    return f"{v:,.2f}"


# --- Yahoo access (the only network code) ----------------------------------------------

def _clean_info(info: dict) -> dict:
    """Keep only plain values so the result pickles cleanly into the cache."""
    return {k: v for k, v in (info or {}).items() if isinstance(v, (str, int, float, bool, type(None)))}


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def fetch_stock(symbol: str) -> dict | None:
    """Raw Yahoo data for one ticker, or None when Yahoo knows no prices for it.
    Cached for 6 hours and shared by everyone (keyed on the ticker only).

    Raises YFRateLimitError when Yahoo rate-limits us. Exceptions are not cached,
    so the ticker is fetched again on the next try instead of showing as
    'no data' for 6 hours."""
    import yfinance as yf
    from yfinance.exceptions import YFRateLimitError

    tk = yf.Ticker(symbol)
    try:
        prices = tk.history(period=f"{HISTORY_YEARS}y", interval="1d", auto_adjust=False,
                            actions=False)
    except YFRateLimitError:
        raise
    except Exception as exc:  # network
        print(f"[stock] {symbol} prices: {type(exc).__name__}: {exc}")
        return None
    if prices is None or prices.empty or "Close" not in prices:
        return None

    def safe(name, fn):
        try:
            return fn()
        except YFRateLimitError:
            raise
        except Exception as exc:
            print(f"[stock] {symbol} {name}: {type(exc).__name__}: {exc}")
            return None

    return {
        "symbol": symbol,
        "info": _clean_info(safe("info", lambda: tk.info) or {}),
        "prices": prices["Close"].astype(float).dropna(),
        "dividends": safe("dividends", lambda: tk.dividends),
        "income": safe("income", lambda: tk.income_stmt),
        "balance": safe("balance", lambda: tk.balance_sheet),
        "cashflow": safe("cashflow", lambda: tk.cashflow),
    }


def analyse(raw: dict) -> dict:
    """Turn fetch_stock() output into profile, current metrics and history."""
    info = raw.get("info") or {}
    currency = info.get("currency")
    fin_ccy = info.get("financialCurrency")
    scale = price_scale(currency)
    major = {"GBp": "GBP", "GBX": "GBP", "ZAc": "ZAR", "ILA": "ILS"}.get(currency, currency)
    same_ccy = fin_ccy is None or fin_ccy == major
    divs = raw.get("dividends")
    hist = history_metrics(raw.get("income"), raw.get("balance"), raw.get("cashflow"),
                           raw.get("prices"), divs, price_in_statement_ccy=same_ccy, scale=scale)
    current = current_metrics(info, hist, divs)
    net_income = _row(raw.get("income"), "Net Income Common Stockholders", "Net Income")
    mcap = current.get("market_cap") if same_ccy else None   # statement currency, major units
    flags = rf.red_flags(raw.get("income"), raw.get("balance"), raw.get("cashflow"), mcap,
                         info.get("sector"))
    safety = dividend_safety(current, net_income, flags)
    current["dividend_safety"] = safety["score"] if safety else None
    prices = raw.get("prices")
    last = float(prices.iloc[-1]) if prices is not None and len(prices) else None
    prev = float(prices.iloc[-2]) if prices is not None and len(prices) > 1 else None
    return {
        "symbol": raw["symbol"],
        "name": info.get("longName") or info.get("shortName") or raw["symbol"],
        "sector": info.get("sector"),
        "industry": info.get("industry"),
        "country": info.get("country"),
        "exchange": info.get("fullExchangeName") or info.get("exchange"),
        "currency": currency,          # quoted (prices, dividends), e.g. GBp
        "major_currency": major,       # market cap, e.g. GBP
        "financial_currency": fin_ccy,
        "same_currency": same_ccy,
        "price": _num(info.get("currentPrice")) or last,
        "change": (last / prev - 1) if last and prev else None,
        "summary": info.get("longBusinessSummary"),
        "current": current,
        "safety": safety,                                 # dividend_safety() breakdown
        "red_flags": flags,                               # red_flags.red_flags() scores
        # Forward-looking inputs for the value-trap warnings (valuations/traps.py).
        "revenue_growth_q": _num(info.get("revenueGrowth")),     # last quarter, year on year
        "short_float": _num(info.get("shortPercentOfFloat")),
        "dividend_months": dividend_months(divs),         # share of years per month
        "payments_per_year": payments_per_year(divs, pd.Timestamp.today()),
        "history": hist,
        "prices": prices,
        # Inputs for valuations.py. Statement figures are in financial_currency.
        "dividends": divs,
        "price_scale": scale,
        "fcf": _row(raw.get("cashflow"), "Free Cash Flow"),
        "revenue": _row(raw.get("income"), "Total Revenue", "Operating Revenue"),
        "net_income": net_income,
        "eps_history": _eps_history(raw.get("income")),
        "current_assets": _latest(raw.get("balance"), "Current Assets"),
        "total_liabilities": _latest(raw.get("balance"), "Total Liabilities Net Minority Interest",
                                     "Total Liabilities"),
        # Yearly series for owner earnings (Buffett) and ROIC (Munger).
        "ebit": _row(raw.get("income"), "EBIT", "Operating Income"),
        "pretax_income": _row(raw.get("income"), "Pretax Income"),
        "tax_provision": _row(raw.get("income"), "Tax Provision"),
        "tax_rate": _row(raw.get("income"), "Tax Rate For Calcs"),
        "depreciation": _row(raw.get("cashflow"), "Depreciation And Amortization",
                             "Depreciation Amortization Depletion"),
        "capex": _row(raw.get("cashflow"), "Capital Expenditure"),          # negative
        "wc_change": _row(raw.get("cashflow"), "Change In Working Capital"),  # cash-flow sign
        "equity_history": _row(raw.get("balance"), "Stockholders Equity", "Common Stock Equity"),
        "debt_history": _row(raw.get("balance"), "Total Debt"),
        "cash_history": _row(raw.get("balance"), "Cash Cash Equivalents And Short Term Investments",
                             "Cash And Cash Equivalents"),
        "shares": _num(info.get("sharesOutstanding")) or _latest(raw.get("balance"),
                                                                 "Ordinary Shares Number", "Share Issued"),
        "total_debt": _num(info.get("totalDebt")) if _num(info.get("totalDebt")) is not None
        else _latest(raw.get("balance"), "Total Debt"),
        "total_cash": _num(info.get("totalCash")) if _num(info.get("totalCash")) is not None
        else _latest(raw.get("balance"), "Cash Cash Equivalents And Short Term Investments",
                     "Cash And Cash Equivalents"),
    }


def _latest(df: pd.DataFrame | None, *names: str) -> float | None:
    """Newest non-empty value of a statement row, or None."""
    s = _row(df, *names).dropna()
    if s.empty:
        return None
    s.index = _naive(s.index)
    return _num(s.sort_index().iloc[-1])

def _eps_history(income: pd.DataFrame | None) -> pd.Series:
    """Yearly earnings per share in the statement currency: net income / diluted
    average shares (Yahoo's own EPS row is often empty), the EPS row as fallback."""
    net = _row(income, "Net Income Common Stockholders", "Net Income")
    shares = _row(income, "Diluted Average Shares", "Basic Average Shares")
    eps = (net / shares.where(shares > 0)).dropna() if not shares.empty else pd.Series(dtype=float)
    if len(eps) < 2:
        eps = _row(income, "Diluted EPS", "Basic EPS").dropna()
    return eps.sort_index()

def load(symbol: str) -> dict | None:
    """fetch_stock() + analyse(); None when the ticker has no data."""
    raw = fetch_stock(symbol)
    return analyse(raw) if raw else None
