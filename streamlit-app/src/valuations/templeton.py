"""
John Templeton: buy at the point of maximum pessimism. A stock is cheap when its
forward P/E is well below the P/E it usually trades at, especially after a big fall.

The page side (lookback, P/E chart, pessimism signals) is views/analysis/templeton_strategy.py.
"""
from __future__ import annotations

import pandas as pd

from stock_metrics import _num
from valuations.base import (DIVIDEND, DIVIDEND_GROWTH, FAIR, OVERVALUED, UNDERVALUED, Method,
                             Valuation, clean_series)

TEMPLETON_DEFAULTS = dict(lookback_years=5, band=0.20)
TEMPLETON_REPORT_LAG = pd.Timedelta(days=90)   # annual results are public ~3 months after year end
TEMPLETON_MIN_YEARS = 2                         # of daily P/E needed for a usable median
TEMPLETON_BIG_FALL = -0.30


def daily_pe(stock: dict, lookback_years: int = TEMPLETON_DEFAULTS["lookback_years"],
             today: pd.Timestamp | None = None) -> pd.Series:
    """Each trading day's price / the latest annual EPS published by then (period end
    + 90 days). Empty when the statement currency differs from the trading currency,
    and days with zero or negative EPS are left out."""
    today = (today or pd.Timestamp.today()).normalize()
    p = clean_series(stock.get("prices"))
    eps = clean_series(stock.get("eps_history"))
    if p.empty or eps.empty or not stock.get("same_currency", True):
        return pd.Series(dtype=float)
    p = p[p.index >= today - pd.DateOffset(years=lookback_years)]
    known = eps.copy()
    known.index = known.index + TEMPLETON_REPORT_LAG
    e = known.reindex(p.index, method="ffill")
    pe = p * (stock.get("price_scale") or 1.0) / e.where(e > 0)
    return pe.dropna()


def compute(stock: dict, lookback_years: int = TEMPLETON_DEFAULTS["lookback_years"],
            band: float = TEMPLETON_DEFAULTS["band"],
            today: pd.Timestamp | None = None) -> Valuation:
    """Fair value = forward EPS x the stock's own median P/E over the lookback.
    Undervalued more than ``band`` below it, overvalued more than ``band`` above."""
    today = (today or pd.Timestamp.today()).normalize()
    cur = stock.get("current") or {}
    price = _num(stock.get("price"))
    v = Valuation(applicable=False, price=price, currency=stock.get("currency"))
    pe_hist = daily_pe(stock, lookback_years, today)
    prices = clean_series(stock.get("prices"))
    window = prices[prices.index >= today - pd.DateOffset(years=lookback_years)]
    drawdown = price / float(window.max()) - 1 if price and not window.empty else None
    v.details = {"pe_history": pe_hist, "drawdown": drawdown, "lookback_years": lookback_years,
                 "band": band}
    pe_t, pe_f = _num(cur.get("pe_trailing")), _num(cur.get("pe_forward"))
    span = (pe_hist.index[-1] - pe_hist.index[0]).days / 365.25 if len(pe_hist) else 0
    if span >= TEMPLETON_MIN_YEARS:
        median_pe, median_source = float(pe_hist.median()), f"daily, since {pe_hist.index[0]:%b %Y}"
    else:
        yearly = stock.get("history")
        yearly = yearly["pe_trailing"].dropna() if yearly is not None and "pe_trailing" in yearly \
            else pd.Series(dtype=float)
        yearly = yearly[yearly > 0]
        median_pe = float(yearly.median()) if len(yearly) >= 3 else None
        median_source = f"{len(yearly)} fiscal year ends"
    v.details.update({"pe_trailing": pe_t, "pe_forward": pe_f, "median_pe": median_pe,
                      "median_source": median_source})
    v.checks = templeton_checks(pe_hist, pe_t, pe_f, median_pe, drawdown, lookback_years)
    if not price:
        v.reason = "No current price."
        return v
    if median_pe is None:
        v.reason = "Too little earnings history to know the P/E this stock usually trades at."
        return v
    if pe_f and pe_f > 0:
        used, eps_source = pe_f, "forward"
    elif pe_t and pe_t > 0:
        used, eps_source = pe_t, "trailing (no analyst forecast)"
    else:
        v.reason = "No positive expected or past earnings, so there is no P/E to compare."
        return v
    v.applicable = True
    v.fair_value = price / used * median_pe
    v.buy_below = v.fair_value * (1 - band)
    v.sell_above = v.fair_value * (1 + band)
    v.verdict = UNDERVALUED if price <= v.buy_below else OVERVALUED if price >= v.sell_above \
        else FAIR
    v.details.update({"pe_used": used, "eps_source": eps_source, "eps": price / used})
    if eps_source != "forward":
        v.reason = "No analyst forecast, so the trailing P/E is used."
    return v


def templeton_checks(pe_hist: pd.Series, pe_t, pe_f, median_pe, drawdown,
                     lookback_years: int) -> list[dict]:
    """Signs of pessimism Templeton looked for. ``passed`` means the sign is there.
    Each: {"check", "value", "passed", "rule"}."""
    checks = []

    def add(check, value, passed, rule):
        checks.append({"check": check, "value": value, "passed": passed, "rule": rule})

    add(f"Fall from {lookback_years}-yr high", "–" if drawdown is None else f"{drawdown:.0%}",
        None if drawdown is None else drawdown <= TEMPLETON_BIG_FALL,
        f"{TEMPLETON_BIG_FALL:.0%} or more: the crowd is selling")
    if pe_f and median_pe:
        add("Forward P/E vs usual", f"{pe_f:.1f} vs {median_pe:.1f}", pe_f < median_pe,
            "Below its own median P/E")
    else:
        add("Forward P/E vs usual", "–", None, "Below its own median P/E")
    if pe_t and len(pe_hist):
        pct = float((pe_hist < pe_t).mean())
        add("P/E in its own range", f"cheaper than {1 - pct:.0%} of days",
            pct <= 0.25, f"In the cheapest quarter of the last {lookback_years} yrs")
    else:
        add("P/E in its own range", "–", None, f"In the cheapest quarter of the last {lookback_years} yrs")
    if pe_t and pe_f and pe_t > 0 and pe_f > 0:
        add("Earnings expected to grow", f"P/E {pe_t:.1f} → {pe_f:.1f}", pe_f < pe_t,
            "Forward P/E below trailing: pessimism about the price, not the business")
    else:
        add("Earnings expected to grow", "–", None,
            "Forward P/E below trailing: pessimism about the price, not the business")
    return checks


METHOD = Method(
    "templeton", "Forward P/E (Templeton)", "John Templeton",
    "Cheap when the expected-earnings P/E is well below what the stock usually trades at, "
    "ideally after a big fall.",
    "Sir John Templeton: *\"The time of maximum pessimism is the best time to buy.\"* He "
    "searched worldwide for stocks trading at a low price compared with what the company "
    "would earn in the coming years, and bought when others were selling.\n\n"
    "1. **Usual P/E**: each trading day's price divided by the latest published annual "
    "earnings per share (results count from 3 months after the year end), over the "
    "lookback. The median of those daily P/Es is the P/E the market usually pays for this "
    "stock. With too little daily history, the median of the year-end P/Es is used.\n"
    "2. **Forward earnings**: price / forward P/E, the analysts' estimate for the next "
    "12 months (trailing earnings when there is no estimate).\n"
    "3. **Fair value** = forward EPS × usual P/E: the price if the stock traded at its "
    "normal multiple of next year's earnings.\n\n"
    f"**Verdict**: undervalued more than {TEMPLETON_DEFAULTS['band']:.0%} below fair value, "
    f"overvalued more than {TEMPLETON_DEFAULTS['band']:.0%} above, fair in between.\n\n"
    "**Pessimism signals**: a big fall from the recent high, a forward P/E below its usual "
    "level and in the cheapest quarter of its range, while analysts still expect earnings "
    "to grow. Templeton also compared P/Es across countries and with the market; that "
    "isn't done here. A low P/E can also be right: check that the earnings estimate is "
    "believable, especially for cyclical companies at their peak.",
    compute,
    best_for=(DIVIDEND, DIVIDEND_GROWTH),
    why_style="Beaten-down but profitable companies, often mature payers the market has given up on.",
)
