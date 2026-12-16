"""
Benjamin Graham: the Graham number (the most a defensive investor should pay),
his defensive-investor checks, and the net-net (net current asset value) test.

The page side (metric cards, checks table) is views/analysis/graham_strategy.py.
"""
from __future__ import annotations

import math

import pandas as pd

from stock_metrics import _num
from valuations.base import (DIVIDEND, DIVIDEND_GROWTH, OVERVALUED, UNDERVALUED, Method,
                             Valuation, clean_series)

GRAHAM_DEFAULTS = dict(max_pe=15.0, max_pb=1.5, net_net_fraction=2 / 3)
GRAHAM_DIVIDEND_YEARS = 20       # uninterrupted dividends in his defensive checks
GRAHAM_CURRENT_RATIO = 2.0


def graham_number(eps: float, bvps: float, max_pe: float = GRAHAM_DEFAULTS["max_pe"],
                  max_pb: float = GRAHAM_DEFAULTS["max_pb"]) -> float | None:
    """sqrt(max_pe * max_pb * EPS * book value per share): the price at which
    P/E x P/B equals 15 x 1.5 = 22.5. None unless both inputs are positive."""
    if eps is None or bvps is None or eps <= 0 or bvps <= 0:
        return None
    return math.sqrt(max_pe * max_pb * eps * bvps)


def dividend_streak(dividends: pd.Series | None, today: pd.Timestamp | None = None) -> int:
    """Complete calendar years, counting back from last year, with a dividend paid."""
    today = today or pd.Timestamp.today()
    d = clean_series(dividends)
    if d.empty:
        return 0
    yearly = d.groupby(d.index.year).sum()
    streak, y = 0, today.year - 1
    while yearly.get(y, 0) > 0:
        streak, y = streak + 1, y - 1
    return streak


def net_net(stock: dict, fraction: float = GRAHAM_DEFAULTS["net_net_fraction"]) -> dict | None:
    """Net current asset value (current assets - all liabilities) per share in the
    quoted currency, and Graham's buy price (2/3 of it). None without the data or
    when the company reports in another currency than it trades in."""
    ca, tl = _num(stock.get("current_assets")), _num(stock.get("total_liabilities"))
    shares = _num(stock.get("shares"))
    if ca is None or tl is None or not shares or not stock.get("same_currency", True):
        return None
    ncav = (ca - tl) / shares / (stock.get("price_scale") or 1.0)
    buy = ncav * fraction if ncav > 0 else None
    price = stock.get("price")
    return {"ncav": ncav, "buy_below": buy, "fraction": fraction,
            "passed": bool(buy and price is not None and price <= buy)}


def graham_checks(stock: dict, pe: float | None, pb: float | None,
                  max_pe: float = GRAHAM_DEFAULTS["max_pe"],
                  max_pb: float = GRAHAM_DEFAULTS["max_pb"],
                  today: pd.Timestamp | None = None) -> list[dict]:
    """The defensive-investor checks (The Intelligent Investor, ch. 14) that Yahoo
    data allows. Each: {"check", "value", "passed", "rule"}."""
    cur = stock.get("current") or {}
    checks = []

    def add(check, value, passed, rule):
        checks.append({"check": check, "value": value, "passed": passed, "rule": rule})

    add("P/E", "–" if pe is None else f"{pe:.1f}",
        None if pe is None else pe <= max_pe, f"≤ {max_pe:g} (trailing earnings)")
    product = pe * pb if pe is not None and pb is not None else None
    add("P/B", "–" if pb is None else f"{pb:.2f}",
        None if pb is None else (pb <= max_pb or (product is not None and product <= max_pe * max_pb)),
        f"≤ {max_pb:g}, or P/E × P/B ≤ {max_pe * max_pb:g}")
    cr = _num(cur.get("current_ratio"))
    add("Current ratio", "–" if cr is None else f"{cr:.2f}",
        None if cr is None else cr >= GRAHAM_CURRENT_RATIO,
        f"≥ {GRAHAM_CURRENT_RATIO:g} (current assets / current liabilities)")
    ni = clean_series(stock.get("net_income"))
    add("Earnings stability", "–" if ni.empty else f"{(ni > 0).sum()} of {len(ni)} yrs positive",
        None if ni.empty else bool((ni > 0).all()),
        "Profit every year (Graham: 10 yrs; Yahoo has ~4)")
    eps = clean_series(stock.get("eps_history"))
    if len(eps) >= 2 and eps.iloc[0] > 0:
        change = eps.iloc[-1] / eps.iloc[0] - 1
        add("Earnings growth", f"{change:+.0%} ({eps.index[0].year}→{eps.index[-1].year})",
            change > 0, "EPS higher than at the start (Graham: +33% over 10 yrs)")
    else:
        add("Earnings growth", "–", None, "EPS higher than at the start (Graham: +33% over 10 yrs)")
    streak = dividend_streak(stock.get("dividends"), today)
    add("Dividend record", f"{streak} yrs", streak >= GRAHAM_DIVIDEND_YEARS,
        f"Paid every year for ≥ {GRAHAM_DIVIDEND_YEARS} years")
    return checks


def compute(stock: dict, max_pe: float = GRAHAM_DEFAULTS["max_pe"],
            max_pb: float = GRAHAM_DEFAULTS["max_pb"],
            today: pd.Timestamp | None = None) -> Valuation:
    """Graham number from trailing EPS and book value per share. Both come from the
    price and Yahoo's P/E and P/B, so they are in the quoted currency (also for ADRs)."""
    cur = stock.get("current") or {}
    price = _num(stock.get("price"))
    pe, pb = _num(cur.get("pe_trailing")), _num(cur.get("pb"))
    v = Valuation(applicable=False, price=price, currency=stock.get("currency"))
    v.checks = graham_checks(stock, pe, pb, max_pe, max_pb, today)
    v.details = {"net_net": net_net(stock), "pe": pe, "pb": pb,
                 "max_pe": max_pe, "max_pb": max_pb}
    if not price:
        v.reason = "No current price."
        return v
    if pe is None or pe <= 0:
        v.reason = "No positive trailing earnings, so there is no Graham number."
        return v
    if pb is None or pb <= 0:
        v.reason = "No positive book value, so there is no Graham number."
        return v
    eps, bvps = price / pe, price / pb
    v.fair_value = graham_number(eps, bvps, max_pe, max_pb)
    v.buy_below = v.fair_value
    v.applicable = True
    v.verdict = UNDERVALUED if price <= v.fair_value else OVERVALUED
    v.details.update({"eps": eps, "bvps": bvps})
    return v


METHOD = Method(
    "graham", "Graham number", "Benjamin Graham",
    "The most a defensive investor should pay, from earnings and book value. Plus his "
    "defensive checks and the net-net test.",
    "Benjamin Graham (*The Intelligent Investor*, 1949) told defensive investors not to pay "
    "more than 15 times earnings and 1.5 times book value. Because a low P/E can make up "
    "for a higher P/B, he allowed P/E × P/B up to 22.5.\n\n"
    "1. **Graham number** = √(22.5 × EPS × book value per share): the price at which "
    "P/E × P/B is exactly 22.5. EPS and book value per share are derived from the price "
    "and Yahoo's trailing P/E and P/B.\n"
    "2. **Verdict**: undervalued at or below the Graham number, overvalued above it. It is "
    "a ceiling, not a fair value with upside: the margin of safety is already in the "
    "15 and 1.5 limits.\n"
    "3. **Defensive checks**: current ratio ≥ 2, profit every year, earnings growth, a "
    "20-year dividend record, P/E ≤ 15 and P/B ≤ 1.5. Graham asked for 10 years of "
    "earnings; Yahoo gives about 4, so these checks are shorter than in the book.\n"
    "4. **Net-net**: net current asset value = current assets - all liabilities, per "
    "share. Graham bought below 2/3 of it, which is buying the company for less than its "
    "liquid assets and getting the factories for free. Very few large companies pass "
    "today; when one does, check why.\n\n"
    "Most quality and growth companies fail the Graham number: they earn high returns on "
    "little book value. That is a sign the method does not fit them, not automatically "
    "that they are expensive. Graham's own size screen (sales) isn't used, because it "
    "doesn't translate across currencies.",
    compute,
    best_for=(DIVIDEND, DIVIDEND_GROWTH),
    why_style="Mature, profitable companies with real assets and a long dividend record.",
)
