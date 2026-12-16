"""
Discounted cash flow (DCF): what all future free cash flow is worth today,
per share. Two stages: a growth period, then growth fading to a terminal rate.

The page side (sliders, table, charts) is views/analysis/discount_cash_flow.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from stock_metrics import _num
from valuations.base import (DIVIDEND_GROWTH, FAIR, GROWTH, NA, OVERVALUED, UNDERVALUED, Method,
                             Valuation, cagr, clean_series)

DCF_DEFAULTS = dict(discount_rate=0.09, terminal_growth=0.025, years=10, high_growth_years=5)
DCF_GROWTH_CAP = (0.0, 0.15)
DCF_FALLBACK_GROWTH = 0.05
DCF_MARGIN = 0.25      # undervalued when the price is 25%+ below fair value


def dcf_auto_growth(stock: dict) -> tuple[float, str]:
    """Starting growth for a stock: historical FCF growth, else revenue growth,
    else 5%, capped to DCF_GROWTH_CAP. Returns (growth, where it came from)."""
    lo, hi = DCF_GROWTH_CAP
    for name, series in (("free cash flow", stock.get("fcf")), ("revenue", stock.get("revenue"))):
        g = cagr(series)
        if g is not None:
            return float(min(max(g, lo), hi)), f"historical {name} growth"
    return DCF_FALLBACK_GROWTH, "fallback (too little history)"


def dcf_per_share(base_fcf: float, growth: float, discount_rate: float, terminal_growth: float,
                  years: int, high_growth_years: int, net_cash: float, shares: float
                  ) -> tuple[float, list[float], float]:
    """Fair value per share (statement currency, major units), the projected cash
    flows, and the present value of the terminal value.

    Growth is ``growth`` for the first ``high_growth_years``, then fades in a
    straight line to ``terminal_growth`` by the final year."""
    flows, fcf = [], base_fcf
    fade = max(years - high_growth_years, 1)
    for t in range(1, years + 1):
        if t <= high_growth_years:
            g = growth
        else:
            g = growth + (terminal_growth - growth) * (t - high_growth_years) / fade
        fcf *= 1 + g
        flows.append(fcf)
    pv_flows = sum(f / (1 + discount_rate) ** t for t, f in enumerate(flows, 1))
    terminal = flows[-1] * (1 + terminal_growth) / (discount_rate - terminal_growth)
    pv_terminal = terminal / (1 + discount_rate) ** years
    equity = pv_flows + pv_terminal + net_cash
    return equity / shares, flows, pv_terminal


def compute(stock: dict, discount_rate: float = DCF_DEFAULTS["discount_rate"],
            terminal_growth: float = DCF_DEFAULTS["terminal_growth"],
            years: int = DCF_DEFAULTS["years"],
            high_growth_years: int = DCF_DEFAULTS["high_growth_years"],
            growth: float | None = None) -> Valuation:
    """Two-stage DCF on free cash flow. ``growth=None`` uses dcf_auto_growth()."""
    v = Valuation(applicable=False, price=stock.get("price"), currency=stock.get("currency"))
    if discount_rate <= terminal_growth:
        v.reason = "The discount rate must be higher than the terminal growth rate."
        return v
    fcf = clean_series(stock.get("fcf"))
    if len(fcf) == 0:
        v.reason = "Yahoo has no free cash flow figures for this company."
        return v
    base = float(fcf.iloc[-3:].mean())
    if base <= 0:
        v.reason = ("Free cash flow over the last years is negative on average, so a cash flow "
                    "model gives no meaningful value (common for young growth companies, banks "
                    "and insurers).")
        return v
    shares = _num(stock.get("shares"))
    if not shares:
        v.reason = "Number of shares outstanding is unknown."
        return v
    auto_growth, source = dcf_auto_growth(stock)
    g = auto_growth if growth is None else growth
    net_cash = (_num(stock.get("total_cash")) or 0.0) - (_num(stock.get("total_debt")) or 0.0)
    per_share, flows, pv_terminal = dcf_per_share(base, g, discount_rate, terminal_growth, years,
                                                  high_growth_years, net_cash, shares)
    scale = stock.get("price_scale") or 1.0
    v.applicable = True
    v.details = {
        "base_fcf": base, "base_years": len(fcf.iloc[-3:]), "growth": g,
        "growth_source": source if growth is None else "your input", "auto_growth": auto_growth,
        "discount_rate": discount_rate, "terminal_growth": terminal_growth,
        "years": years, "high_growth_years": high_growth_years, "net_cash": net_cash,
        "shares": shares, "flows": flows, "pv_terminal": pv_terminal,
        "statement_currency": stock.get("financial_currency"),
    }
    if per_share <= 0:
        v.fair_value = per_share / scale
        v.verdict = OVERVALUED
        v.reason = "Debt is larger than the value of all future cash flows."
        return v
    if not stock.get("same_currency", True):
        # Fair value is in the reporting currency; comparing it with the quoted
        # price would mix currencies.
        v.details["fair_value_statement_ccy"] = per_share
        v.reason = (f"The company reports in {stock.get('financial_currency')} but trades in "
                    f"{stock.get('currency')}, so the fair value can't be compared with the price.")
        v.verdict = NA
        return v
    v.fair_value = per_share / scale
    v.buy_below = v.fair_value * (1 - DCF_MARGIN)
    if v.price is None:
        v.verdict = NA
    elif v.price <= v.buy_below:
        v.verdict = UNDERVALUED
    elif v.price > v.fair_value:
        v.verdict = OVERVALUED
    else:
        v.verdict = FAIR
    return v


def dcf_sensitivity(stock: dict, rates: list[float], terminals: list[float],
                    **params) -> pd.DataFrame:
    """Fair value per share for each discount rate (rows) x terminal growth (columns)."""
    table = pd.DataFrame(index=rates, columns=terminals, dtype=float)
    for r in rates:
        for tg in terminals:
            res = compute(stock, discount_rate=r, terminal_growth=tg, **params)
            table.loc[r, tg] = res.fair_value if res.fair_value is not None else np.nan
    return table


METHOD = Method(
    "dcf", "Discounted cash flow", None,
    "What all future free cash flow is worth today, per share.",
    "A company is worth the cash it will produce for its owners in the future, "
    "discounted back to today because money later is worth less than money now.\n\n"
    "1. **Starting cash flow**: the average free cash flow (operating cash flow minus "
    "capital spending) of the last 3 fiscal years, which smooths out one-off years.\n"
    "2. **Growth**: for the first years the stock's own historical free cash flow growth "
    "(revenue growth if that is not usable), capped between 0% and 15%. After that the "
    "growth fades in a straight line to the terminal growth rate.\n"
    "3. **Terminal value**: the value of all cash flows after the last projected year, "
    "assuming they grow forever at the terminal rate (keep this near long-run inflation "
    "or GDP growth, 2-3%).\n"
    "4. **Discount rate**: the yearly return you demand. Higher means a lower fair value. "
    "8-10% is common for large, stable companies; use more for riskier ones.\n"
    "5. **Per share**: present value of the cash flows + terminal value + cash - debt, "
    "divided by shares outstanding.\n\n"
    f"**Verdict**: undervalued when the price is at least {DCF_MARGIN:.0%} below the fair "
    "value (a margin of safety for wrong assumptions), overvalued above the fair value. "
    "The result is very sensitive to the discount rate and growth: check the sensitivity "
    "table. Yahoo only provides about 4 years of annual statements, so the historical "
    "growth is short-term. Not meaningful for banks and insurers.",
    compute,
    best_for=(DIVIDEND_GROWTH, GROWTH),
    why_style="Any company with steady positive free cash flow; growth drives most of the value.",
)
