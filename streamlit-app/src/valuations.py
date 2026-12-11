"""
Valuation methods for the Stock Analysis page.

Every method is a ``Method`` in ``METHODS``: a name, a short explanation and a
pure ``compute(stock, **params)`` that takes one ``stock_metrics.analyse()``
result and returns a ``Valuation``. No network and no Streamlit in here, so
methods are unit-testable and can later be mixed and matched per investor
(Graham, Lynch, ...) by adding one entry to ``METHODS``.

Units follow stock_metrics: fractions for percentages (0.09 = 9%). Prices are in
the stock's quoted currency (pence for GBp), so a fair value can be compared
directly with ``stock["price"]``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from stock_metrics import _naive, _num, dividend_growth_years

UNDERVALUED, FAIR, OVERVALUED, NA = "Undervalued", "Fair value", "Overvalued", "Not applicable"


@dataclass
class Valuation:
    """Outcome of one method for one stock."""
    applicable: bool
    reason: str = ""                       # why not applicable, or a caveat
    fair_value: float | None = None        # per share, quoted currency
    buy_below: float | None = None         # price at or below which it counts as cheap
    sell_above: float | None = None        # price at or above which it counts as expensive
    price: float | None = None
    currency: str | None = None
    verdict: str = NA
    details: dict = field(default_factory=dict)   # method-specific numbers for the page
    checks: list[dict] = field(default_factory=list)  # [{"check", "value", "passed", "rule"}]

    @property
    def upside(self) -> float | None:
        if self.fair_value is None or not self.price:
            return None
        return self.fair_value / self.price - 1


@dataclass(frozen=True)
class Method:
    key: str
    label: str
    investor: str | None
    summary: str            # one line, shown at the top of the tab
    explanation: str        # markdown, shown in "How does this work?"
    compute: Callable[..., Valuation]


# --- helpers ------------------------------------------------------------------------

def _clean(s: pd.Series | None) -> pd.Series:
    if s is None or len(s) == 0:
        return pd.Series(dtype=float)
    s = pd.to_numeric(s, errors="coerce").astype(float).copy()
    s.index = _naive(s.index)
    return s.dropna().sort_index()


def _cagr(s: pd.Series) -> float | None:
    """Yearly growth from the oldest to the newest value; None when either end is
    not positive or there are fewer than 3 points."""
    s = _clean(s)
    if len(s) < 3 or s.iloc[0] <= 0 or s.iloc[-1] <= 0:
        return None
    years = (s.index[-1] - s.index[0]).days / 365.25
    return (s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1 if years > 0 else None


# --- Discounted cash flow ------------------------------------------------------------

DCF_DEFAULTS = dict(discount_rate=0.09, terminal_growth=0.025, years=10, high_growth_years=5)
DCF_GROWTH_CAP = (0.0, 0.15)
DCF_FALLBACK_GROWTH = 0.05
DCF_MARGIN = 0.25      # undervalued when the price is 25%+ below fair value


def dcf_auto_growth(stock: dict) -> tuple[float, str]:
    """Starting growth for a stock: historical FCF growth, else revenue growth,
    else 5%, capped to DCF_GROWTH_CAP. Returns (growth, where it came from)."""
    lo, hi = DCF_GROWTH_CAP
    for name, series in (("free cash flow", stock.get("fcf")), ("revenue", stock.get("revenue"))):
        g = _cagr(series)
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


def dcf(stock: dict, discount_rate: float = DCF_DEFAULTS["discount_rate"],
        terminal_growth: float = DCF_DEFAULTS["terminal_growth"],
        years: int = DCF_DEFAULTS["years"],
        high_growth_years: int = DCF_DEFAULTS["high_growth_years"],
        growth: float | None = None) -> Valuation:
    """Two-stage DCF on free cash flow. ``growth=None`` uses dcf_auto_growth()."""
    v = Valuation(applicable=False, price=stock.get("price"), currency=stock.get("currency"))
    if discount_rate <= terminal_growth:
        v.reason = "The discount rate must be higher than the terminal growth rate."
        return v
    fcf = _clean(stock.get("fcf"))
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
            res = dcf(stock, discount_rate=r, terminal_growth=tg, **params)
            table.loc[r, tg] = res.fair_value if res.fair_value is not None else np.nan
    return table


# --- Geraldine Weiss dividend-yield theory -------------------------------------------

WEISS_DEFAULTS = dict(lookback_years=10, low_pct=0.05, high_pct=0.95, near=0.10)
WEISS_MIN_YEARS = 3          # of positive yields needed for meaningful bands


def trailing_yield(prices: pd.Series | None, dividends: pd.Series | None) -> pd.DataFrame:
    """Daily trailing-12-month dividend per share and yield.
    Columns: price, ttm_dividend, yield. Days with no dividend in the past year get
    yield 0. When the first payment falls inside the price history, the year after it
    is dropped (the trailing sum would hold fewer payments than usual)."""
    p = _clean(prices)
    d = _clean(dividends)
    if p.empty or d.empty:
        return pd.DataFrame(columns=["price", "ttm_dividend", "yield"])
    cum = d.cumsum()
    t_idx = cum.index.values

    def cum_at(dates: pd.DatetimeIndex) -> np.ndarray:
        """Cumulative dividends paid up to and including each date."""
        pos = np.searchsorted(t_idx, dates.values, side="right") - 1
        return np.where(pos >= 0, cum.values[np.clip(pos, 0, None)], 0.0)

    ttm = cum_at(p.index) - cum_at(p.index - pd.DateOffset(years=1))
    df = pd.DataFrame({"price": p.values, "ttm_dividend": ttm}, index=p.index)
    if d.index[0] > p.index[0]:
        # First year after the first payment holds fewer payments than usual.
        df = df[df.index >= d.index[0] + pd.DateOffset(years=1)]
    df["yield"] = df["ttm_dividend"] / df["price"]
    return df


def weiss_quality_checks(dividends: pd.Series | None, current: dict | None = None,
                         safety: dict | None = None,
                         today: pd.Timestamp | None = None) -> list[dict]:
    """Geraldine Weiss's blue-chip screens that Yahoo data allows, plus the app's
    own dividend safety grade. Each: {"check", "value", "passed", "rule"}."""
    today = today or pd.Timestamp.today()
    d = _clean(dividends)
    checks = []
    yearly = d.groupby(d.index.year).sum() if not d.empty else pd.Series(dtype=float)
    yearly = yearly[yearly.index < today.year]          # current year is incomplete
    last = today.year - 1

    # 1. Uninterrupted dividends for 25 years.
    streak = 0
    if not yearly.empty:
        for y in range(last, int(yearly.index.min()) - 1, -1):
            if yearly.get(y, 0) > 0:
                streak += 1
            else:
                break
    first = int(yearly.index.min()) if not yearly.empty else None
    note = f"{streak} yrs" + (" (all Yahoo has)" if streak and first == last - streak + 1 else "")
    checks.append({"check": "Dividends paid without interruption", "value": note,
                   "passed": streak >= 25, "rule": "Paid every year for ≥ 25 years"})

    # 2. Raised in at least 5 of the last 12 years.
    raises = sum(1 for y in range(last - 11, last + 1)
                 if yearly.get(y, 0) > 0 and yearly.get(y - 1, 0) > 0
                 and yearly.get(y) > yearly.get(y - 1) * 1.0001)
    checks.append({"check": "Dividend raised", "value": f"{raises} of last 12 yrs",
                   "passed": raises >= 5, "rule": "Raised in ≥ 5 of the last 12 years"})

    # 3. Not cut in the last 12 years.
    cuts = [y for y in range(last - 11, last + 1)
            if yearly.get(y - 1, 0) > 0 and yearly.get(y, 0) < yearly.get(y - 1) * 0.98]
    checks.append({"check": "No dividend cut", "value": ", ".join(map(str, cuts)) or "none",
                   "passed": not cuts,
                   "rule": "Yearly total not more than 2% lower than the year before, last 12 years"})

    # 4. The app's dividend safety grade.
    grade = (safety or {}).get("grade")
    checks.append({"check": "Dividend safety grade", "value": grade or "–",
                   "passed": None if grade is None else grade in ("A", "B", "C"),
                   "rule": "C or better (see Metrics → Dividends)"})

    # 5. Current streak of increases, for context.
    yrs = (current or {}).get("dividend_growth_years")
    if yrs is None:
        yrs = dividend_growth_years(dividends, today) if not d.empty else None
    checks.append({"check": "Years of dividend growth", "value": "–" if yrs is None else f"{yrs}",
                   "passed": None if yrs is None else yrs >= 10,
                   "rule": "≥ 10 consecutive years (informational)"})
    return checks


def weiss(stock: dict, lookback_years: int = WEISS_DEFAULTS["lookback_years"],
          low_pct: float = WEISS_DEFAULTS["low_pct"], high_pct: float = WEISS_DEFAULTS["high_pct"],
          near: float = WEISS_DEFAULTS["near"], today: pd.Timestamp | None = None) -> Valuation:
    """Dividend-yield theory: the stock is cheap when its yield is near its own
    historically high yield, expensive near its historically low yield."""
    today = (today or pd.Timestamp.today()).normalize()
    v = Valuation(applicable=False, price=stock.get("price"), currency=stock.get("currency"))
    v.checks = weiss_quality_checks(stock.get("dividends"), stock.get("current"),
                                    stock.get("safety"), today)
    ty = trailing_yield(stock.get("prices"), stock.get("dividends"))
    if not ty.empty:
        ty = ty[ty.index >= today - pd.DateOffset(years=lookback_years)]
    paying = ty[ty["yield"] > 0]
    if paying.empty:
        v.reason = "The stock paid no dividend in this period, so the yield method does not apply."
        return v
    span = (paying.index[-1] - paying.index[0]).days / 365.25
    if span < WEISS_MIN_YEARS:
        v.reason = f"Less than {WEISS_MIN_YEARS} years of dividend history in this period."
        return v
    dps = float(ty["ttm_dividend"].iloc[-1])
    if dps <= 0:
        v.reason = "No dividend paid in the last 12 months (suspended or cut)."
        return v
    y_low = float(paying["yield"].quantile(low_pct))      # expensive band
    y_high = float(paying["yield"].quantile(high_pct))    # cheap band
    y_avg = float(paying["yield"].mean())
    price = v.price if v.price is not None else float(ty["price"].iloc[-1])
    v.price = price
    v.applicable = True
    v.buy_below = dps / y_high
    v.sell_above = dps / y_low
    v.fair_value = dps / y_avg
    cur_yield = dps / price
    # Position of today's yield between the bands: 0 = at low yield (expensive),
    # 1 = at high yield (cheap).
    pos = (cur_yield - y_low) / (y_high - y_low) if y_high > y_low else 0.5
    if price <= v.buy_below * (1 + near):
        v.verdict = UNDERVALUED
    elif price >= v.sell_above * (1 - near):
        v.verdict = OVERVALUED
    else:
        v.verdict = FAIR
    v.details = {
        "dividend_ttm": dps, "current_yield": cur_yield, "yield_high": y_high,
        "yield_low": y_low, "yield_avg": y_avg, "position": float(min(max(pos, 0), 1)),
        "from": paying.index[0], "lookback_years": lookback_years, "near": near,
        "low_pct": low_pct, "high_pct": high_pct,
        "bands": pd.DataFrame({"price": ty["price"],
                               "undervalued": ty["ttm_dividend"] / y_high,
                               "overvalued": ty["ttm_dividend"] / y_low}).where(ty["ttm_dividend"] > 0),
    }
    return v


# --- registry ----------------------------------------------------------------------

METHODS: list[Method] = [
    Method(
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
        dcf,
    ),
    Method(
        "weiss", "Dividend yield (Weiss)", "Geraldine Weiss",
        "Cheap when the dividend yield is near its historical high, expensive near its low.",
        "Geraldine Weiss (*Dividends Don't Lie*, Investment Quality Trends) argued that for "
        "mature, high-quality dividend payers the yield moves between a fairly stable high "
        "and low over the years. Because the dividend is set by the board and the price by "
        "the market, the yield shows when the market is too pessimistic or too optimistic.\n\n"
        "1. **Trailing yield**: every trading day, the dividends of the past 12 months / "
        "price, over the chosen lookback.\n"
        "2. **Bands**: the high yield is the 95th percentile and the low yield the 5th "
        "percentile of those daily yields (not the absolute extremes, so a single crash day "
        "does not set the band). Days without a dividend are left out.\n"
        "3. **Prices**: undervalued price = current dividend / high yield, overvalued price = "
        "current dividend / low yield. In the chart these lines move with the dividend.\n\n"
        f"**Verdict**: undervalued within {WEISS_DEFAULTS['near']:.0%} of the undervalued "
        f"price, overvalued within {WEISS_DEFAULTS['near']:.0%} of the overvalued price, fair "
        "in between.\n\n"
        "**Quality first**: Weiss only used this on blue chips. The checks below cover what "
        "Yahoo data allows: 25 years of uninterrupted dividends, raised in at least 5 of the "
        "last 12 years, no cuts, plus this app's dividend safety grade. Her other screens "
        "(S&P rating A- or better, earnings up in 7 of the last 12 years, enough institutional "
        "holders and shares outstanding) can't be checked with Yahoo data. A rising yield "
        "with a falling business is a value trap, not a bargain; special dividends and "
        "currency changes can distort the yearly totals.",
        weiss,
    ),
]

METHOD_BY_KEY = {m.key: m for m in METHODS}
