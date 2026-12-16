"""
Geraldine Weiss dividend-yield theory: a quality dividend stock is cheap when
its yield is near its own historical high, expensive near its historical low.
Includes her blue-chip quality checks that Yahoo data allows.

The page side (checks table, bands, chart) is views/analysis/weiss_strategy.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from stock_metrics import dividend_growth_years
from valuations.base import (DIVIDEND, FAIR, OVERVALUED, UNDERVALUED, Method, Valuation,
                             clean_series)

WEISS_DEFAULTS = dict(lookback_years=10, low_pct=0.05, high_pct=0.95, near=0.10)
WEISS_MIN_YEARS = 3          # of positive yields needed for meaningful bands


def trailing_yield(prices: pd.Series | None, dividends: pd.Series | None) -> pd.DataFrame:
    """Daily trailing-12-month dividend per share and yield.
    Columns: price, ttm_dividend, yield. Days with no dividend in the past year get
    yield 0. When the first payment falls inside the price history, the year after it
    is dropped (the trailing sum would hold fewer payments than usual)."""
    p = clean_series(prices)
    d = clean_series(dividends)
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
    d = clean_series(dividends)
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


def compute(stock: dict, lookback_years: int = WEISS_DEFAULTS["lookback_years"],
            low_pct: float = WEISS_DEFAULTS["low_pct"],
            high_pct: float = WEISS_DEFAULTS["high_pct"], near: float = WEISS_DEFAULTS["near"],
            today: pd.Timestamp | None = None) -> Valuation:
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


METHOD = Method(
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
    compute,
    best_for=(DIVIDEND,),
    why_style="Only works for long-time dividend payers; the dividend is the whole valuation.",
)
