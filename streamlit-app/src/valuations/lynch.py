"""
Peter Lynch: a fairly priced company has a P/E equal to its growth rate. His
dividend-adjusted version adds the yield: (growth % + yield %) / P/E, where
below 1 is poor, 1 to 2 is okay and 2 or more is what he looked for.

The page side (growth input, metric cards) is views/analysis/lynch_strategy.py.
"""
from __future__ import annotations

from stock_metrics import _num
from valuations.base import (DIVIDEND_GROWTH, FAIR, GROWTH, OVERVALUED, UNDERVALUED, Method,
                             Valuation, cagr, clean_series)

LYNCH_GROWTH_CAP = (0.0, 0.25)   # Lynch distrusted growth above ~25% as unsustainable
LYNCH_GOOD_RATIO = 2.0           # (growth + yield) / P/E at or above: undervalued
# Lynch's categories by earnings growth (One Up on Wall Street, ch. 7), rounded.
LYNCH_CATEGORIES = [(0.15, "Fast grower"), (0.05, "Stalwart"), (float("-inf"), "Slow grower")]


def lynch_category(growth: float) -> str:
    return next(name for floor, name in LYNCH_CATEGORIES if growth >= floor)


def lynch_auto_growth(stock: dict) -> tuple[float | None, str]:
    """Earnings growth for a stock: historical EPS growth over the years Yahoo has,
    else the analysts' next-year estimate (trailing P/E / forward P/E - 1). Capped to
    LYNCH_GROWTH_CAP. Returns (growth or None, where it came from)."""
    lo, hi = LYNCH_GROWTH_CAP
    eps = clean_series(stock.get("eps_history"))
    g = cagr(eps)
    if g is not None:
        span = eps.index[-1].year - eps.index[0].year
        return float(min(max(g, lo), hi)), f"historical EPS growth ({span} yrs)"
    cur = stock.get("current") or {}
    pe, fpe = _num(cur.get("pe_trailing")), _num(cur.get("pe_forward"))
    if pe and fpe and pe > 0 and fpe > 0:
        return float(min(max(pe / fpe - 1, lo), hi)), "analyst estimate for next year"
    return None, "not enough earnings history"


def compute(stock: dict, growth: float | None = None) -> Valuation:
    """Fair P/E = growth % + dividend yield %. ``growth=None`` uses lynch_auto_growth()."""
    cur = stock.get("current") or {}
    price = _num(stock.get("price"))
    pe = _num(cur.get("pe_trailing"))
    v = Valuation(applicable=False, price=price, currency=stock.get("currency"))
    if not price:
        v.reason = "No current price."
        return v
    if pe is None or pe <= 0:
        v.reason = "No positive trailing earnings, so there is no P/E to compare with growth."
        return v
    auto, source = lynch_auto_growth(stock)
    g = auto if growth is None else growth
    if g is None:
        v.reason = "Too little earnings history to estimate growth. Set the growth yourself."
        return v
    y = _num(cur.get("dividend_yield")) or 0.0
    fair_pe = (g + y) * 100
    ratio = fair_pe / pe
    v.applicable = True
    v.fair_value = price * fair_pe / pe            # = EPS x fair P/E
    v.buy_below = v.fair_value / LYNCH_GOOD_RATIO
    if ratio >= LYNCH_GOOD_RATIO:
        v.verdict = UNDERVALUED
    elif ratio >= 1:
        v.verdict = FAIR
    else:
        v.verdict = OVERVALUED
    v.details = {
        "pe": pe, "growth": g, "growth_source": source if growth is None else "your input",
        "auto_growth": auto, "dividend_yield": y, "fair_pe": fair_pe, "ratio": ratio,
        "peg": pe / (g * 100) if g > 0 else None, "category": lynch_category(g),
    }
    if g < 0.05:
        v.reason = ("Growth below 5%: Lynch called these slow growers and bought them for the "
                    "dividend, not with this ratio. The dividend methods fit them better.")
    return v


METHOD = Method(
    "lynch", "PEG ratio (Lynch)", "Peter Lynch",
    "A fairly priced company has a P/E about equal to its earnings growth rate plus its "
    "dividend yield.",
    "Peter Lynch (*One Up on Wall Street*, 1989; Fidelity Magellan) looked for growth at a "
    "reasonable price (GARP): a company growing earnings 20% a year is fairly priced at "
    "about 20 times earnings.\n\n"
    "1. **Growth**: the yearly growth of earnings per share over the years Yahoo has "
    "(about 4), or the analysts' estimate for next year when that isn't usable. Capped "
    f"between {LYNCH_GROWTH_CAP[0]:.0%} and {LYNCH_GROWTH_CAP[1]:.0%}: Lynch distrusted "
    "faster growth as unsustainable. Use the toggle to enter your own estimate.\n"
    "2. **Dividend-adjusted ratio** = (growth % + dividend yield %) / P/E. Lynch: below "
    "1 is poor, 1.5 is okay, 2 or more is what you're looking for. The classic PEG ratio "
    "(P/E / growth) is shown too; it is the reverse without the dividend, so lower is "
    "better and below 1 is cheap.\n"
    "3. **Fair value** = EPS × (growth % + yield %): the price at which the ratio is "
    "exactly 1.\n\n"
    f"**Verdict**: undervalued at a ratio of {LYNCH_GOOD_RATIO:g} or more, fair from 1 to "
    f"{LYNCH_GOOD_RATIO:g}, overvalued below 1.\n\n"
    "**Category**: Lynch sorted companies by growth: slow growers (below ~5%), stalwarts "
    "(~5-15%) and fast growers (15% and more). The ratio is meant for stalwarts and fast "
    "growers. One good or bad year can swing the 4-year growth a lot, so check whether it "
    "matches what you expect for the years ahead.",
    compute,
    best_for=(DIVIDEND_GROWTH, GROWTH),
    why_style="Made for growing earnings; the dividend-adjusted ratio also credits dividend growers.",
)
