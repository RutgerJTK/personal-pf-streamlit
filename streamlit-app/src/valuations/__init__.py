"""
Valuation methods for the Stock Analysis page, one module per method.

Each method module (dcf.py, weiss.py, ...) holds the pure calculation and a
``METHOD`` describing it (name, explanation, compute function). This package
only collects them; the matching Streamlit tab lives in views/analysis/.

Adding a method, e.g. Benjamin Graham (already done, as an example):
  1. valuations/graham.py with a compute function and ``METHOD = Method(...)``,
     including ``best_for`` (the investing styles it suits) and ``why_style``;
  2. add it to METHODS below;
  3. views/analysis/graham_strategy.py with ``render(stocks, color)``, and
     register it in TABS at the bottom of views/analysis/stock_analysis.py.

Units follow stock_metrics: fractions for percentages (0.09 = 9%). Prices are
in the stock's quoted currency (pence for GBp), so a fair value can be compared
directly with ``stock["price"]``.
"""
from valuations import buffett, dcf, graham, lynch, munger, templeton, weiss
from valuations.base import (DIVIDEND, DIVIDEND_GROWTH, FAIR, GROWTH, NA, OVERVALUED, STYLE_ICON,
                             STYLES, UNDERVALUED, Method, Valuation)

# Ordered from dividend to growth investing (Method.best_for); ties keep this order.
METHODS: list[Method] = sorted([weiss.METHOD, graham.METHOD, templeton.METHOD, buffett.METHOD,
                                dcf.METHOD, munger.METHOD, lynch.METHOD],
                               key=lambda m: m.style_position)
METHOD_BY_KEY = {m.key: m for m in METHODS}


def short_name(method: Method) -> str:
    """Column header for a method: the investor's surname, else the label's initials
    (Discounted cash flow -> DCF)."""
    if method.investor:
        return method.investor.split()[-1]
    return "".join(w[0] for w in method.label.split()).upper()


def compute_all(stock: dict) -> dict[str, Valuation]:
    """Every method with its default settings, keyed by Method.key."""
    return {m.key: m.compute(stock) for m in METHODS}


def tally(results: dict[str, Valuation]) -> tuple[int, int]:
    """(methods saying undervalued, methods that gave a verdict)."""
    given = [v for v in results.values() if v.verdict != NA]
    return sum(v.verdict == UNDERVALUED for v in given), len(given)

__all__ = ["METHODS", "METHOD_BY_KEY", "short_name", "compute_all", "tally", "Method", "Valuation", "buffett", "dcf", "graham", "lynch",
           "munger", "templeton", "weiss",
           "UNDERVALUED", "FAIR", "OVERVALUED", "NA", "DIVIDEND", "DIVIDEND_GROWTH", "GROWTH",
           "STYLES", "STYLE_ICON"]
