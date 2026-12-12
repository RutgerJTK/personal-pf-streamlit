"""
Valuation methods for the Stock Analysis page, one module per method.

Each method module (dcf.py, weiss.py, ...) holds the pure calculation and a
``METHOD`` describing it (name, explanation, compute function). This package
only collects them; the matching Streamlit tab lives in views/analysis/.

Adding a method, e.g. Benjamin Graham:
  1. valuations/graham.py with a compute function and ``METHOD = Method(...)``;
  2. add it to METHODS below;
  3. views/analysis/graham_strategy.py with ``render(stocks, color)``, and
     register it in TABS at the bottom of views/analysis/stock_analysis.py.

Units follow stock_metrics: fractions for percentages (0.09 = 9%). Prices are
in the stock's quoted currency (pence for GBp), so a fair value can be compared
directly with ``stock["price"]``.
"""
from valuations import dcf, weiss
from valuations.base import FAIR, NA, OVERVALUED, UNDERVALUED, Method, Valuation

METHODS: list[Method] = [dcf.METHOD, weiss.METHOD]
METHOD_BY_KEY = {m.key: m for m in METHODS}

__all__ = ["METHODS", "METHOD_BY_KEY", "Method", "Valuation", "dcf", "weiss",
           "UNDERVALUED", "FAIR", "OVERVALUED", "NA"]
