"""
Building blocks shared by every valuation method: the result type
(``Valuation``), the method description (``Method``), verdict labels and small
series helpers. No Streamlit and no network in this package, so every method
is unit-testable on made-up data.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

from stock_metrics import _naive

UNDERVALUED, FAIR, OVERVALUED, NA = "Undervalued", "Fair value", "Overvalued", "Not applicable"

# Investing styles, from income to growth. Each method lists the styles it suits in
# ``Method.best_for``; the page orders the tabs along this range and shows the tags.
DIVIDEND, DIVIDEND_GROWTH, GROWTH = "Dividend", "Dividend growth", "Growth"
STYLES = (DIVIDEND, DIVIDEND_GROWTH, GROWTH)
STYLE_ICON = {DIVIDEND: "💰", DIVIDEND_GROWTH: "🌱", GROWTH: "🚀"}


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
    best_for: tuple[str, ...] = ()   # styles from STYLES this method suits
    why_style: str = ""      # one line: why it suits those styles

    @property
    def style_position(self) -> float:
        """Average place on the Dividend (0) .. Growth (2) range, for ordering tabs."""
        if not self.best_for:
            return 1.0
        return sum(STYLES.index(s) for s in self.best_for) / len(self.best_for)


def clean_series(s: pd.Series | None) -> pd.Series:
    """Float series with a tz-naive date index, sorted, without missing values."""
    if s is None or len(s) == 0:
        return pd.Series(dtype=float)
    s = pd.to_numeric(s, errors="coerce").astype(float).copy()
    s.index = _naive(s.index)
    return s.dropna().sort_index()


def cagr(s: pd.Series) -> float | None:
    """Yearly growth from the oldest to the newest value; None when either end is
    not positive or there are fewer than 3 points."""
    s = clean_series(s)
    if len(s) < 3 or s.iloc[0] <= 0 or s.iloc[-1] <= 0:
        return None
    years = (s.index[-1] - s.index[0]).days / 365.25
    return (s.iloc[-1] / s.iloc[0]) ** (1 / years) - 1 if years > 0 else None

