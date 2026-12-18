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
        return pd.Series(dtype=float, index=pd.DatetimeIndex([]))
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



def is_financial(stock: dict) -> bool:
    """Banks and insurers: capex, working capital and invested capital mean little there."""
    return (stock.get("sector") or "") == "Financial Services"


def blank_checks(checks: list[dict], note: str = "– (bank / insurer)") -> list[dict]:
    """The same checks with no value and no pass/fail, for stocks they don't fit."""
    return [{**c, "value": note, "passed": None} for c in checks]


def aligned(*series: pd.Series | None) -> pd.DataFrame:
    """Yearly series side by side on the fiscal year ends they share (outer dates
    dropped), oldest first. Columns are numbered 0, 1, ..."""
    frames = [clean_series(s) for s in series]
    if not all(len(f) for f in frames):
        return pd.DataFrame(columns=range(len(frames)), dtype=float)
    df = pd.concat(frames, axis=1, join="inner").sort_index()
    df.columns = range(len(frames))
    return df


def growth_from(*candidates: tuple[str, pd.Series | None], cap: tuple[float, float],
                fallback: float) -> tuple[float, str]:
    """First usable historical growth among (name, series), capped to ``cap``;
    ``fallback`` when none is usable. Returns (growth, where it came from)."""
    lo, hi = cap
    for name, series in candidates:
        g = cagr(series)
        if g is not None:
            return float(min(max(g, lo), hi)), f"historical {name} growth"
    return fallback, "fallback (too little history)"


def set_cash_flow_verdict(v: Valuation, per_share: float, stock: dict, margin: float) -> None:
    """Fill fair value, buy price and verdict from a per-share value in the statement
    currency (major units), as the DCF does: undervalued at ``margin`` below fair value,
    overvalued above it, not comparable when the company reports in another currency."""
    scale = stock.get("price_scale") or 1.0
    if per_share <= 0:
        v.fair_value = per_share / scale
        v.verdict = OVERVALUED
        v.reason = "Debt is larger than the value of all future cash flows."
        return
    if not stock.get("same_currency", True):
        v.details["fair_value_statement_ccy"] = per_share
        v.reason = (f"The company reports in {stock.get('financial_currency')} but trades in "
                    f"{stock.get('currency')}, so the fair value can't be compared with the price.")
        v.verdict = NA
        return
    v.fair_value = per_share / scale
    v.buy_below = v.fair_value * (1 - margin)
    if v.price is None:
        v.verdict = NA
    elif v.price <= v.buy_below:
        v.verdict = UNDERVALUED
    elif v.price > v.fair_value:
        v.verdict = OVERVALUED
    else:
        v.verdict = FAIR
