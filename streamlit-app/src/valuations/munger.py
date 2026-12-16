"""
Charlie Munger: a great business earns a high return on invested capital (ROIC)
year after year, and can reinvest at that rate. Value comes from the value-driver
formula: cash to owners = NOPAT x (1 - growth / ROIC), so the higher the ROIC,
the less profit has to be reinvested for the same growth.

The page side (slider, ROIC chart, checks) is views/analysis/munger_strategy.py.
"""
from __future__ import annotations

import pandas as pd

from stock_metrics import _num
from valuations.base import (DIVIDEND_GROWTH, GROWTH, Method, Valuation, aligned, blank_checks,
                             clean_series, growth_from, is_financial, set_cash_flow_verdict)
from valuations.dcf import DCF_DEFAULTS, DCF_FALLBACK_GROWTH, DCF_GROWTH_CAP, DCF_MARGIN

MUNGER_DEFAULTS = dict(discount_rate=DCF_DEFAULTS["discount_rate"])
MUNGER_DEFAULT_TAX = 0.21     # when Yahoo gives no usable tax rate
MUNGER_TAX_CAP = (0.0, 0.40)
MUNGER_GREAT_ROIC = 0.15
MUNGER_STABLE = 2 / 3         # lowest ROIC year at least this share of the highest
MUNGER_MIN_GROSS_MARGIN = 0.40


def roic_table(stock: dict) -> pd.DataFrame:
    """Yearly NOPAT, invested capital and ROIC, oldest first.
    NOPAT = EBIT x (1 - tax rate); invested capital = equity + debt - cash (year end).
    Tax rate: Yahoo's 'Tax Rate For Calcs', else tax / pretax income, else 21%.
    Columns: ebit, tax_rate, nopat, invested_capital, roic."""
    cols = ["ebit", "tax_rate", "nopat", "invested_capital", "roic"]
    df = aligned(stock.get("ebit"), stock.get("equity_history"))
    if df.empty:
        return pd.DataFrame(columns=cols, dtype=float)
    df.columns = ["ebit", "equity"]
    debt = clean_series(stock.get("debt_history")).reindex(df.index).fillna(0.0)
    cash = clean_series(stock.get("cash_history")).reindex(df.index).fillna(0.0)
    rate = clean_series(stock.get("tax_rate")).reindex(df.index)
    pretax = clean_series(stock.get("pretax_income")).reindex(df.index)
    tax = clean_series(stock.get("tax_provision")).reindex(df.index)
    implied = (tax / pretax.where(pretax > 0))
    lo, hi = MUNGER_TAX_CAP
    df["tax_rate"] = rate.fillna(implied).fillna(MUNGER_DEFAULT_TAX).clip(lo, hi)
    df["nopat"] = df["ebit"] * (1 - df["tax_rate"])
    df["invested_capital"] = df["equity"] + debt - cash
    df["roic"] = (df["nopat"] / df["invested_capital"].where(df["invested_capital"] > 0))
    return df[cols]


def value_driver_per_share(nopat: float, roic: float, growth: float, discount_rate: float,
                           terminal_growth: float, years: int, high_growth_years: int,
                           net_cash: float, shares: float) -> tuple[float, list[float], float]:
    """Two-stage value-driver model. Each year NOPAT grows by g and the owners get
    NOPAT x (1 - g / ROIC): the rest is reinvested to produce that growth. Growth fades
    from ``growth`` to ``terminal_growth`` like the DCF. Returns (value per share in
    statement currency, yearly cash to owners, present value of the terminal value)."""
    flows, n = [], nopat
    fade = max(years - high_growth_years, 1)
    for t in range(1, years + 1):
        g = growth if t <= high_growth_years else \
            growth + (terminal_growth - growth) * (t - high_growth_years) / fade
        n *= 1 + g
        flows.append(n * (1 - min(g / roic, 1.0)))
    pv = sum(f / (1 + discount_rate) ** t for t, f in enumerate(flows, 1))
    terminal = (n * (1 + terminal_growth) * (1 - min(terminal_growth / roic, 1.0))
                / (discount_rate - terminal_growth))
    pv_terminal = terminal / (1 + discount_rate) ** years
    return (pv + pv_terminal + net_cash) / shares, flows, pv_terminal


def munger_checks(stock: dict, table: pd.DataFrame, discount_rate: float) -> list[dict]:
    """Quality checks: ROIC above the cost of capital every year, high and steady, and
    a high gross margin as a sign of pricing power. Each: {"check", "value", "passed", "rule"}."""
    roic = table["roic"].dropna()
    checks = []

    def add(check, value, passed, rule):
        checks.append({"check": check, "value": value, "passed": passed, "rule": rule})

    add("ROIC above cost of capital",
        "–" if roic.empty else f"{(roic > discount_rate).sum()} of {len(roic)} yrs",
        None if roic.empty else bool((roic > discount_rate).all()),
        f"Every year above the discount rate ({discount_rate:.1%}): growth creates value")
    avg = float(roic.iloc[-3:].mean()) if len(roic) else None
    add("Average ROIC (last 3 yrs)", "–" if avg is None else f"{avg:.0%}",
        None if avg is None else avg >= MUNGER_GREAT_ROIC, f"≥ {MUNGER_GREAT_ROIC:.0%}: a great business")
    steady = None
    if len(roic) >= 2 and roic.max() > 0:
        steady = float(roic.min() / roic.max())
    add("Steady ROIC", "–" if steady is None else f"lowest {roic.min():.0%}, highest {roic.max():.0%}",
        None if steady is None else steady >= MUNGER_STABLE,
        f"Lowest year ≥ {MUNGER_STABLE:.0%} of the highest: a lasting advantage")
    hist = stock.get("history")
    gm = hist["gross_margin"].dropna() if hist is not None and "gross_margin" in hist \
        else pd.Series(dtype=float)
    if len(gm):
        change = gm.iloc[-1] - gm.iloc[0]
        add("Pricing power", f"gross margin {gm.iloc[-1]:.0%} ({change * 100:+.1f} pts)",
            bool(gm.iloc[-1] >= MUNGER_MIN_GROSS_MARGIN and change > -0.03),
            f"Gross margin ≥ {MUNGER_MIN_GROSS_MARGIN:.0%} and not more than 3 pts lower")
    else:
        add("Pricing power", "–", None,
            f"Gross margin ≥ {MUNGER_MIN_GROSS_MARGIN:.0%} and not more than 3 pts lower")
    return checks


def compute(stock: dict, discount_rate: float = MUNGER_DEFAULTS["discount_rate"],
            terminal_growth: float = DCF_DEFAULTS["terminal_growth"],
            years: int = DCF_DEFAULTS["years"],
            high_growth_years: int = DCF_DEFAULTS["high_growth_years"],
            growth: float | None = None) -> Valuation:
    """Value-driver valuation on the average NOPAT and ROIC of the last 3 years.
    ``growth=None`` uses historical NOPAT growth, else revenue growth."""
    v = Valuation(applicable=False, price=stock.get("price"), currency=stock.get("currency"))
    table = roic_table(stock)
    v.checks = munger_checks(stock, table, discount_rate)
    v.details = {"table": table, "discount_rate": discount_rate}
    if is_financial(stock):
        v.checks = blank_checks(v.checks)
        v.reason = ("Invested capital means little for banks and insurers (debt is their raw "
                    "material). Look at return on equity instead.")
        return v
    recent = table.dropna(subset=["roic"]).iloc[-3:]
    if recent.empty:
        v.reason = "Yahoo has no operating income or equity figures to compute ROIC."
        return v
    if discount_rate <= terminal_growth:
        v.reason = "The discount rate must be higher than the terminal growth rate."
        return v
    nopat, roic = float(recent["nopat"].mean()), float(recent["roic"].mean())
    if nopat <= 0 or roic <= 0:
        v.reason = "Operating profit after tax is negative on average, so there is no return to value."
        return v
    shares = _num(stock.get("shares"))
    if not shares:
        v.reason = "Number of shares outstanding is unknown."
        return v
    auto, source = growth_from(("operating profit", table["nopat"]), ("revenue", stock.get("revenue")),
                               cap=DCF_GROWTH_CAP, fallback=DCF_FALLBACK_GROWTH)
    g = auto if growth is None else growth
    net_cash = (_num(stock.get("total_cash")) or 0.0) - (_num(stock.get("total_debt")) or 0.0)
    per_share, flows, pv_terminal = value_driver_per_share(
        nopat, roic, g, discount_rate, terminal_growth, years, high_growth_years, net_cash, shares)
    v.applicable = True
    v.details.update({
        "nopat": nopat, "roic": roic, "growth": g, "reinvestment": min(g / roic, 1.0),
        "growth_source": source if growth is None else "your input", "spread": roic - discount_rate,
        "net_cash": net_cash, "shares": shares, "flows": flows, "pv_terminal": pv_terminal,
        "statement_currency": stock.get("financial_currency"),
    })
    set_cash_flow_verdict(v, per_share, stock, DCF_MARGIN)
    if roic < discount_rate and v.applicable and not v.reason:
        v.reason = ("ROIC is below the discount rate, so every bit reinvested for growth "
                    "destroys value. Munger would pass.")
    return v


METHOD = Method(
    "munger", "Return on capital (Munger)", "Charlie Munger",
    "A great business earns a high return on the capital it uses; value comes from how "
    "little it must reinvest to grow.",
    "Charlie Munger: *\"Over the long term, it's hard for a stock to earn a much better return "
    "than the business which underlies it earns. If the business earns 6% on capital over "
    "40 years and you hold it for that 40 years, you're not going to make much different "
    "than a 6% return.\"* He pushed Buffett from cheap, mediocre businesses towards "
    "wonderful businesses at fair prices.\n\n"
    "1. **ROIC** = NOPAT / invested capital. NOPAT is operating profit (EBIT) after tax; "
    "invested capital is equity + debt - cash at the fiscal year end.\n"
    "2. **Reinvestment**: to grow profit by g a year, a company has to reinvest g / ROIC "
    "of it. At 30% ROIC, 6% growth costs a fifth of the profit; at 8% ROIC it costs "
    "three quarters.\n"
    "3. **Value driver**: cash to owners = NOPAT × (1 - g / ROIC), projected for 10 years "
    "with growth fading to 2.5% (like the DCF), discounted, plus cash minus debt, per share. "
    "It uses the average NOPAT and ROIC of the last 3 years and assumes the ROIC lasts.\n\n"
    f"**Verdict**: undervalued at least {DCF_MARGIN:.0%} below fair value, overvalued above "
    "it.\n\n"
    "**Checks**: ROIC above the cost of capital every year, at least 15% on average, steady "
    "(a lasting moat), and a high, stable gross margin (pricing power). Brand, culture and "
    "management, the rest of Munger's mental models, need your own judgement. Not "
    "meaningful for banks and insurers.",
    compute,
    best_for=(DIVIDEND_GROWTH, GROWTH),
    why_style="Compounders: quality growers and dividend growers whose high returns fund both.",
)
