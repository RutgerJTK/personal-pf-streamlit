"""
Warren Buffett: owner earnings (the cash an owner could take out each year while
keeping the business as strong as it is), valued with the DCF engine, plus quality
checks that hint at a durable competitive advantage (a moat).

The page side (sliders, chart, checks) is views/analysis/buffett_strategy.py.
"""
from __future__ import annotations

import pandas as pd

from stock_metrics import _num
from valuations.base import (DIVIDEND_GROWTH, Method, Valuation, aligned, blank_checks,
                             clean_series, growth_from, is_financial, set_cash_flow_verdict)
from valuations.dcf import (DCF_DEFAULTS, DCF_FALLBACK_GROWTH, DCF_GROWTH_CAP, DCF_MARGIN,
                            dcf_per_share)

BUFFETT_DEFAULTS = dict(discount_rate=DCF_DEFAULTS["discount_rate"], maintenance_share=1.0)
BUFFETT_HURDLE = 0.10      # owner-earnings yield he'd like: ~10% of the price
BUFFETT_MIN_ROE = 0.15
BUFFETT_MIN_GROSS_MARGIN = 0.40
BUFFETT_DEBT_YEARS = 4     # debt repayable from this many years of net income
BUFFETT_MAX_CAPEX_SHARE = 0.50   # capex as a share of net income


def owner_earnings(stock: dict, maintenance_share: float = 1.0) -> pd.DataFrame:
    """Yearly owner earnings = net income + depreciation & amortisation
    - maintenance capex + change in working capital (cash-flow sign, so money tied
    up in working capital lowers it). Maintenance capex = ``maintenance_share`` of all
    capex: 1.0 treats all capex as needed to stand still (conservative).
    Columns: net_income, depreciation, capex (positive), wc_change, owner_earnings."""
    df = aligned(stock.get("net_income"), stock.get("depreciation"), stock.get("capex"))
    if df.empty:
        return pd.DataFrame(columns=["net_income", "depreciation", "capex", "wc_change",
                                     "owner_earnings"], dtype=float)
    df.columns = ["net_income", "depreciation", "capex"]
    df["capex"] = df["capex"].abs()
    wc = clean_series(stock.get("wc_change"))
    df["wc_change"] = wc.reindex(df.index).fillna(0.0)
    df["owner_earnings"] = (df["net_income"] + df["depreciation"]
                            - maintenance_share * df["capex"] + df["wc_change"])
    return df


def buffett_checks(stock: dict, oe: pd.DataFrame) -> list[dict]:
    """Quality checks in the spirit of Buffett's letters, from the years Yahoo has.
    Each: {"check", "value", "passed", "rule"}."""
    hist = stock.get("history")
    cur = stock.get("current") or {}
    checks = []

    def add(check, value, passed, rule):
        checks.append({"check": check, "value": value, "passed": passed, "rule": rule})

    roe = hist["roe"].dropna() if hist is not None and "roe" in hist else pd.Series(dtype=float)
    add("Return on equity", "–" if roe.empty else f"lowest {roe.min():.0%}, avg {roe.mean():.0%}",
        None if roe.empty else bool(roe.min() >= BUFFETT_MIN_ROE),
        f"≥ {BUFFETT_MIN_ROE:.0%} every year (without much debt)")
    gm = _num(cur.get("gross_margin"))
    add("Gross margin", "–" if gm is None else f"{gm:.0%}",
        None if gm is None else gm >= BUFFETT_MIN_GROSS_MARGIN,
        f"≥ {BUFFETT_MIN_GROSS_MARGIN:.0%}: pricing power, a sign of a moat")
    ni = clean_series(stock.get("net_income"))
    debt = _num(stock.get("total_debt"))
    avg_ni = float(ni.iloc[-3:].mean()) if len(ni) else None
    if debt is not None and avg_ni and avg_ni > 0:
        yrs = debt / avg_ni
        add("Debt", f"{yrs:.1f} yrs of earnings", yrs <= BUFFETT_DEBT_YEARS,
            f"Total debt repayable from ≤ {BUFFETT_DEBT_YEARS} years of net income")
    else:
        add("Debt", "–", None, f"Total debt repayable from ≤ {BUFFETT_DEBT_YEARS} years of net income")
    if not oe.empty and (oe["net_income"] > 0).all():
        share = float(oe["capex"].sum() / oe["net_income"].sum())
        add("Capital spending", f"{share:.0%} of net income", share <= BUFFETT_MAX_CAPEX_SHARE,
            f"Capex ≤ {BUFFETT_MAX_CAPEX_SHARE:.0%} of net income: the business doesn't eat its profit")
    else:
        add("Capital spending", "–", None,
            f"Capex ≤ {BUFFETT_MAX_CAPEX_SHARE:.0%} of net income: the business doesn't eat its profit")
    if len(ni) >= 2 and ni.iloc[0] > 0:
        change = ni.iloc[-1] / ni.iloc[0] - 1
        add("Earnings trend", f"{change:+.0%} ({ni.index[0].year}→{ni.index[-1].year})",
            change > 0, "Net income higher than at the start")
    else:
        add("Earnings trend", "–", None, "Net income higher than at the start")
    return checks


def compute(stock: dict, discount_rate: float = BUFFETT_DEFAULTS["discount_rate"],
            maintenance_share: float = BUFFETT_DEFAULTS["maintenance_share"],
            terminal_growth: float = DCF_DEFAULTS["terminal_growth"],
            years: int = DCF_DEFAULTS["years"],
            high_growth_years: int = DCF_DEFAULTS["high_growth_years"],
            growth: float | None = None) -> Valuation:
    """Owner earnings (average of the last 3 years) projected and discounted like the
    DCF. ``growth=None`` uses historical owner-earnings, net income or revenue growth."""
    v = Valuation(applicable=False, price=stock.get("price"), currency=stock.get("currency"))
    oe = owner_earnings(stock, maintenance_share)
    v.checks = buffett_checks(stock, oe)
    v.details = {"table": oe, "maintenance_share": maintenance_share}
    if is_financial(stock):
        v.checks = blank_checks(v.checks)
        v.reason = ("Owner earnings need capex and working capital, which mean little for banks "
                    "and insurers. Buffett values those on book value and return on equity.")
        return v
    if oe.empty:
        v.reason = "Yahoo has no depreciation or capex figures for this company."
        return v
    if discount_rate <= terminal_growth:
        v.reason = "The discount rate must be higher than the terminal growth rate."
        return v
    base = float(oe["owner_earnings"].iloc[-3:].mean())
    if base <= 0:
        v.reason = ("Owner earnings over the last years are negative on average: the business "
                    "spends more than it earns to keep going.")
        return v
    shares = _num(stock.get("shares"))
    if not shares:
        v.reason = "Number of shares outstanding is unknown."
        return v
    auto, source = growth_from(("owner earnings", oe["owner_earnings"]),
                               ("net income", stock.get("net_income")),
                               ("revenue", stock.get("revenue")),
                               cap=DCF_GROWTH_CAP, fallback=DCF_FALLBACK_GROWTH)
    g = auto if growth is None else growth
    net_cash = (_num(stock.get("total_cash")) or 0.0) - (_num(stock.get("total_debt")) or 0.0)
    per_share, flows, pv_terminal = dcf_per_share(base, g, discount_rate, terminal_growth, years,
                                                  high_growth_years, net_cash, shares)
    v.applicable = True
    scale = stock.get("price_scale") or 1.0
    mcap = v.price * scale * shares if v.price and stock.get("same_currency", True) else None
    v.details.update({
        "base": base, "base_years": len(oe.iloc[-3:]), "growth": g,
        "growth_source": source if growth is None else "your input",
        "discount_rate": discount_rate, "terminal_growth": terminal_growth, "years": years,
        "net_cash": net_cash, "shares": shares, "flows": flows, "pv_terminal": pv_terminal,
        "oe_per_share": base / shares, "oe_yield": base / mcap if mcap else None,
        "statement_currency": stock.get("financial_currency"),
    })
    set_cash_flow_verdict(v, per_share, stock, DCF_MARGIN)
    return v


METHOD = Method(
    "buffett", "Owner earnings (Buffett)", "Warren Buffett",
    "What the cash an owner could take out each year, without weakening the business, is "
    "worth today.",
    "Warren Buffett introduced **owner earnings** in his 1986 letter to Berkshire Hathaway "
    "shareholders: the cash a business really makes for its owners, which reported profit "
    "and free cash flow both miss in their own way.\n\n"
    "1. **Owner earnings** = net income + depreciation & amortisation - the capex needed "
    "to keep the business as strong as it is (maintenance capex) - extra money tied up in "
    "working capital.\n"
    "2. **Maintenance capex**: companies don't report it. By default all capex counts "
    "(conservative). The slider lowers that share for companies that spend a lot on "
    "growth, such as new stores or factories.\n"
    "3. **Value**: the average owner earnings of the last 3 years, projected and "
    "discounted exactly like the DCF tab (growth from owner-earnings, net income or "
    "revenue history, capped at 0-15%, fading to 2.5%).\n"
    "4. **Owner-earnings yield** = owner earnings / market cap. Buffett liked to pay a price "
    f"that gave him about {BUFFETT_HURDLE:.0%} a year from the start.\n\n"
    f"**Verdict**: undervalued at least {DCF_MARGIN:.0%} below fair value, overvalued above "
    "it.\n\n"
    "**Quality checks**: Buffett only buys businesses with a durable advantage (a moat). "
    "The checks look for its footprints: a high return on equity every year, a high gross "
    "margin (pricing power), little debt, low capital needs and rising earnings. The "
    "moat itself (brand, network, cost advantage) and management quality need your own "
    "judgement. Not meaningful for banks and insurers.",
    compute,
    best_for=(DIVIDEND_GROWTH,),
    why_style="Durable, cash-generative quality companies that can raise their payout for decades.",
)
