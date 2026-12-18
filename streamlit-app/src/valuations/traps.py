"""
Value-trap warnings: signs that a stock may be cheap for a good reason. They look
forward (analyst estimates, recent quarters, short sellers) or at fragility (peak
margins, an uncovered dividend, the red-flag scores), which the mostly backward-looking
valuation methods miss. A quality company in a temporary dip should trigger none.

Shown as a column and a details table in the Overview tab (views/analysis/overview.py).
"""
from __future__ import annotations

import red_flags as rf
from stock_metrics import _num
from valuations.base import clean_series

TRAP_FORWARD_DROP = 0.05       # forward EPS at least 5% below trailing EPS
TRAP_PEAK_MARGIN = 1.30        # operating margin 30%+ above its multi-year average
TRAP_REVENUE_DROP = -0.05      # revenue down 5%+ year on year
TRAP_PAYOUT = 1.0              # paying out more than earned
TRAP_SHORT_FLOAT = 0.10        # 10%+ of the free float sold short


def value_trap_warnings(stock: dict) -> list[dict]:
    """Each: {"warning", "value", "triggered" (True / False / None without data), "rule"}."""
    cur = stock.get("current") or {}
    hist = stock.get("history")
    out = []

    def add(warning, value, triggered, rule):
        out.append({"warning": warning, "value": value,
                    "triggered": None if triggered is None else bool(triggered), "rule": rule})

    # 1. Analysts expect lower earnings: forward P/E above trailing P/E.
    pe_t, pe_f = _num(cur.get("pe_trailing")), _num(cur.get("pe_forward"))
    if pe_t and pe_f and pe_t > 0 and pe_f > 0:
        change = pe_t / pe_f - 1                   # = forward EPS / trailing EPS - 1
        add("Earnings expected to fall", f"{change:+.0%} next 12 months",
            change <= -TRAP_FORWARD_DROP,
            f"Analysts expect earnings per share {TRAP_FORWARD_DROP:.0%}+ lower (forward P/E "
            "above trailing P/E)")
    else:
        add("Earnings expected to fall", "–", None, "Analysts expect lower earnings per share")

    # 2. Peak margins: a cyclical at the top looks cheap on every backward-looking method.
    om = _num(cur.get("operating_margin"))
    past = hist["operating_margin"].dropna() if hist is not None and "operating_margin" in hist \
        else None
    if om is not None and past is not None and len(past) >= 3 and past.mean() > 0:
        ratio = om / past.mean()
        add("Peak margins", f"{om:.0%} now vs {past.mean():.0%} avg", ratio >= TRAP_PEAK_MARGIN,
            f"Operating margin {TRAP_PEAK_MARGIN - 1:.0%}+ above its {len(past)}-year average "
            "(typical for cyclicals at the top)")
    else:
        add("Peak margins", "–", None, "Operating margin far above its multi-year average")

    # 3. Shrinking business: latest quarter year on year, else the last two fiscal years.
    rg = _num(stock.get("revenue_growth_q"))
    if rg is not None:
        add("Revenue shrinking", f"{rg:+.0%} (last quarter, y/y)", rg <= TRAP_REVENUE_DROP,
            f"Revenue down {abs(TRAP_REVENUE_DROP):.0%}+ year on year")
    else:
        rev = clean_series(stock.get("revenue"))
        if len(rev) >= 2 and rev.iloc[-2] > 0:
            change = rev.iloc[-1] / rev.iloc[-2] - 1
            add("Revenue shrinking", f"{change:+.0%} (last fiscal year)", change <= TRAP_REVENUE_DROP,
                f"Revenue down {abs(TRAP_REVENUE_DROP):.0%}+ year on year")
        else:
            add("Revenue shrinking", "–", None, f"Revenue down {abs(TRAP_REVENUE_DROP):.0%}+ year on year")

    # 4. Dividend not covered by profit or free cash flow: a cut is likely (the Weiss trap).
    if cur.get("dividend_per_share"):
        pr, fp = _num(cur.get("payout_ratio")), _num(cur.get("fcf_payout"))
        worst = max([x for x in (pr, fp) if x is not None], default=None)
        add("Dividend not covered", "–" if worst is None else f"payout {worst:.0%}",
            None if worst is None else worst > TRAP_PAYOUT,
            "Payout or FCF payout above 100%: a dividend cut is likely")
    else:
        add("Dividend not covered", "no dividend", None,
            "Payout or FCF payout above 100%: a dividend cut is likely")

    # 5. Short sellers betting against it.
    sf = _num(stock.get("short_float"))
    add("High short interest", "–" if sf is None else f"{sf:.1%} of float",
        None if sf is None else sf >= TRAP_SHORT_FLOAT,
        f"{TRAP_SHORT_FLOAT:.0%}+ of the free float sold short (Yahoo has this mainly for "
        "US stocks)")

    # 6. The accounting red flags (Altman Z, Piotroski F, Beneish M).
    for row in rf.summary(stock.get("red_flags")):
        add(row["check"], row["value"], row["flag"], row["rule"].replace(" (information only)", ""))
    return out


def count(warnings: list[dict]) -> tuple[int, int]:
    """(warnings triggered, warnings with data)."""
    known = [w for w in warnings if w["triggered"] is not None]
    return sum(bool(w["triggered"]) for w in known), len(known)
