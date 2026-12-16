"""
Balance-sheet red flags in the spirit of Steve Eisman: three classic accounting
scores, computed from the last two annual statements Yahoo provides.

- Altman Z-score: risk of financial distress (bankruptcy) within ~2 years.
- Piotroski F-score: 0-9 points for improving profitability, balance sheet and efficiency.
- Beneish M-score: statistical sign that earnings may be manipulated (information only).

Used by stock_metrics.dividend_safety() (Altman and Piotroski are scored there) and
shown as a "Red flags" card for stocks without a dividend safety grade. Pure pandas, no
Streamlit, so it is unit-testable on made-up statements.
"""
from __future__ import annotations

import math

import pandas as pd

ALTMAN_ZONES = {"Z": (2.99, 1.81), "Z''": (2.6, 1.1)}   # (safe at or above, distress below)
PIOTROSKI_STRONG, PIOTROSKI_WEAK = 7, 3                  # strong ≥ 7, weak ≤ 3
BENEISH_THRESHOLD = -1.78                                # above: possible manipulator
FINANCIAL_SECTORS = ("Financial Services",)


def _num(x) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _rows(df: pd.DataFrame | None, *names: str) -> pd.Series:
    """First statement row that exists, newest first, with a tz-naive date index."""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    for n in names:
        if n in df.index:
            s = pd.to_numeric(df.loc[n], errors="coerce").astype(float)
            idx = pd.DatetimeIndex(s.index)
            s.index = idx.tz_localize(None) if idx.tz is not None else idx
            return s.dropna().sort_index(ascending=False)
    return pd.Series(dtype=float)


class _Statements:
    """Values of statement rows at the latest (t=0) and previous (t=1) fiscal year end
    with total assets reported, so every figure comes from the same year."""

    def __init__(self, income, balance, cashflow):
        self.dfs = {"income": income, "balance": balance, "cashflow": cashflow}
        self.dates = list(_rows(balance, "Total Assets").index)

    def get(self, sheet: str, *names: str, t: int = 0) -> float | None:
        if len(self.dates) <= t:
            return None
        s = _rows(self.dfs[sheet], *names)
        return _num(s.get(self.dates[t]))


def _div(a, b):
    return a / b if a is not None and b not in (None, 0) else None


# Statement row names (Yahoo / yfinance).
TA = ("Total Assets",)
CA = ("Current Assets",)
CL = ("Current Liabilities",)
TL = ("Total Liabilities Net Minority Interest", "Total Liabilities")
RE = ("Retained Earnings",)
EQ = ("Stockholders Equity", "Common Stock Equity")
EBIT = ("EBIT", "Operating Income")
REV = ("Total Revenue", "Operating Revenue")
NI = ("Net Income Common Stockholders", "Net Income")
CFO = ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities")
LTD = ("Long Term Debt", "Long Term Debt And Capital Lease Obligation")
SHARES = ("Ordinary Shares Number", "Share Issued")
GP = ("Gross Profit",)
AR = ("Accounts Receivable", "Receivables")
PPE = ("Net PPE",)
DA = ("Depreciation And Amortization", "Depreciation Amortization Depletion")
SGA = ("Selling General And Administration",)


def altman_z(st: _Statements, market_cap: float | None = None) -> dict | None:
    """Altman Z-score. With a market cap (same currency as the statements): the
    original 1968 model. Without one: Z'' (book equity, no sales term), which also suits
    non-manufacturers. Returns {"score", "model", "zone", "safe", "distress"} or None."""
    ta, ca, cl = st.get("balance", *TA), st.get("balance", *CA), st.get("balance", *CL)
    tl, re_ = st.get("balance", *TL), st.get("balance", *RE)
    ebit = st.get("income", *EBIT)
    if not ta or ta <= 0 or None in (ca, cl, tl, re_, ebit) or not tl:
        return None
    x1, x2, x3 = (ca - cl) / ta, re_ / ta, ebit / ta
    rev = st.get("income", *REV)
    if market_cap and rev is not None:
        model = "Z"
        score = 1.2 * x1 + 1.4 * x2 + 3.3 * x3 + 0.6 * market_cap / tl + 1.0 * rev / ta
    else:
        eq = st.get("balance", *EQ)
        if eq is None:
            return None
        model = "Z''"
        score = 6.56 * x1 + 3.26 * x2 + 6.72 * x3 + 1.05 * eq / tl
    safe, distress = ALTMAN_ZONES[model]
    zone = "safe" if score >= safe else "distress" if score < distress else "grey"
    return {"score": score, "model": model, "zone": zone, "safe": safe, "distress": distress}


def piotroski_f(st: _Statements) -> dict | None:
    """Piotroski F-score: one point per passed test, over the tests with data (at least 6
    of 9). Returns {"score", "max", "tests": [{"test", "passed"}]} or None."""
    g = st.get
    tests = []

    def add(name, passed):
        if passed is not None:
            tests.append({"test": name, "passed": bool(passed)})

    ta0, ta1 = g("balance", *TA), g("balance", *TA, t=1)
    ni0, ni1 = g("income", *NI), g("income", *NI, t=1)
    cfo = g("cashflow", *CFO)
    roa0, roa1 = _div(ni0, ta0), _div(ni1, ta1)
    add("Profitable (ROA > 0)", None if roa0 is None else roa0 > 0)
    add("Positive operating cash flow", None if cfo is None else cfo > 0)
    add("ROA improved", None if roa0 is None or roa1 is None else roa0 > roa1)
    add("Cash flow above profit (quality of earnings)",
        None if cfo is None or ni0 is None else cfo > ni0)
    lev0 = _div(g("balance", *LTD) or 0.0, ta0) if ta0 else None
    lev1 = _div(g("balance", *LTD, t=1) or 0.0, ta1) if ta1 else None
    add("Less long-term debt (vs assets)", None if lev0 is None or lev1 is None else lev0 <= lev1)
    cr0 = _div(g("balance", *CA), g("balance", *CL))
    cr1 = _div(g("balance", *CA, t=1), g("balance", *CL, t=1))
    add("Current ratio improved", None if cr0 is None or cr1 is None else cr0 > cr1)
    sh0, sh1 = g("balance", *SHARES), g("balance", *SHARES, t=1)
    add("No new shares issued", None if sh0 is None or sh1 is None else sh0 <= sh1 * 1.005)
    rev0, rev1 = g("income", *REV), g("income", *REV, t=1)
    gm0, gm1 = _div(g("income", *GP), rev0), _div(g("income", *GP, t=1), rev1)
    add("Gross margin improved", None if gm0 is None or gm1 is None else gm0 > gm1)
    at0, at1 = _div(rev0, ta0), _div(rev1, ta1)
    add("Asset turnover improved", None if at0 is None or at1 is None else at0 > at1)
    if len(tests) < 6:
        return None
    return {"score": sum(t["passed"] for t in tests), "max": len(tests), "tests": tests}


def beneish_m(st: _Statements) -> dict | None:
    """Beneish 8-variable M-score. SG&A and depreciation indices count as neutral (1)
    when Yahoo lacks those rows. Returns {"score", "flag", "threshold"} or None."""
    g = st.get
    v = {}
    for key, sheet, names in (("ar", "balance", AR), ("rev", "income", REV), ("gp", "income", GP),
                              ("ca", "balance", CA), ("ppe", "balance", PPE), ("ta", "balance", TA),
                              ("tl", "balance", TL), ("ni", "income", NI), ("cfo", "cashflow", CFO)):
        v[key] = (g(sheet, *names), g(sheet, *names, t=1))
    if any(now is None for now, _ in v.values()) or \
            any(v[k][1] is None for k in ("ar", "rev", "gp", "ca", "ppe", "ta", "tl")):
        return None                       # NI and CFO are only needed for this year
    (ar0, ar1), (rev0, rev1), (gp0, gp1) = v["ar"], v["rev"], v["gp"]
    (ca0, ca1), (ppe0, ppe1), (ta0, ta1), (tl0, tl1) = v["ca"], v["ppe"], v["ta"], v["tl"]
    if min(rev0, rev1, ta0, ta1, gp0) <= 0 or ar1 <= 0:
        return None
    dsri = (ar0 / rev0) / (ar1 / rev1)
    gmi = (gp1 / rev1) / (gp0 / rev0)
    aq0, aq1 = 1 - (ca0 + ppe0) / ta0, 1 - (ca1 + ppe1) / ta1
    aqi = aq0 / aq1 if aq1 > 0 else 1.0
    sgi = rev0 / rev1
    da0, da1 = g("cashflow", *DA), g("cashflow", *DA, t=1)
    depi = ((da1 / (da1 + ppe1)) / (da0 / (da0 + ppe0))) if da0 and da1 else 1.0
    sga0, sga1 = g("income", *SGA), g("income", *SGA, t=1)
    sgai = ((sga0 / rev0) / (sga1 / rev1)) if sga0 and sga1 else 1.0
    lvgi = (tl0 / ta0) / (tl1 / ta1) if tl1 else 1.0
    tata = (v["ni"][0] - v["cfo"][0]) / ta0
    score = (-4.84 + 0.92 * dsri + 0.528 * gmi + 0.404 * aqi + 0.892 * sgi + 0.115 * depi
             - 0.172 * sgai + 4.679 * tata - 0.327 * lvgi)
    return {"score": score, "flag": score > BENEISH_THRESHOLD, "threshold": BENEISH_THRESHOLD}


def red_flags(income: pd.DataFrame | None, balance: pd.DataFrame | None,
              cashflow: pd.DataFrame | None, market_cap: float | None = None,
              sector: str | None = None) -> dict:
    """All three scores. ``market_cap`` in the statement currency (None for ADRs).
    Altman is skipped for banks and insurers, where it means little.
    Returns {"altman", "piotroski", "beneish", "financial"}; a score is None without data."""
    st = _Statements(income, balance, cashflow)
    financial = (sector or "") in FINANCIAL_SECTORS
    return {
        "altman": None if financial else altman_z(st, market_cap),
        "piotroski": piotroski_f(st),
        "beneish": beneish_m(st),
        "financial": financial,
    }


def piotroski_9(p: dict) -> float:
    """F-score scaled to 9 tests, for when Yahoo lacks data for some of them."""
    return p["score"] * 9 / p["max"]


def summary(flags: dict | None) -> list[dict]:
    """Display rows for the red-flags card: [{"check", "value", "flag", "rule"}],
    where ``flag`` is True for a red flag, False for fine, None for no data."""
    flags = flags or {}
    rows = []
    a = flags.get("altman")
    if flags.get("financial"):
        rows.append({"check": "Altman Z-score", "value": "– (bank / insurer)", "flag": None,
                     "rule": "Not meaningful for banks and insurers"})
    else:
        rows.append({"check": "Altman Z-score",
                     "value": "–" if a is None else f"{a['score']:.2f} ({a['zone']}, {a['model']})",
                     "flag": None if a is None else a["zone"] == "distress",
                     "rule": "Distress risk. Safe ≥ 2.99, distress < 1.81 (Z''-model: 2.6 / 1.1)"})
    p = flags.get("piotroski")
    rows.append({"check": "Piotroski F-score",
                 "value": "–" if p is None else f"{p['score']} of {p['max']}",
                 "flag": None if p is None else piotroski_9(p) <= PIOTROSKI_WEAK,
                 "rule": f"Financial strength trend. Strong ≥ {PIOTROSKI_STRONG}/9, weak ≤ {PIOTROSKI_WEAK}/9"})
    b = flags.get("beneish")
    rows.append({"check": "Beneish M-score",
                 "value": "–" if b is None else f"{b['score']:.2f}",
                 "flag": None if b is None else b["flag"],
                 "rule": f"Earnings manipulation risk above {BENEISH_THRESHOLD} (information only)"})
    return rows
