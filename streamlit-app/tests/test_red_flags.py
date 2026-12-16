"""
Tests for red_flags.py (Altman Z, Piotroski F, Beneish M) and how they feed the
dividend safety grade, on made-up statements shaped like Yahoo's.

Run from the repo root:  pytest streamlit-app/tests
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import red_flags as rf  # noqa: E402
import stock_metrics as sm  # noqa: E402

COLS = [pd.Timestamp("2025-12-31"), pd.Timestamp("2024-12-31")]   # Yahoo: newest first


def _sheet(rows: dict) -> pd.DataFrame:
    """{row name: (this year, last year)} -> statement with one column per year."""
    return pd.DataFrame({c: [v[i] for v in rows.values()] for i, c in enumerate(COLS)},
                        index=list(rows))


def _statements(**changes):
    income = {"Total Revenue": (1000.0, 1000.0), "EBIT": (150.0, 150.0),
              "Net Income": (100.0, 100.0), "Gross Profit": (400.0, 400.0),
              "Selling General And Administration": (200.0, 200.0)}
    balance = {"Total Assets": (1000.0, 1000.0), "Current Assets": (400.0, 400.0),
               "Current Liabilities": (200.0, 200.0),
               "Total Liabilities Net Minority Interest": (500.0, 500.0),
               "Retained Earnings": (300.0, 300.0), "Stockholders Equity": (500.0, 500.0),
               "Long Term Debt": (200.0, 200.0), "Ordinary Shares Number": (100.0, 100.0),
               "Accounts Receivable": (100.0, 100.0), "Net PPE": (300.0, 300.0)}
    cashflow = {"Operating Cash Flow": (100.0, 100.0),
                "Depreciation And Amortization": (50.0, 50.0)}
    for sheet in (income, balance, cashflow):
        for k in list(sheet):
            if k in changes:
                sheet[k] = changes[k]
    return _sheet(income), _sheet(balance), _sheet(cashflow)


def test_altman_original_model():
    flags = rf.red_flags(*_statements(), market_cap=1000.0)
    a = flags["altman"]
    # 1.2*0.2 + 1.4*0.3 + 3.3*0.15 + 0.6*1000/500 + 1.0*1000/1000 = 3.355
    assert a["model"] == "Z"
    assert a["score"] == pytest.approx(3.355)
    assert a["zone"] == "safe"


def test_altman_without_market_cap_uses_z_double_prime():
    a = rf.red_flags(*_statements())["altman"]
    # 6.56*0.2 + 3.26*0.3 + 6.72*0.15 + 1.05*500/500 = 4.348
    assert a["model"] == "Z''"
    assert a["score"] == pytest.approx(4.348)


def test_altman_distress_and_skipped_for_banks():
    weak = rf.red_flags(*_statements(**{"EBIT": (-100.0, 0.0), "Retained Earnings": (-400.0, 0.0),
                                        "Current Assets": (100.0, 100.0)}), market_cap=100.0)
    assert weak["altman"]["zone"] == "distress"
    bank = rf.red_flags(*_statements(), market_cap=1000.0, sector="Financial Services")
    assert bank["altman"] is None and bank["financial"]


def test_piotroski_counts_improvements():
    flat = rf.red_flags(*_statements())["piotroski"]
    # Flat year: profitable, CFO > 0, less-or-equal debt, no new shares pass; the
    # "improved" tests and CFO > profit (equal) fail.
    assert (flat["score"], flat["max"]) == (4, 9)
    better = rf.red_flags(*_statements(**{
        "Net Income": (120.0, 100.0), "Operating Cash Flow": (150.0, 100.0),
        "Current Assets": (450.0, 400.0), "Gross Profit": (450.0, 400.0),
        "Total Revenue": (1100.0, 1000.0)}))["piotroski"]
    assert better["score"] == 9


def test_beneish_neutral_company():
    b = rf.red_flags(*_statements())["beneish"]
    # All indices 1, accruals (100 - 100) / 1000 = 0
    assert b["score"] == pytest.approx(-4.84 + 0.92 + 0.528 + 0.404 + 0.892 + 0.115 - 0.172 - 0.327)
    assert not b["flag"]
    shady = rf.red_flags(*_statements(**{"Operating Cash Flow": (-200.0, 100.0),
                                         "Accounts Receivable": (250.0, 100.0)}))["beneish"]
    assert shady["flag"]


def test_missing_data_gives_none():
    flags = rf.red_flags(None, None, None)
    assert flags["altman"] is None and flags["piotroski"] is None and flags["beneish"] is None
    rows = rf.summary(flags)
    assert [r["flag"] for r in rows] == [None, None, None]


def test_red_flags_feed_dividend_safety():
    cur = {"dividend_per_share": 1.0, "payout_ratio": 0.5, "fcf_payout": 0.5,
           "net_debt_ebitda": 1.0}
    without = sm.dividend_safety(cur)
    assert without["score"] == pytest.approx(100.0)
    flags = {"altman": {"score": 1.0, "model": "Z", "zone": "distress", "safe": 2.99,
                        "distress": 1.81},
             "piotroski": {"score": 2, "max": 9, "tests": []}}
    with_flags = sm.dividend_safety(cur, flags=flags)
    assert len(with_flags["checks"]) == 5
    assert with_flags["score"] == pytest.approx(60.0)      # 6 of 10 points
