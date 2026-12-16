"""
Tests for stock_metrics: the pure metric calculations, with made-up statements
shaped like yfinance's (rows = line items, columns = fiscal year ends).

Run from the repo root:  pytest streamlit-app/tests
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stock_metrics as sm  # noqa: E402

Y1, Y2 = pd.Timestamp("2023-12-31"), pd.Timestamp("2024-12-31")


def _stmt(rows: dict) -> pd.DataFrame:
    # yfinance puts the newest year first
    return pd.DataFrame(rows, index=[Y2, Y1]).T


@pytest.fixture
def statements():
    income = _stmt({
        "Total Revenue": [1200.0, 1000.0],
        "Gross Profit": [600.0, 450.0],
        "Operating Income": [300.0, 200.0],
        "EBIT": [300.0, 200.0],
        "EBITDA": [400.0, 280.0],
        "Net Income": [240.0, 150.0],
        "Diluted EPS": [2.4, 1.5],
        "Interest Expense": [30.0, 40.0],
    })
    balance = _stmt({
        "Total Assets": [2000.0, 1800.0],
        "Current Assets": [800.0, 600.0],
        "Current Liabilities": [400.0, 500.0],
        "Inventory": [200.0, 100.0],
        "Stockholders Equity": [1000.0, 900.0],
        "Total Debt": [500.0, 450.0],
        "Cash And Cash Equivalents": [100.0, 50.0],
        "Ordinary Shares Number": [100.0, 100.0],
    })
    cashflow = _stmt({"Cash Dividends Paid": [-120.0, -90.0], "Free Cash Flow": [200.0, 150.0]})
    prices = pd.Series([30.0, 48.0], index=[pd.Timestamp("2023-12-29"), pd.Timestamp("2024-12-31")])
    dividends = pd.Series([0.45, 0.45, 0.6, 0.6],
                          index=pd.to_datetime(["2023-03-01", "2023-09-01", "2024-03-01", "2024-09-01"]))
    return income, balance, cashflow, prices, dividends


def test_history_metrics(statements):
    h = sm.history_metrics(*statements)
    assert list(h.index) == [Y1, Y2]          # oldest first
    r = h.loc[Y2]
    assert r["gross_margin"] == pytest.approx(0.5)
    assert r["operating_margin"] == pytest.approx(0.25)
    assert r["net_margin"] == pytest.approx(0.2)
    assert r["roe"] == pytest.approx(0.24)
    assert r["roa"] == pytest.approx(0.12)
    assert r["current_ratio"] == pytest.approx(2.0)
    assert r["quick_ratio"] == pytest.approx(1.5)
    assert r["debt_equity"] == pytest.approx(0.5)
    assert r["interest_coverage"] == pytest.approx(10.0)
    assert r["payout_ratio"] == pytest.approx(0.5)
    assert r["fcf_payout"] == pytest.approx(0.6)
    assert r["net_debt_ebitda"] == pytest.approx(1.0)
    assert r["pe_trailing"] == pytest.approx(20.0)        # 48 / 2.4
    assert r["earnings_yield"] == pytest.approx(0.05)
    assert r["market_cap"] == pytest.approx(4800.0)
    assert r["pb"] == pytest.approx(4.8)
    assert r["ps"] == pytest.approx(4.0)
    assert r["ev_ebitda"] == pytest.approx((4800 + 500 - 100) / 400)
    assert r["dividend_per_share"] == pytest.approx(1.2)
    assert r["dividend_yield"] == pytest.approx(0.025)
    # 2023: fiscal year ends on a Sunday, price from the Friday before
    assert h.loc[Y1, "pe_trailing"] == pytest.approx(20.0)


def test_history_skips_valuation_when_currencies_differ(statements):
    h = sm.history_metrics(*statements, price_in_statement_ccy=False)
    assert h["pe_trailing"].isna().all()
    assert h["market_cap"].isna().all()
    assert h.loc[Y2, "roe"] == pytest.approx(0.24)        # non-price metrics still there


def test_history_pence_quotes(statements):
    income, balance, cashflow, prices, dividends = statements
    h = sm.history_metrics(income, balance, cashflow, prices * 100, dividends * 100, scale=0.01)
    assert h.loc[Y2, "pe_trailing"] == pytest.approx(20.0)
    assert h.loc[Y2, "dividend_yield"] == pytest.approx(0.025)


def test_history_empty_inputs():
    h = sm.history_metrics(None, None, None, None, None)
    assert h.empty


def test_negative_earnings_have_no_pe(statements):
    income, balance, cashflow, prices, dividends = statements
    income.loc["Net Income"] = [-100.0, -100.0]
    h = sm.history_metrics(income, balance, cashflow, prices, dividends)
    assert h["pe_trailing"].isna().all()
    assert h.loc[Y2, "earnings_yield"] < 0


def test_dividend_growth_years():
    today = pd.Timestamp("2025-06-01")
    yearly = {2018: 1.0, 2019: 0.9, 2020: 1.0, 2021: 1.1, 2022: 1.2, 2023: 1.3, 2024: 1.4, 2025: 0.1}
    s = pd.Series(list(yearly.values()), index=pd.to_datetime([f"{y}-06-01" for y in yearly]))
    assert sm.dividend_growth_years(s, today) == 5      # 2020..2024, 2025 is incomplete
    assert sm.dividend_growth_years(pd.Series(dtype=float), today) is None
    gap = pd.Series([1.0, 2.0], index=pd.to_datetime(["2022-06-01", "2024-06-01"]))
    assert sm.dividend_growth_years(gap, today) == 0    # 2023 paid nothing: restart is no growth


def test_current_metrics_prefers_info_and_fills_gaps(statements):
    h = sm.history_metrics(*statements)
    info = {"currentPrice": 50.0, "trailingPE": 25.0, "debtToEquity": 150.0,
            "dividendRate": 1.0, "fiftyTwoWeekHigh": 62.5, "sharesOutstanding": 100,
            "returnOnEquity": "Infinity"}
    cur = sm.current_metrics(info, h, statements[4], today=pd.Timestamp("2025-01-15"))
    assert cur["pe_trailing"] == 25.0
    assert cur["earnings_yield"] == pytest.approx(0.04)
    assert cur["debt_equity"] == pytest.approx(1.5)       # Yahoo's % -> ratio
    assert cur["dividend_per_share"] == pytest.approx(1.2)  # summed payments, not dividendRate
    assert cur["dividend_yield"] == pytest.approx(0.024)
    assert cur["from_high"] == pytest.approx(-0.2)
    assert cur["market_cap"] == pytest.approx(5000.0)
    assert cur["interest_coverage"] == pytest.approx(10.0)  # from history
    assert cur["roe"] == pytest.approx(0.24)                # 'Infinity' ignored, history used
    assert cur["dividend_growth_years"] == 1


def test_format_value():
    assert sm.format_value("roe", 0.1234) == "12.3%"
    assert sm.format_value("market_cap", 2.95e12, "USD") == "2.95T USD"
    assert sm.format_value("pe_trailing", None) == "–"
    assert sm.format_value("dividend_growth_years", 12.0) == "12"


def test_every_metric_has_group_and_help():
    keys = [m.key for m in sm.METRICS]
    assert len(keys) == len(set(keys))
    for m in sm.METRICS:
        assert m.group in sm.GROUPS and len(m.help) > 20


def test_pe_without_eps_row(statements):
    """Yahoo often leaves the annual EPS row empty: P/E must still work."""
    income, balance, cashflow, prices, dividends = statements
    income = income.drop(index="Diluted EPS")
    h = sm.history_metrics(income, balance, cashflow, prices, dividends)
    assert h.loc[Y2, "pe_trailing"] == pytest.approx(20.0)   # 4800 / 240
    assert h.loc[Y2, "earnings_yield"] == pytest.approx(0.05)


def _quarterly(dates, amount=0.25):
    return pd.Series(amount, index=pd.to_datetime(dates))


def test_ttm_drops_extra_payment_from_shifted_date():
    # Quarterly payer; the Jan 2025 payment slipped to Dec 2024, so the window
    # Jan 2024 - Dec 2024 holds 5 payments.
    d = _quarterly(["2021-01-10", "2021-04-10", "2021-07-10", "2021-10-10",
                    "2022-01-10", "2022-04-10", "2022-07-10", "2022-10-10",
                    "2023-01-10", "2023-04-10", "2023-07-10", "2023-10-10",
                    "2024-01-10", "2024-04-10", "2024-07-10", "2024-10-10", "2024-12-28"])
    assert sm.payments_per_year(d, pd.Timestamp("2024-12-31")) == 4
    assert sm._ttm_dividends(d, pd.Timestamp("2024-12-31")) == pytest.approx(1.0)


def test_dividend_months():
    d = _quarterly(["2022-02-10", "2022-05-10", "2022-08-10", "2022-11-10",
                    "2023-02-10", "2023-05-10", "2023-08-10", "2023-11-10",
                    "2024-02-10", "2024-05-10", "2024-08-10", "2024-12-01"])
    m = sm.dividend_months(d, today=pd.Timestamp("2025-03-01"))
    assert m[1] == 1.0 and m[4] == 1.0 and m[7] == 1.0     # Feb, May, Aug every year
    assert m[10] == pytest.approx(2 / 3) and m[11] == pytest.approx(1 / 3)
    assert m[0] == 0.0
    assert sm.dividend_months(pd.Series(dtype=float)) is None


def test_dividend_safety():
    cur = {"dividend_per_share": 1.0, "payout_ratio": 0.5, "fcf_payout": 0.7,
           "net_debt_ebitda": 4.0, "dividend_growth_years": 12}
    ni = pd.Series([100.0, 110.0, 120.0], index=pd.to_datetime(["2022-12-31", "2023-12-31", "2024-12-31"]))
    s = sm.dividend_safety(cur, ni)
    assert [c["points"] for c in s["checks"]] == [2, 1, 0, 2, 2]
    assert s["score"] == pytest.approx(70.0) and s["grade"] == "B"
    assert sm.format_value("dividend_safety", s["score"]) == "B (70)"
    assert sm.dividend_safety({"dividend_per_share": 0.0}) is None
    thin = sm.dividend_safety({"dividend_per_share": 1.0, "payout_ratio": 0.5})
    assert thin["score"] is None


def test_eps_history_from_net_income_and_shares():
    cols = [pd.Timestamp("2023-12-31"), pd.Timestamp("2024-12-31")]
    income = pd.DataFrame({cols[0]: [100.0, 50.0], cols[1]: [120.0, 40.0]},
                          index=["Net Income", "Diluted Average Shares"])
    eps = sm._eps_history(income)
    assert list(eps.values) == [pytest.approx(2.0), pytest.approx(3.0)]