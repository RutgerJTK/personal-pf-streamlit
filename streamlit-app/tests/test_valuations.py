"""
Tests for the valuations package: DCF and Geraldine Weiss dividend-yield bands, on made-up
data shaped like stock_metrics.analyse() output.

Run from the repo root:  pytest streamlit-app/tests
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import valuations as va  # noqa: E402
from valuations import dcf, weiss  # noqa: E402

TODAY = pd.Timestamp("2026-06-30")


def _annual(values, last_year=2025):
    idx = [pd.Timestamp(f"{last_year - len(values) + 1 + i}-12-31") for i in range(len(values))]
    return pd.Series(values, index=idx, dtype=float)


def _stock(**kw):
    base = {
        "symbol": "TEST", "price": 100.0, "currency": "USD", "major_currency": "USD",
        "financial_currency": "USD", "same_currency": True, "price_scale": 1.0,
        "fcf": _annual([80.0, 90.0, 100.0, 110.0]), "revenue": _annual([1000, 1050, 1100, 1150]),
        "shares": 10.0, "total_debt": 0.0, "total_cash": 0.0,
        "current": {}, "safety": None,
    }
    base.update(kw)
    return base


# --- DCF --------------------------------------------------------------------------

def test_dcf_zero_growth_matches_perpetuity():
    # No growth and no terminal growth: value = FCF / r.
    per_share, flows, _ = dcf.dcf_per_share(100.0, 0.0, 0.10, 0.0, 10, 5, 0.0, 1.0)
    assert per_share == pytest.approx(1000.0)
    assert flows == [pytest.approx(100.0)] * 10


def test_dcf_growth_fades_to_terminal():
    _, flows, _ = dcf.dcf_per_share(100.0, 0.10, 0.09, 0.02, 10, 5, 0.0, 1.0)
    growth = [flows[0] / 100 - 1] + [flows[i] / flows[i - 1] - 1 for i in range(1, 10)]
    assert growth[:5] == [pytest.approx(0.10)] * 5
    assert growth[-1] == pytest.approx(0.02)
    assert all(a >= b for a, b in zip(growth, growth[1:]))


def test_dcf_net_cash_adds_per_share():
    a = dcf.compute(_stock(), growth=0.05)
    b = dcf.compute(_stock(total_cash=100.0), growth=0.05)
    assert b.fair_value - a.fair_value == pytest.approx(10.0)   # 100 cash / 10 shares


def test_dcf_auto_growth_is_capped():
    g, src = dcf.dcf_auto_growth(_stock(fcf=_annual([10.0, 40.0, 90.0, 200.0])))
    assert g == dcf.DCF_GROWTH_CAP[1] and "free cash flow" in src
    g, src = dcf.dcf_auto_growth(_stock(fcf=_annual([-5.0, 10.0]), revenue=_annual([1.0])))
    assert g == dcf.DCF_FALLBACK_GROWTH


def test_dcf_verdicts():
    fair = dcf.compute(_stock(), growth=0.0).fair_value
    assert dcf.compute(_stock(price=fair * 0.5), growth=0.0).verdict == va.UNDERVALUED
    assert dcf.compute(_stock(price=fair * 0.9), growth=0.0).verdict == va.FAIR
    assert dcf.compute(_stock(price=fair * 1.2), growth=0.0).verdict == va.OVERVALUED


def test_dcf_not_applicable_cases():
    assert not dcf.compute(_stock(fcf=_annual([-10.0, -20.0, 5.0]))).applicable
    assert not dcf.compute(_stock(fcf=pd.Series(dtype=float))).applicable
    assert not dcf.compute(_stock(), discount_rate=0.02, terminal_growth=0.03).applicable
    adr = dcf.compute(_stock(same_currency=False, financial_currency="TWD"))
    assert adr.fair_value is None and adr.verdict == va.NA


def test_dcf_pence_quoted_stock():
    usd = dcf.compute(_stock(), growth=0.0).fair_value
    gbp = dcf.compute(_stock(currency="GBp", price_scale=0.01), growth=0.0).fair_value
    assert gbp == pytest.approx(usd * 100)


def test_dcf_sensitivity_higher_rate_lower_value():
    t = dcf.dcf_sensitivity(_stock(), [0.08, 0.10], [0.02], growth=0.03)
    assert t.loc[0.08, 0.02] > t.loc[0.10, 0.02]


# --- Weiss ------------------------------------------------------------------------

def _quarterly_dividends(start_year, end_year, first=0.20, raise_pct=0.05):
    out, dps = {}, first
    for y in range(start_year, end_year + 1):
        for m in (3, 6, 9, 12):
            out[pd.Timestamp(f"{y}-{m:02d}-15")] = dps
        dps *= 1 + raise_pct
    return pd.Series(out)


def _prices(start, values):
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


def test_trailing_yield_sums_last_year():
    divs = pd.Series({pd.Timestamp("2024-03-15"): 1.0, pd.Timestamp("2024-09-15"): 1.0,
                      pd.Timestamp("2025-03-15"): 1.5})
    prices = pd.Series(50.0, index=pd.bdate_range("2020-01-01", "2025-06-30"))
    ty = weiss.trailing_yield(prices, divs)
    assert ty.loc["2025-06-30", "ttm_dividend"] == pytest.approx(2.5)
    assert ty.loc["2025-06-30", "yield"] == pytest.approx(0.05)
    # Before the first payment + 1 year is dropped (incomplete trailing sum).
    assert ty.index[0] >= pd.Timestamp("2025-03-15")


def test_weiss_bands_and_verdict():
    divs = _quarterly_dividends(1990, 2026, first=0.25, raise_pct=0.0)    # flat $1/yr
    n = len(pd.bdate_range("2016-07-01", "2026-06-30"))
    # Price swings between 20 (5% yield) and 40 (2.5% yield).
    import numpy as np
    vals = 30 + 10 * np.sin(np.linspace(0, 12 * np.pi, n))
    stock = _stock(dividends=divs, prices=_prices("2016-07-01", vals), price=21.0)
    v = weiss.compute(stock, today=TODAY)
    assert v.applicable
    assert 0.045 < v.details["yield_high"] <= 0.05
    assert 0.025 <= v.details["yield_low"] < 0.028
    assert v.verdict == va.UNDERVALUED
    assert weiss.compute(dict(stock, price=39.0), today=TODAY).verdict == va.OVERVALUED
    assert weiss.compute(dict(stock, price=30.0), today=TODAY).verdict == va.FAIR
    assert v.buy_below == pytest.approx(1.0 / v.details["yield_high"])


def test_weiss_not_applicable_for_non_payer():
    stock = _stock(dividends=pd.Series(dtype=float),
                   prices=_prices("2016-07-01", [10.0] * 2600))
    v = weiss.compute(stock, today=TODAY)
    assert not v.applicable and v.verdict == va.NA
    assert len(v.checks) == 5 and v.checks[0]["passed"] is False


def test_weiss_quality_checks():
    divs = _quarterly_dividends(1995, 2026, raise_pct=0.05)
    checks = {c["check"]: c for c in weiss.weiss_quality_checks(divs, today=TODAY)}
    assert checks["Dividends paid without interruption"]["passed"]          # 1995-2025 = 31 yrs
    assert checks["Dividend raised"]["value"] == "12 of last 12 yrs"
    assert checks["No dividend cut"]["passed"]
    cut = divs.copy()
    cut[cut.index.year == 2020] *= 0.5
    checks = {c["check"]: c for c in weiss.weiss_quality_checks(cut, today=TODAY)}
    assert not checks["No dividend cut"]["passed"] and "2020" in checks["No dividend cut"]["value"]
    young = _quarterly_dividends(2015, 2026)
    checks = {c["check"]: c for c in weiss.weiss_quality_checks(young, today=TODAY)}
    assert not checks["Dividends paid without interruption"]["passed"]


def test_methods_registry():
    assert [m.key for m in va.METHODS] == ["dcf", "weiss"]
    assert all(callable(m.compute) for m in va.METHODS)
