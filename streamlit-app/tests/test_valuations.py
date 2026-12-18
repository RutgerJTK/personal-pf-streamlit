"""
Tests for the valuations package: DCF, Geraldine Weiss dividend-yield bands, Graham, Lynch,
Buffett, Munger and Templeton, on made-up data shaped like stock_metrics.analyse() output.

Run from the repo root:  pytest streamlit-app/tests
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import valuations as va  # noqa: E402
from valuations import buffett, dcf, graham, lynch, munger, templeton, traps, weiss  # noqa: E402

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
    assert [m.key for m in va.METHODS] == ["weiss", "graham", "templeton", "buffett", "dcf",
                                         "munger", "lynch"]
    assert all(callable(m.compute) for m in va.METHODS)


# --- Graham ---------------------------------------------------------------------


def test_graham_number_formula():
    # sqrt(22.5 * 4 * 25) = sqrt(2250)
    assert graham.graham_number(4.0, 25.0) == pytest.approx(2250 ** 0.5)
    assert graham.graham_number(-1.0, 25.0) is None


def test_graham_uses_price_pe_and_pb():
    # price 100, P/E 20 -> EPS 5; P/B 2 -> book 50; sqrt(22.5*5*50) = 75
    v = graham.compute(_stock(current={"pe_trailing": 20.0, "pb": 2.0}), today=TODAY)
    assert v.applicable
    assert v.fair_value == pytest.approx(75.0)
    assert v.verdict == va.OVERVALUED
    cheap = graham.compute(_stock(current={"pe_trailing": 10.0, "pb": 1.0}), today=TODAY)
    assert cheap.verdict == va.UNDERVALUED     # sqrt(22.5*10*100) = 150 > 100


def test_graham_not_applicable_without_earnings():
    v = graham.compute(_stock(current={"pe_trailing": None, "pb": 2.0}), today=TODAY)
    assert not v.applicable and "earnings" in v.reason


def test_graham_net_net():
    s = _stock(current_assets=1500.0, total_liabilities=300.0, shares=10.0, price=70.0)
    nn = graham.net_net(s)
    assert nn["ncav"] == pytest.approx(120.0)
    assert nn["buy_below"] == pytest.approx(80.0)
    assert nn["passed"]
    assert graham.net_net(_stock(current_assets=100.0, total_liabilities=300.0))["passed"] is False
    assert graham.net_net(_stock(current_assets=1500.0, total_liabilities=300.0,
                                 same_currency=False)) is None


def test_graham_checks():
    divs = pd.Series(1.0, index=pd.date_range("2000-03-01", "2025-12-01", freq="YS-MAR"))
    s = _stock(current={"pe_trailing": 12.0, "pb": 1.4, "current_ratio": 2.5},
               net_income=_annual([10, 12, 11, 14]), eps_history=_annual([1.0, 1.2, 1.1, 1.4]),
               dividends=divs)
    checks = {c["check"]: c["passed"] for c in graham.compute(s, today=TODAY).checks}
    assert all(checks.values()), checks
    s["net_income"] = _annual([10, -2, 11, 14])
    checks = {c["check"]: c["passed"] for c in graham.compute(s, today=TODAY).checks}
    assert checks["Earnings stability"] is False


# --- Lynch ----------------------------------------------------------------------

def test_lynch_ratio_and_fair_value():
    # growth 20% + yield 2% = fair P/E 22; P/E 11 -> ratio 2 -> undervalued
    v = lynch.compute(_stock(current={"pe_trailing": 11.0, "dividend_yield": 0.02}), growth=0.20)
    assert v.details["ratio"] == pytest.approx(2.0)
    assert v.fair_value == pytest.approx(200.0)
    assert v.verdict == va.UNDERVALUED
    assert v.details["category"] == "Fast grower"
    fair = lynch.compute(_stock(current={"pe_trailing": 15.0}), growth=0.20)
    assert fair.verdict == va.FAIR
    expensive = lynch.compute(_stock(current={"pe_trailing": 40.0}), growth=0.20)
    assert expensive.verdict == va.OVERVALUED


def test_lynch_auto_growth_from_eps_history_and_cap():
    s = _stock(current={"pe_trailing": 20.0}, eps_history=_annual([1.0, 1.1, 1.21, 1.331]))
    g, source = lynch.lynch_auto_growth(s)
    assert g == pytest.approx(0.10, abs=0.002)
    assert "historical" in source
    s["eps_history"] = _annual([1.0, 2.0, 4.0, 8.0])
    assert lynch.lynch_auto_growth(s)[0] == lynch.LYNCH_GROWTH_CAP[1]


def test_lynch_falls_back_to_forward_estimate():
    s = _stock(current={"pe_trailing": 22.0, "pe_forward": 20.0})
    g, source = lynch.lynch_auto_growth(s)
    assert g == pytest.approx(0.10)
    assert "analyst" in source


def test_lynch_needs_positive_pe():
    assert not lynch.compute(_stock(current={"pe_trailing": None}), growth=0.1).applicable


# --- Investing styles -----------------------------------------------------------

def test_methods_ordered_from_dividend_to_growth():
    positions = [m.style_position for m in va.METHODS]
    assert positions == sorted(positions)
    assert all(m.best_for and set(m.best_for) <= set(va.STYLES) for m in va.METHODS)


# --- Buffett --------------------------------------------------------------------

def _buffett_stock(**kw):
    base = dict(net_income=_annual([100.0, 100.0, 100.0]), depreciation=_annual([20.0, 20.0, 20.0]),
                capex=_annual([-30.0, -30.0, -30.0]), wc_change=_annual([-10.0, -10.0, -10.0]))
    base.update(kw)
    return _stock(**base)


def test_owner_earnings_formula():
    t = buffett.owner_earnings(_buffett_stock())
    assert list(t["owner_earnings"]) == [pytest.approx(80.0)] * 3      # 100 + 20 - 30 - 10
    half = buffett.owner_earnings(_buffett_stock(), maintenance_share=0.5)
    assert half["owner_earnings"].iloc[-1] == pytest.approx(95.0)


def test_buffett_value_matches_dcf_engine():
    v = buffett.compute(_buffett_stock(), discount_rate=0.10, growth=0.0, terminal_growth=0.0)
    # 80 a year forever at 10% = 800, / 10 shares = 80 per share
    assert v.fair_value == pytest.approx(80.0)
    assert v.details["oe_yield"] == pytest.approx(0.08)      # 80 / (100 x 10)
    assert v.verdict == va.OVERVALUED                         # price 100 > 80


def test_buffett_not_for_banks_and_needs_positive_owner_earnings():
    bank = buffett.compute(_buffett_stock(sector="Financial Services"))
    assert not bank.applicable and "banks" in bank.reason
    assert all(c["passed"] is None for c in bank.checks)
    heavy = buffett.compute(_buffett_stock(capex=_annual([-200.0, -200.0, -200.0])))
    assert not heavy.applicable and "negative" in heavy.reason


# --- Munger ---------------------------------------------------------------------

def _munger_stock(**kw):
    base = dict(ebit=_annual([100.0, 100.0, 100.0]), tax_rate=_annual([0.2, 0.2, 0.2]),
                equity_history=_annual([300.0, 300.0, 300.0]),
                debt_history=_annual([150.0, 150.0, 150.0]), cash_history=_annual([50.0, 50.0, 50.0]))
    base.update(kw)
    return _stock(**base)


def test_roic_table():
    t = munger.roic_table(_munger_stock())
    assert t["nopat"].iloc[-1] == pytest.approx(80.0)
    assert t["invested_capital"].iloc[-1] == pytest.approx(400.0)
    assert t["roic"].iloc[-1] == pytest.approx(0.20)


def test_roic_tax_falls_back_to_provision_then_default():
    s = _munger_stock(tax_rate=None, pretax_income=_annual([100.0] * 3),
                      tax_provision=_annual([30.0] * 3))
    assert munger.roic_table(s)["tax_rate"].iloc[-1] == pytest.approx(0.30)
    s = _munger_stock(tax_rate=None)
    assert munger.roic_table(s)["tax_rate"].iloc[-1] == pytest.approx(munger.MUNGER_DEFAULT_TAX)


def test_value_driver_without_growth_is_perpetuity():
    per_share, flows, _ = munger.value_driver_per_share(80.0, 0.2, 0.0, 0.10, 0.0, 10, 5, 0.0, 1.0)
    assert per_share == pytest.approx(800.0)
    assert flows == [pytest.approx(80.0)] * 10


def test_value_driver_higher_roic_is_worth_more():
    low, _, _ = munger.value_driver_per_share(80.0, 0.10, 0.06, 0.09, 0.025, 10, 5, 0.0, 1.0)
    high, _, _ = munger.value_driver_per_share(80.0, 0.30, 0.06, 0.09, 0.025, 10, 5, 0.0, 1.0)
    assert high > low


def test_munger_compute_and_checks():
    v = munger.compute(_munger_stock(), discount_rate=0.09, growth=0.0, terminal_growth=0.0)
    # NOPAT 80 forever at 9%, no net cash, 10 shares
    assert v.fair_value == pytest.approx(80 / 0.09 / 10)
    checks = {c["check"]: c["passed"] for c in v.checks}
    assert checks["ROIC above cost of capital"] and checks["Average ROIC (last 3 yrs)"]
    assert not munger.compute(_munger_stock(sector="Financial Services")).applicable


# --- Templeton ------------------------------------------------------------------

def _templeton_stock(**kw):
    idx = pd.bdate_range("2021-01-01", "2026-06-30")
    base = dict(prices=pd.Series(100.0, index=idx), eps_history=_annual([5.0, 5.0, 5.0, 5.0, 5.0]),
                current={"pe_trailing": 20.0, "pe_forward": 16.0})
    base.update(kw)
    return _stock(**base)


def test_daily_pe_uses_published_eps():
    pe = templeton.daily_pe(_templeton_stock(), today=TODAY)
    assert pe.median() == pytest.approx(20.0)
    assert pe.index[0] >= TODAY - pd.DateOffset(years=5)


def test_templeton_fair_value_from_forward_eps_and_usual_pe():
    v = templeton.compute(_templeton_stock(), today=TODAY)
    # forward EPS 100 / 16 = 6.25, x usual P/E 20 = 125; price 100 is 20% below -> undervalued
    assert v.fair_value == pytest.approx(125.0)
    assert v.verdict == va.UNDERVALUED
    checks = {c["check"]: c["passed"] for c in v.checks}
    assert checks["Forward P/E vs usual"] and checks["Earnings expected to grow"]


def test_templeton_needs_earnings_history():
    v = templeton.compute(_templeton_stock(eps_history=None, history=None), today=TODAY)
    assert not v.applicable and "history" in v.reason


# --- Overview -------------------------------------------------------------------

def test_short_names_for_overview_columns():
    names = [va.short_name(m) for m in va.METHODS]
    assert names == ["Weiss", "Graham", "Templeton", "Buffett", "DCF", "Munger", "Lynch"]


def test_compute_all_and_tally():
    results = va.compute_all(_stock(current={"pe_trailing": 10.0, "pb": 1.0}))
    assert set(results) == {m.key for m in va.METHODS}
    under, given = va.tally(results)
    assert given == sum(v.verdict != va.NA for v in results.values())
    assert under == sum(v.verdict == va.UNDERVALUED for v in results.values())
    assert results["graham"].verdict == va.UNDERVALUED


# --- Value-trap warnings ----------------------------------------------------------


def _trap(stock, name):
    return next(w for w in traps.value_trap_warnings(stock) if w["warning"] == name)


def test_value_traps_quiet_for_a_healthy_company():
    hist = pd.DataFrame({"operating_margin": [0.20, 0.21, 0.19, 0.20]})
    s = _stock(current={"pe_trailing": 20.0, "pe_forward": 18.0, "operating_margin": 0.21,
                        "dividend_per_share": 1.0, "payout_ratio": 0.5, "fcf_payout": 0.6},
               history=hist, revenue_growth_q=0.06, short_float=0.02)
    warnings = traps.value_trap_warnings(s)
    hits, known = traps.count(warnings)
    assert hits == 0 and known == 5
    # Plain bools (not numpy), so the page can tell False ("fine") from None ("no data").
    assert all(w["triggered"] is None or type(w["triggered"]) is bool for w in warnings)


def test_value_traps_fire_on_a_cyclical_at_its_peak():
    hist = pd.DataFrame({"operating_margin": [0.08, 0.10, 0.12, 0.30]})
    s = _stock(current={"pe_trailing": 6.0, "pe_forward": 9.0, "operating_margin": 0.30,
                        "dividend_per_share": 1.0, "payout_ratio": 1.2},
               history=hist, revenue_growth_q=-0.12, short_float=0.15)
    assert _trap(s, "Earnings expected to fall")["triggered"]      # EPS -33%
    assert _trap(s, "Peak margins")["triggered"]                    # 30% vs 15% avg
    assert _trap(s, "Revenue shrinking")["triggered"]
    assert _trap(s, "Dividend not covered")["triggered"]
    assert _trap(s, "High short interest")["triggered"]


def test_value_traps_fall_back_to_annual_revenue_and_skip_missing_data():
    s = _stock(revenue=_annual([1000.0, 900.0]))
    assert _trap(s, "Revenue shrinking")["triggered"]               # -10% last year
    assert _trap(s, "High short interest")["triggered"] is None
    assert _trap(s, "Dividend not covered")["value"] == "no dividend"
