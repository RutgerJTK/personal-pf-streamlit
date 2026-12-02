"""Tests for the Trading 212 parser and the ISIN lookup helpers (no network)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import engine  # noqa: E402
from security_lookup import portfolio_ratios, rank_candidates, security_type  # noqa: E402
from t212_parser import ParseError, parse_trading212  # noqa: E402

SAMPLE = Path(__file__).resolve().parents[1] / "sample_data" / "trading212_sample.csv"
HEADER = ("Action,Time,ISIN,Ticker,Name,Notes,ID,No. of shares,Price / share,"
          "Currency (Price / share),Exchange rate,Result,Currency (Result),Total,Currency (Total),"
          "Withholding tax,Currency (Withholding tax),Currency conversion fee,"
          "Currency (Currency conversion fee)\n")


def _csv(*rows: str) -> bytes:
    return (HEADER + "\n".join(rows) + "\n").encode()


def test_sample_file_parses_to_six_positions_and_zero_cash():
    res = parse_trading212([(SAMPLE.name, SAMPLE.read_bytes())])
    df = res.transactions
    assert list(df.columns) == ["datetime", "isin", "action", "quantity", "net_amount"]
    assert (df["action"] == "BUY").sum() == 6
    assert df.loc[df["action"] == "DEPOSIT", "net_amount"].sum() == pytest.approx(11178.95)
    assert res.cash == pytest.approx(0.0)
    pos = engine.open_positions(df)
    assert len(pos) == 6 and (pos["quantity"] == 5).all()
    # USD buy: 5 x 262.41 / 1.1698 + 0.15% FX fee
    assert pos.loc["US0378331005", "cost_basis"] == pytest.approx(1123.28)
    assert res.securities.loc["IE00B4L5Y983", "ticker"] == "EUNL"
    assert res.securities.loc["US0378331005", "currency"] == "USD"


def test_overlapping_exports_are_deduplicated():
    raw = SAMPLE.read_bytes()
    res = parse_trading212([("2026.csv", raw), ("again.csv", raw)])
    assert res.report.duplicates == 7
    assert len(res.transactions) == 7


def test_sell_dividend_withdrawal_interest_and_ignored_rows():
    res = parse_trading212([("x.csv", _csv(
        'Deposit,2024-01-02 10:00:00,,,,"Bank Transfer",d1,,,,,,,1000.00,"EUR",,,,',
        'Market buy,2024-01-03 15:30:00,US0378331005,AAPL,"Apple",,b1,4,180,USD,1.09,,,661.47,"EUR",,,0.99,"EUR"',
        'Limit sell,2024-06-03 15:30:00,US0378331005,AAPL,"Apple",,s1,1,200,USD,1.08,10.5,"EUR",184.90,"EUR",,,0.28,"EUR"',
        'Dividend (Ordinary),2024-05-16 12:00:00,US0378331005,AAPL,"Apple",,,3,0.21,USD,1.08,,,0.50,"EUR",0.09,USD,,',
        'Interest on cash,2024-06-30 23:00:00,,,,,i1,,,,,,,1.23,"EUR",,,,',
        'Withdrawal,2024-07-01 10:00:00,,,,,w1,,,,,,,-100.00,"EUR",,,,',
        'Currency conversion,2024-07-02 10:00:00,,,,,c1,,,,,,,5.00,"EUR",,,,',
        'Stock split open,2024-07-03 10:00:00,US0378331005,AAPL,"Apple",,x1,8,,,,,,0.00,"EUR",,,,',
    ))])
    df = res.transactions.set_index("action")
    assert df.loc["SELL", "net_amount"] == pytest.approx(184.90)
    assert df.loc["DIVIDEND", "net_amount"] == pytest.approx(0.50)
    assert df.loc["DIVIDEND", "quantity"] == 0
    assert df.loc["FEE", "net_amount"] == pytest.approx(1.23)
    assert sorted(res.transactions.loc[res.transactions["action"] == "DEPOSIT", "net_amount"]) == [-100.0, 1000.0]
    assert res.report.corporate == {"Stock split open": 1}
    assert "Currency conversion" not in res.report.skipped
    assert res.cash == pytest.approx(1000 - 661.47 + 184.90 + 0.50 + 1.23 - 100)


def test_old_format_with_currency_in_header_and_day_first_dates():
    old = ("Action,Time,ISIN,Ticker,Name,No. of shares,Price / share,Currency (Price / share),"
           "Exchange rate,Result (EUR),Total (EUR)\n"
           "Market buy,25/09/2020 13:34,US88579Y1010,MMM,3M,1.0938659,159.52,USD,1.16329,,150\n")
    res = parse_trading212([("old.csv", old.encode())])
    row = res.transactions.iloc[0]
    assert row["datetime"] == pd.Timestamp("2020-09-25 13:34")
    assert row["net_amount"] == 150 and row["quantity"] == pytest.approx(1.0938659)


def test_non_euro_account_is_refused():
    with pytest.raises(ParseError, match="euro"):
        parse_trading212([("gbp.csv", _csv(
            'Deposit,2024-01-02 10:00:00,,,,,d1,,,,,,,100.00,"GBP",,,,'))])


def test_not_a_trading212_file():
    with pytest.raises(ParseError, match="Trading 212"):
        parse_trading212([("degiro.csv", b"Datum,Tijd,Product\n01-01-2024,10:00,X\n")])


def test_selling_more_than_bought_warns():
    res = parse_trading212([("x.csv", _csv(
        'Market sell,2024-06-03 15:30:00,US0378331005,AAPL,Apple,,s1,1,200,USD,1.08,,,184.90,EUR,,,,'))])
    assert any("earlier period" in w for w in res.report.warnings)


# --- 2026 export layout: 'Time (UTC)', 'Gross Total', deposit fees, split pairs ---------
HEADER_2026 = (
    "Action,Time (UTC),ISIN,Ticker,Name,Notes,ID,No. of shares,Price / share,"
    "Currency (Price / share),Exchange rate,Result,Currency (Result),Gross Total,"
    "Currency (Gross Total),Withholding tax,Currency (Withholding tax),Charge amount,"
    "Currency (Charge amount),Deposit fee,Currency (Deposit fee),"
    "Currency conversion from amount,Currency (Currency conversion from amount),"
    "Currency conversion to amount,Currency (Currency conversion to amount),"
    "Currency conversion fee,Currency (Currency conversion fee)\n")
# Synthetic rows in the exact shape of a real 2026 export (values made up).
ROWS_2026 = [
    "Deposit,2026-05-18 18:51:43,,,,Transaction ID: AAAA,dep-1,,,,,,,100.00,EUR,,,,,,,,,,,,",
    # card deposit: 2007 charged, 7 fee, 2000 arrives
    "Deposit,2026-06-03 14:22:54,,,,Transaction ID: BBBB,dep-2,,,,,,,2000.00,EUR,,,2007.00,EUR,-7.00,EUR,,,,,,",
    # USD buys: rate is USD per EUR; total includes the FX fee
    "Market buy,2026-05-19 14:09:11,US22788C1053,CRWD,Crowdstrike,,EOF1,0.100000,400.00,USD,1.16000,,,34.54,EUR,,,,,,,,,,,0.06,EUR",
    "Market buy,2026-05-20 14:09:11,US22788C1053,CRWD,Crowdstrike,,EOF2,0.050000,420.00,USD,1.16000,,,18.13,EUR,,,,,,,,,,,0.03,EUR",
    "Market buy,2026-05-19 14:10:08,US67066G1040,NVDA,Nvidia,,EOF3,2.000000,135.00,USD,1.16000,,,233.10,EUR,,,,,,,,,,,0.35,EUR",
    # dividend without ID; rate is EUR per USD here, amount is BEFORE withholding tax:
    # 2 x 0.2125 USD = 0.425 USD x 0.8788 = 0.3735 EUR gross; tax 0.06 USD = 0.0527 EUR -> 0.32 net
    "Dividend (Dividend),2026-06-26 15:41:22,US67066G1040,NVDA,Nvidia,,,2.000000,0.2125,USD,0.878796,,,0.37,EUR,0.06,USD,,,,,,,,,,",
    "Market sell,2026-06-24 14:09:23,US67066G1040,NVDA,Nvidia,,EOF4,0.500000,160.00,USD,1.13503,-0.88,EUR,70.39,EUR,,,,,,,,,,,0.11,EUR",
    # 1 -> 4 split: 0.15 shares become 0.60, no cash moves
    "Stock split close,2026-07-02 07:26:47,US22788C1053,CRWD,Crowdstrike,,SPL1,0.150000,500.00,USD,1.16360,0.00,EUR,64.46,EUR,,,,,,,,,,,,",
    "Stock split open,2026-07-02 07:26:47,US22788C1053,CRWD,Crowdstrike,,SPL2,0.600000,125.00,USD,1.16360,,,64.46,EUR,,,,,,,,,,,,",
]


def _csv26(*rows: str) -> bytes:
    return (HEADER_2026 + "\n".join(rows) + "\n").encode()


def test_2026_export_parses():
    res = parse_trading212([("from_2026.csv", _csv26(*ROWS_2026))])
    df, rep = res.transactions, res.report
    assert df["datetime"].min() == pd.Timestamp("2026-05-18 18:51:43")
    # deposit fee: full amount in, fee as a cost; cash is what arrived
    dep = df[df["action"] == "DEPOSIT"]["net_amount"].tolist()
    assert sorted(dep) == [100.0, 2007.0]
    assert df.loc[df["action"] == "FEE", "net_amount"].tolist() == [-7.0]
    # dividend is net of withholding tax
    assert df.loc[df["action"] == "DIVIDEND", "net_amount"].iloc[0] == pytest.approx(0.32)
    # split restates the earlier CRWD buys: 0.15 -> 0.60 shares, cost unchanged
    pos = engine.open_positions(df)
    assert pos.loc["US22788C1053", "quantity"] == pytest.approx(0.6)
    assert pos.loc["US22788C1053", "cost_basis"] == pytest.approx(34.54 + 18.13)
    assert pos.loc["US67066G1040", "quantity"] == pytest.approx(1.5)
    assert rep.splits == ["CRWD: 1 → 4 split on 02 Jul 2026"]
    assert rep.corporate == {} and rep.warnings == []
    assert res.cash == pytest.approx(100 + 2000 - 34.54 - 18.13 - 233.10 + 0.32 + 70.39)
    assert res.securities.loc["US22788C1053", "ticker"] == "CRWD"


def test_2026_overlapping_files_drop_dividends_without_id_once():
    raw = _csv26(*ROWS_2026)
    once = parse_trading212([("a.csv", raw)]).transactions
    twice = parse_trading212([("a.csv", raw), ("b.csv", raw)])
    assert twice.report.duplicates == len(ROWS_2026)
    assert len(twice.transactions) == len(once)
    assert (twice.transactions["action"] == "DIVIDEND").sum() == 1


def test_dividend_already_net_is_not_taxed_twice():
    # Same dividend, but the amount column holds the NET amount (0.32): left as is,
    # whatever the column is called.
    row = ("Dividend (Dividend),2026-06-26 15:41:22,US67066G1040,NVDA,Nvidia,,,2.000000,0.2125,USD,"
           "0.878796,,,0.32,EUR,0.06,USD,,,,,,,,,,")
    res = parse_trading212([("x.csv", _csv26(ROWS_2026[0], row))])
    assert res.transactions.loc[res.transactions["action"] == "DIVIDEND", "net_amount"].iloc[0] == pytest.approx(0.32)


def test_dividend_rate_in_either_direction():
    # Rate written as USD per EUR (1.1379) instead of EUR per USD: same result.
    row = ("Dividend (Dividend),2026-06-26 15:41:22,US67066G1040,NVDA,Nvidia,,,2.000000,0.2125,USD,"
           "1.137920,,,0.37,EUR,0.06,USD,,,,,,,,,,")
    res = parse_trading212([("x.csv", _csv26(ROWS_2026[0], row))])
    assert res.transactions.loc[res.transactions["action"] == "DIVIDEND", "net_amount"].iloc[0] == pytest.approx(0.32)


def test_dividend_tax_in_eur_and_too_small_to_tell():
    rows = [
        # tax already in EUR
        "Dividend (Dividend),2026-06-26 15:41:22,NL0010273215,ASML,ASML,,,1.0,1.60,EUR,1.0,,,1.60,EUR,0.24,EUR,,,,,,,,,,",
        # a cent-sized dividend: can't tell gross from net, so the column name decides (gross)
        "Dividend (Dividend),2026-06-11 16:17:34,US5949181045,MSFT,Microsoft,,,0.011509,0.7735,USD,0.865973,,,0.01,EUR,0.00,USD,,,,,,,,,,",
    ]
    df = parse_trading212([("x.csv", _csv26(ROWS_2026[0], *rows))]).transactions
    div = df[df["action"] == "DIVIDEND"].set_index("isin")["net_amount"]
    assert div["NL0010273215"] == pytest.approx(1.36)
    assert div["US5949181045"] == pytest.approx(0.01)


def test_split_with_missing_history_warns_but_uses_the_ratio():
    rows = [r for r in ROWS_2026 if "EOF2" not in r]        # second CRWD buy missing
    res = parse_trading212([("x.csv", _csv26(*rows))])
    pos = engine.open_positions(res.transactions)
    assert pos.loc["US22788C1053", "quantity"] == pytest.approx(0.4)   # 0.1 x 4
    assert any("CRWD" in w and "earlier period" in w for w in res.report.warnings)


def test_split_half_without_its_pair_is_reported():
    res = parse_trading212([("x.csv", _csv26(*ROWS_2026[:3], ROWS_2026[-1]))])
    assert res.report.splits == []
    assert res.report.corporate == {"Stock split open": 1}


def test_old_and_new_format_files_together():
    old = _csv('Market buy,2025-03-03 15:30:00,US67066G1040,NVDA,Nvidia,,old-1,1,100,USD,1.05,,,95.38,"EUR",,,0.14,"EUR"')
    res = parse_trading212([("2025.csv", old), ("2026.csv", _csv26(*ROWS_2026))])
    pos = engine.open_positions(res.transactions)
    assert pos.loc["US67066G1040", "quantity"] == pytest.approx(2.5)


# --- USD cash inside a euro account ----------------------------------------------------
COLS_2026 = HEADER_2026.strip().split(",")


def _row(**kw) -> str:
    """A 2026-layout row from keyword arguments; keys use '_' for spaces etc. via ALIAS."""
    alias = {"action": "Action", "time": "Time (UTC)", "isin": "ISIN", "ticker": "Ticker",
             "id": "ID", "shares": "No. of shares", "price": "Price / share",
             "price_cur": "Currency (Price / share)", "rate": "Exchange rate",
             "total": "Gross Total", "total_cur": "Currency (Gross Total)",
             "from_amt": "Currency conversion from amount",
             "from_cur": "Currency (Currency conversion from amount)",
             "to_amt": "Currency conversion to amount",
             "to_cur": "Currency (Currency conversion to amount)",
             "fx_fee": "Currency conversion fee", "fx_fee_cur": "Currency (Currency conversion fee)"}
    vals = {alias[k]: str(v) for k, v in kw.items()}
    return ",".join(vals.get(c, "") for c in COLS_2026)


USD_ROWS = [
    _row(action="Deposit", time="2026-08-01 10:00:00+00:00", id="d1", total="200.00", total_cur="EUR"),
    # US stock paid in EUR: Trading 212's rate 1.16 USD per EUR (total incl. 0.15 FX fee)
    _row(action="Market buy", time="2026-08-10 15:00:00+00:00", isin="US0000000001", ticker="XYZ",
         id="b1", shares="1", price="116.00", price_cur="USD", rate="1.16", total="100.15",
         total_cur="EUR", fx_fee="0.15", fx_fee_cur="EUR"),
    # 10 EUR -> 11.58 USD, 0.02 USD fee (Gross Total = the fee)
    _row(action="Currency conversion", time="2026-08-11 09:00:00+00:00", id="c1", total="-0.02",
         total_cur="USD", from_amt="10.00", from_cur="EUR", to_amt="11.58", to_cur="USD",
         fx_fee="-0.02", fx_fee_cur="USD"),
    # sold for USD, which stays as USD cash
    _row(action="Market sell", time="2026-08-12 15:00:00+00:00", isin="US0000000001", ticker="XYZ",
         id="s1", shares="1", price="120.00", price_cur="USD", rate="1.00", total="120.00",
         total_cur="USD"),
    _row(action="Interest on cash", time="2026-08-13 01:00:00+00:00", id="i1", total="0.05",
         total_cur="USD"),
]


def test_usd_amounts_converted_at_trading212_rate_from_the_file():
    res = parse_trading212([("x.csv", _csv26(*USD_ROWS))])
    df = res.transactions.set_index("action")
    assert res.transactions["datetime"].dt.tz is None                  # '+00:00' dropped
    assert df.loc["SELL", "net_amount"] == pytest.approx(round(120 / 1.16, 2))
    fees = sorted(res.transactions.loc[res.transactions["action"] == "FEE", "net_amount"])
    assert fees == pytest.approx([-0.02, 0.04])                        # conversion cost, interest
    assert (res.transactions["action"] == "DEPOSIT").sum() == 1        # conversion isn't money in/out
    assert res.report.converted == {"USD": 2} and res.report.warnings == []
    assert res.cash == pytest.approx(200 - 100.15 + 103.45 - 0.02 + 0.04)


FAR_USD_BUY = _row(action="Limit buy", time="2026-10-20 15:00:00+00:00", isin="US0000000002",
                   ticker="ABC", id="b2", shares="0.5", price="100.00", price_cur="USD", rate="1.00",
                   total="50.00", total_cur="USD")


def test_usd_far_from_any_trade_uses_the_daily_rate():
    days = pd.date_range("2026-01-01", "2026-12-31")
    res = parse_trading212([("x.csv", _csv26(*USD_ROWS, FAR_USD_BUY))],
                           fx_lookup=lambda cur, start: pd.Series(1.10, index=days))
    buy = res.transactions[res.transactions["isin"] == "US0000000002"]["net_amount"].iloc[0]
    assert buy == pytest.approx(round(50 / 1.10, 2))
    assert res.report.fx_daily_used == {"USD": 1} and res.report.warnings == []


def test_usd_far_from_any_trade_without_daily_rates_warns():
    def offline(cur, start):
        raise ConnectionError("no network")
    res = parse_trading212([("x.csv", _csv26(*USD_ROWS, FAR_USD_BUY))], fx_lookup=offline)
    buy = res.transactions[res.transactions["isin"] == "US0000000002"]["net_amount"].iloc[0]
    assert buy == pytest.approx(round(50 / 1.16, 2))                   # nearest rate in the file
    assert any("approximate" in w for w in res.report.warnings)


def test_usd_without_any_rate_source_is_refused():
    rows = [USD_ROWS[0], _row(action="Interest on cash", time="2026-08-13 01:00:00+00:00",
                              id="i9", total="0.05", total_cur="USD")]
    with pytest.raises(ParseError, match="exchange rate"):
        parse_trading212([("x.csv", _csv26(*rows))])


def test_missing_amount_column_names_both_variants():
    with pytest.raises(ParseError, match="Total or Gross Total"):
        parse_trading212([("x.csv", b"Action,Time (UTC),ISIN\nDeposit,2026-01-01 10:00:00,\n")])


def test_rank_candidates_prefers_trading_currency_and_ticker():
    hits = [
        {"symbol": "VUSA.L", "exchange": "LSE", "type": "ETF", "name": ""},
        {"symbol": "VUSA.DE", "exchange": "GER", "type": "ETF", "name": ""},
        {"symbol": "VUSA.AS", "exchange": "AMS", "type": "ETF", "name": ""},
        {"symbol": "VUAA.AS", "exchange": "AMS", "type": "ETF", "name": ""},
    ]
    ranked = rank_candidates("IE00B3XXRP09", "VUSA", "EUR", hits)
    assert ranked[:3] == ["VUSA.AS", "VUSA.DE", "VUAA.AS"]
    assert ranked.index("VUSA.L") > ranked.index("VUAA.AS")
    # search failed: fall back to guesses from the Trading 212 ticker
    assert rank_candidates("US0378331005", "AAPL", "USD", []) == ["AAPL"]
    assert rank_candidates("IE00B4L5Y983", "EUNL", "EUR", [])[:2] == ["EUNL.AS", "EUNL.DE"]


def test_security_type():
    assert security_type([{"type": "ETF"}], "x") == "ETF"
    assert security_type([], "iShares Core MSCI World (Acc)") == "ETF"
    assert security_type([], "Apple") == "Stock"


def test_portfolio_ratios_harmonic_pe_and_coverage():
    values = pd.Series([100.0, 100.0, 200.0], index=["a", "b", "c"])
    fund = pd.DataFrame({"pe": [10.0, 40.0, None], "pb": [2.0, -1.0, None],
                         "beta": [1.0, 2.0, None]}, index=["a", "b", "c"])
    r = portfolio_ratios(values, fund)
    assert r["pe"] == pytest.approx(16.0)          # 200 / (10 + 2.5)
    assert r["pe_coverage"] == pytest.approx(0.5)
    assert r["pb"] == pytest.approx(2.0) and r["pb_coverage"] == pytest.approx(0.25)
    assert r["beta"] == pytest.approx(1.5)


# --- ETF valuation and beta --------------------------------------------------
import json  # noqa: E402

import numpy as np  # noqa: E402

from security_lookup import betas, etf_proxy, fund_ratios_from  # noqa: E402

RULES = json.loads((Path(__file__).resolve().parents[2] / "shared-config" / "etf_proxies.json")
                   .read_text())["rules"]


def test_fund_ratios_inverted_by_yahoo_are_flipped():
    assert fund_ratios_from(0.04, 0.2) == pytest.approx((25.0, 5.0))
    assert fund_ratios_from(25.0, 5.0) == (25.0, 5.0)
    assert fund_ratios_from(None, 0.25) == pytest.approx((None, 4.0))
    assert fund_ratios_from(None, 0.9) == (None, 0.9)          # a real value-fund P/B
    assert fund_ratios_from(-3.0, None) == (None, None)


def test_etf_proxy_matching():
    assert etf_proxy(["Vanguard S&P 500 (Dist)"], RULES)["proxy"] == "IVV"
    assert etf_proxy(["iShares Core MSCI World (Acc)"], RULES)["proxy"] == "URTH"
    assert etf_proxy(["", "Vanguard FTSE All-World UCITS ETF"], RULES)["proxy"] == "VT"
    assert etf_proxy(["Invesco S&P 500 Equal Weight"], RULES)["proxy"] == "RSP"
    assert etf_proxy(["iShares Core MSCI EM IMI (Acc)"], RULES)["proxy"] == "IEMG"
    assert etf_proxy(["Some Gold ETC"], RULES) is None


def test_betas_recover_known_beta():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2023-01-02", periods=800)
    m = rng.normal(0, 0.01, len(days))
    bench = pd.Series(100 * np.cumprod(1 + m), index=days)
    prices = pd.DataFrame({
        "double": 50 * np.cumprod(1 + 2 * m),
        "noise": 20 * np.cumprod(1 + rng.normal(0, 0.01, len(days))),
        "short": np.r_[[np.nan] * 700, 10 * np.cumprod(1 + m[700:])],
    }, index=days)
    b = betas(prices, bench)
    assert b.loc["double", "beta"] == pytest.approx(2.0, abs=0.1)
    assert abs(b.loc["noise", "beta"]) < 0.3
    assert np.isnan(b.loc["short", "beta"])                    # under 26 weeks of overlap


def test_etf_valuation_fills_missing_ratio_from_proxy(monkeypatch):
    import security_lookup as sl
    data = {"EUNL.DE": {"pe": 20.4, "pb": None}, "URTH": {"pe": 22.0, "pb": 3.7},
            "VUSA.AS": {"pe": None, "pb": None}, "IVV": {"pe": 27.0, "pb": 5.6}}
    monkeypatch.setattr(sl, "fetch_fund_ratios", lambda s: data.get(s, {"pe": None, "pb": None}))
    v = sl.etf_valuation("EUNL.DE", ["iShares Core MSCI World (Acc)"], RULES)
    assert (v["pe"], v["pb"]) == (20.4, 3.7) and v["source"] == "EUNL.DE fund data + URTH"
    v = sl.etf_valuation("VUSA.AS", ["Vanguard S&P 500 (Dist)"], RULES)
    assert (v["pe"], v["pb"]) == (27.0, 5.6) and v["source"].startswith("via IVV")
    v = sl.etf_valuation("GOLD.AS", ["Some Gold ETC"], RULES)
    assert v["pe"] is None and "not recognised" in v["source"]


def test_ratios_from_equity_table_in_yfinance_shape():
    from security_lookup import ratios_from_equity_table
    # exactly how yfinance builds funds_data.equity_holdings: labels in the index 'Average'
    eq = pd.DataFrame({
        "Average": ["Price/Earnings", "Price/Book", "Price/Sales", "Price/Cashflow",
                    "Median Market Cap", "3 Year Earnings Growth"],
        "IVV": [0.0371, 0.1786, 0.31, 0.05, 300000.0, 0.12],
        "Category Average": [0.04, 0.2, 0.3, 0.05, 1.0, 0.1],
    }).set_index("Average")
    pe, pb = ratios_from_equity_table(eq)
    assert pe == pytest.approx(26.95, abs=0.01) and pb == pytest.approx(5.6, abs=0.01)
    assert ratios_from_equity_table(eq.reset_index()) == (pe, pb)       # labels as a column
    empty = eq.copy()
    empty["IVV"] = pd.NA
    assert ratios_from_equity_table(empty) == (None, None)
    assert ratios_from_equity_table(None) == (None, None)


def test_rank_candidates_guesses_only_when_needed():
    hits = [{"symbol": "ASML.AS", "exchange": "AMS", "type": "EQUITY", "name": ""},
            {"symbol": "ASML", "exchange": "NMS", "type": "EQUITY", "name": ""}]
    assert rank_candidates("NL0010273215", "ASML", "EUR", hits) == ["ASML.AS", "ASML"]
    # only an off-currency listing found: guesses in the traded currency go before it
    hits = [{"symbol": "IWDA.L", "exchange": "LSE", "type": "ETF", "name": ""}]
    ranked = rank_candidates("IE00B4L5Y983", "EUNL", "EUR", hits)
    assert ranked[:2] == ["EUNL.AS", "EUNL.DE"] and ranked[-1] == "IWDA.L"


def test_first_with_prices_stops_at_first_hit(monkeypatch):
    import security_lookup as sl
    asked = []

    def fake(sym):
        asked.append(sym)
        if sym == "BOOM":
            raise ConnectionError("network")
        return sym in {"EUNL.DE", "VUSA.AS"}

    monkeypatch.setattr(sl, "has_recent_prices", fake)
    assert sl.first_with_prices(["EUNL.AS", "EUNL.DE", "EUNL.PA"]) == "EUNL.DE"
    assert asked == ["EUNL.AS", "EUNL.DE"]                      # EUNL.PA never requested
    assert sl.first_with_prices(["BOOM", "VUSA.AS"]) == "VUSA.AS"  # network error: next one
    assert sl.first_with_prices(["NOPE.AS"]) is None