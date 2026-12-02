"""
Trading 212 history export -> the app's standard transaction format.

Pure pandas, no Streamlit, no disk, no network: the generic dashboard calls
this on files uploaded in the browser and keeps the result in session state.

Output (same five columns as the DEGIRO cleaner, so engine.py works on it):

    datetime    pandas Timestamp
    isin        security identifier ('' for cash rows)
    action      BUY | SELL | DIVIDEND | DEPOSIT | FEE
    quantity    shares, >= 0 (0 for non-trades). Split-adjusted: trades before
                a stock split are restated in post-split shares.
    net_amount  EUR. BUY/SELL: absolute total (incl. FX fee and taxes).
                DIVIDEND: net, after withholding tax.
                DEPOSIT: + money in, - money out (withdrawals, card spending).
                         A deposit with a fee is booked as the full amount paid
                         in, plus a FEE row for the fee.
                FEE: signed, + = income (interest on cash, cashback).

Format notes
------------
* Trading 212 exports at most 12 months per file, so several files can be
  uploaded together. Rows are de-duplicated on the 'ID' column (rows without
  an ID, such as dividends in current exports, on the whole row).
* Columns are matched by NAME, never by position: Trading 212 has reordered,
  renamed and added columns over the years. Known variants:
    - amount:  'Total' (until 2025), 'Total (EUR)' (older), 'Gross Total' (2026)
    - time:    'Time', 'Time (UTC)'
* Dividends: whether the amount column is before or after withholding tax has
  changed between export versions. Each dividend row is checked against its own
  shares x dividend per share x exchange rate, so the parser doesn't depend on
  what the column is called. Only when a row is too small to tell does the
  column name decide ('Gross Total' = before tax).
* Stock splits come as a 'Stock split close' / 'Stock split open' pair with the
  share count before and after. The ratio is taken from that pair, so no
  knowledge of the security is needed. Other corporate actions (spin-offs,
  mergers, ...) are only reported.
* Only accounts in EUR are supported for now (judged by the deposits). Amounts
  in other currencies (USD cash from US sales, interest on it) are converted to
  EUR at Trading 212's own rate from the nearest trade paid in EUR (within 10
  days), else the day's rate from the optional fx_lookup (Yahoo in the app),
  else the nearest rate in the file. A currency conversion books only its cost, as a
  FEE. Limitation: foreign cash is valued at the rates of the days it moved,
  not at today's rate.
* Times are UTC; '+00:00' suffixes (2026 exports) are dropped.
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd

OUTPUT_COLUMNS = ["datetime", "isin", "action", "quantity", "net_amount"]
ACCOUNT_CURRENCY = "EUR"

# Header variants -> the name used internally. First match wins.
TIME_COLUMNS = ["Time", "Time (UTC)"]
TOTAL_COLUMNS = ["Total", "Gross Total"]          # 'Total (EUR)' is normalised to 'Total' first
GROSS_TOTAL_COLUMNS = {"Gross Total"}             # dividends here are before withholding tax

# Exact action names (lower case) -> (our action, sign applied to |Total|).
# Buys/sells/dividends/splits are matched by pattern in _classify().
CASH_ACTIONS = {
    "deposit": ("DEPOSIT", 1.0),
    "withdrawal": ("DEPOSIT", -1.0),
    "card debit": ("DEPOSIT", -1.0),          # Trading 212 card spends from the same cash
    "card credit": ("DEPOSIT", 1.0),          # refunds on card payments
    "interest on cash": ("FEE", 1.0),
    "lending interest": ("FEE", 1.0),
    "spending cashback": ("FEE", 1.0),
}
# Internal bookkeeping with no effect on the EUR balance or holdings.
IGNORED_ACTIONS = {"currency conversion"}
# Actions that change the number of shares without a normal buy/sell.
CORPORATE_HINTS = ("split", "spin", "merger", "rights", "custody", "stock distribution",
                   "result adjustment", "delisting")
SPLIT_CLOSE = "stock split close"
SPLIT_OPEN = "stock split open"

# Foreign amounts converted with a rate this far away in time are flagged,
# but only when they add up to more than FX_WARN_EUR (daily interest is cents).
FX_MAX_GAP_DAYS = 10
FX_WARN_EUR = 25.0

# Pence-quoted listings: price in GBX, other amounts in GBP.
MINOR_UNITS = {"GBX": ("GBP", 100.0), "GBP": ("GBP", 1.0), "ZAC": ("ZAR", 100.0),
               "ILA": ("ILS", 100.0)}

_OPTIONAL = ["ISIN", "Ticker", "Name", "ID", "No. of shares", "Price / share",
             "Currency (Price / share)", "Exchange rate", "Currency (Total)",
             "Withholding tax", "Currency (Withholding tax)",
             "Deposit fee", "Currency (Deposit fee)", "Charge amount", "Currency (Charge amount)",
             "Currency conversion from amount", "Currency (Currency conversion from amount)",
             "Currency conversion to amount", "Currency (Currency conversion to amount)"]


class ParseError(ValueError):
    """The file can't be used at all. The message is safe to show to the user."""


@dataclass
class ParseReport:
    files: int = 0
    rows_read: int = 0
    duplicates: int = 0
    skipped: dict[str, int] = field(default_factory=dict)       # action -> count
    corporate: dict[str, int] = field(default_factory=dict)     # unhandled action -> count
    splits: list[str] = field(default_factory=list)             # human-readable, one per split
    converted: dict[str, int] = field(default_factory=dict)     # currency -> rows converted to EUR
    fx_daily_used: dict[str, int] = field(default_factory=dict) # of those, rows using the daily (Yahoo) rate
    warnings: list[str] = field(default_factory=list)


@dataclass
class ParseResult:
    transactions: pd.DataFrame          # OUTPUT_COLUMNS
    securities: pd.DataFrame            # indexed by isin: ticker, name, currency
    cash: float                         # EUR cash left, derived from the flows
    report: ParseReport


# --- Reading ---------------------------------------------------------------------

def _num(s: pd.Series) -> pd.Series:
    """'1,234.50' / '' -> float (NaN for blanks)."""
    return pd.to_numeric(s.astype(str).str.replace(",", "", regex=False).str.strip()
                         .replace({"": None, "nan": None}), errors="coerce")


def _cur(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.strip('"').str.upper()


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Map every known header variant onto one name.

    * 'Time (UTC)' -> 'Time'
    * old exports: 'Total (EUR)' -> 'Total' plus a 'Currency (Total)' column
    * 2026 exports: 'Gross Total' -> 'Total'; '_gross' marks the file
    """
    df = df.rename(columns=lambda c: str(c).strip().lstrip("﻿"))
    for alt in TIME_COLUMNS[1:]:
        if alt in df.columns and "Time" not in df.columns:
            df = df.rename(columns={alt: "Time"})
    for col in list(df.columns):
        m = re.fullmatch(r"(.+?) \(([A-Z]{3})\)", col)
        if m and not col.startswith("Currency (") and m.group(2) != "UTC":
            base, cur = m.groups()
            if base not in df.columns:
                df = df.rename(columns={col: base})
                cur_col = f"Currency ({base})"
                if cur_col not in df.columns:
                    df[cur_col] = cur
    df["_gross"] = False
    if "Total" not in df.columns:
        for alt in TOTAL_COLUMNS[1:]:
            if alt in df.columns:
                df = df.rename(columns={alt: "Total", f"Currency ({alt})": "Currency (Total)"})
                df["_gross"] = alt in GROSS_TOTAL_COLUMNS
                break
    return df


def _read_one(name: str, raw: bytes | str) -> pd.DataFrame:
    text = raw.decode("utf-8-sig", errors="replace") if isinstance(raw, bytes) else raw
    try:
        df = pd.read_csv(io.StringIO(text), dtype=str, keep_default_na=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError) as exc:
        raise ParseError(f"{name}: not a readable CSV file.") from exc
    df = _normalise_columns(df)
    missing = [label for col, label in [("Action", "Action"), ("Time", "Time"),
                                        ("Total", "Total or Gross Total")]
               if col not in df.columns]
    if missing:
        raise ParseError(
            f"{name}: this doesn't look like a Trading 212 history export "
            f"(missing column(s): {', '.join(missing)})."
        )
    for col in _OPTIONAL:
        if col not in df.columns:
            df[col] = ""
    return df


def _parse_time(s: pd.Series) -> pd.Series:
    """ISO 'YYYY-MM-DD HH:MM:SS[.fff][+00:00]' (current) or 'DD/MM/YYYY HH:MM' (old).

    Always returns naive timestamps in UTC: 2026 exports add '+00:00', and the
    rest of the app compares against naive dates.
    """
    s = s.str.strip()
    iso = pd.to_datetime(s, format="ISO8601", errors="coerce", utc=True).dt.tz_localize(None)
    old = pd.to_datetime(s.where(iso.isna()), dayfirst=True, errors="coerce")
    return iso.fillna(old)


def _classify(action: str) -> tuple[str | None, float]:
    """Return (our action, sign) or (None, 0) for rows we don't turn into cash flows."""
    a = action.strip().lower()
    if re.search(r"\bbuy\b", a):
        return "BUY", 1.0
    if re.search(r"\bsell\b", a):
        return "SELL", 1.0
    if a.startswith("dividend"):
        return "DIVIDEND", 1.0
    return CASH_ACTIONS.get(a, (None, 0.0))


# --- Row-level corrections ------------------------------------------------------------

def _net_dividends(div: pd.DataFrame) -> tuple[pd.Series, int]:
    """Net EUR amount per dividend row, and how many rows had tax that couldn't be converted.

    For each row both readings are tried: the amount is before tax, or already
    after it. Shares x dividend per share is converted with the exchange rate
    (Trading 212 has written that rate both ways round, so both directions are
    tried too). The reading whose estimate is closest to the amount wins. Rows
    too small to tell apart (or missing the numbers) follow the column name.
    """
    total = div["_total"]
    wht = _num(div["Withholding tax"]).abs().fillna(0.0)
    wcur = _cur(div["Currency (Withholding tax)"]).replace({"": ACCOUNT_CURRENCY, "NAN": ACCOUNT_CURRENCY})
    pcur = _cur(div["Currency (Price / share)"])
    qty = _num(div["No. of shares"]).abs()
    price = _num(div["Price / share"]).abs()
    rate = _num(div["Exchange rate"]).abs()

    # Dividend per share in the withholding tax's currency (GBX price, GBP tax -> /100).
    base = pcur.map(lambda c: MINOR_UNITS.get(c, (c, 1.0))[0])
    minor = pcur.map(lambda c: MINOR_UNITS.get(c, (c, 1.0))[1])
    gross_pc = qty * price / minor                                    # in 'base' currency
    wht_pc = wht.where(wcur == base)                                  # tax in the same currency

    # Both directions of the exchange rate; EUR dividends need none.
    eur = base == ACCOUNT_CURRENCY
    r1 = rate.where(~eur, 1.0)
    r2 = (1.0 / rate).where(~eur, 1.0)
    cands_gross = pd.concat([gross_pc * r1, gross_pc * r2], axis=1)
    cands_net = pd.concat([(gross_pc - wht_pc.fillna(0)) * r1, (gross_pc - wht_pc.fillna(0)) * r2], axis=1)
    err_gross = cands_gross.sub(total, axis=0).abs().min(axis=1)
    err_net = cands_net.sub(total, axis=0).abs().min(axis=1)

    # EUR per unit of tax currency, from whichever rate direction fits the row best.
    err_dir1 = pd.concat([cands_gross[0], cands_net[0]], axis=1).sub(total, axis=0).abs().min(axis=1)
    err_dir2 = pd.concat([cands_gross[1], cands_net[1]], axis=1).sub(total, axis=0).abs().min(axis=1)
    best_rate = r1.where(err_dir1 <= err_dir2, r2)
    wht_eur = pd.Series(np.where(wcur == ACCOUNT_CURRENCY, wht, wht * best_rate), index=div.index)
    # No usable rate (no shares/price): scale with the amount itself.
    implied = (total / gross_pc).where(gross_pc > 0)
    wht_eur = wht_eur.where(wht_eur.notna(), wht_pc * implied)

    decisive = (err_gross - err_net).abs() >= 0.005                   # more than half a cent apart
    is_gross = pd.Series(np.where(decisive, err_gross < err_net, div["_gross"]), index=div.index)
    has_tax = wht > 0
    unconverted = has_tax & is_gross & wht_eur.isna()
    # Subtract the tax from the unrounded gross amount when that estimate matches
    # the row (within a cent), so the net lands on the cent Trading 212 credits.
    gross_eur = gross_pc * best_rate
    start = gross_eur.where((gross_eur - total).abs() < 0.01, total)
    tax = wht_eur.fillna(0.0).where(is_gross & has_tax, 0.0)
    net = (start - tax).where(is_gross & has_tax, total).clip(lower=0.0).round(2)
    return net, int(unconverted.sum())


def _deposit_fees(df: pd.DataFrame) -> pd.DataFrame:
    """Extra FEE rows for deposits that carry a fee; adjusts the DEPOSIT amounts in place.

    Trading 212 shows e.g. Total 2000, Deposit fee -7, Charge amount 2007: 2007
    was paid in, 2000 arrived. That's booked as DEPOSIT 2007 + FEE -7, so the
    fee counts against the return instead of disappearing. If the charge amount
    equals the total instead, the total already included the fee.
    """
    dep = df[(df["_action"] == "DEPOSIT") & (df["_sign"] > 0)]
    fee = _num(dep["Deposit fee"]).abs()
    fcur = _cur(dep["Currency (Deposit fee)"]).replace({"": ACCOUNT_CURRENCY})
    has_fee = (fee > 0) & (fcur == ACCOUNT_CURRENCY)
    if not has_fee.any():
        return df.iloc[0:0]
    dep, fee = dep[has_fee], fee[has_fee]
    charge = _num(dep["Charge amount"]).where(_cur(dep["Currency (Charge amount)"]) == ACCOUNT_CURRENCY)
    total = dep["_total"].abs()
    fee_included = (charge - total).abs() < 0.005                     # total = what was paid in
    paid_in = total.where(fee_included, total + fee)
    df.loc[dep.index, "_total"] = paid_in
    fees = dep.copy()
    fees["_action"], fees["_sign"], fees["_total"] = "FEE", -1.0, fee
    fees["ISIN"] = ""
    return fees


def _fx_rates(rows: pd.DataFrame, conversions: pd.DataFrame) -> pd.DataFrame:
    """Exchange rates found in the export itself: time, currency, per_eur, source.

    per_eur = units of the currency per 1 EUR. Sources:
    * trade: a buy/sell of a foreign security paid in EUR carries Trading 212's
      rate. The 'Exchange rate' column is used in whichever direction matches
      shares x price / total (the total includes the FX fee, so that ratio is
      only used to pick the direction, or on its own if the column is missing).
    * conversion: a 'Currency conversion' row, to amount / from amount.
    """
    t = rows[rows["_action"].isin(["BUY", "SELL"])]
    if t.empty:
        return _conversion_rates(conversions)
    pcur = _cur(t["Currency (Price / share)"])
    base = pcur.map(lambda c: MINOR_UNITS.get(c, (c, 1.0))[0])
    minor = pcur.map(lambda c: MINOR_UNITS.get(c, (c, 1.0))[1])
    total = t["_total"].abs()
    implied = _num(t["No. of shares"]).abs() * _num(t["Price / share"]).abs() / minor / total
    rate = _num(t["Exchange rate"]).abs()
    best = rate.where((rate - implied).abs() <= (1 / rate - implied).abs(), 1 / rate)
    best = best.where((best / implied - 1).abs() < 0.02, implied)
    ok = ((t["_cur"] == ACCOUNT_CURRENCY) & (base != ACCOUNT_CURRENCY) & (base != "")
          & np.isfinite(best) & (best > 0))
    trade = pd.DataFrame({"time": t.loc[ok, "_time"], "currency": base[ok],
                          "per_eur": best[ok], "source": "trade"})
    return pd.concat([trade, _conversion_rates(conversions)], ignore_index=True)


def _conversion_rates(conversions: pd.DataFrame) -> pd.DataFrame:
    """Rates from 'Currency conversion' rows: to amount / from amount."""
    cols = ["time", "currency", "per_eur", "source"]
    if conversions.empty:
        return pd.DataFrame(columns=cols)
    c = conversions
    fa = _num(c["Currency conversion from amount"]).abs()
    ta = _num(c["Currency conversion to amount"]).abs()
    fc = _cur(c["Currency (Currency conversion from amount)"])
    tc = _cur(c["Currency (Currency conversion to amount)"])
    out_of_eur = (fc == ACCOUNT_CURRENCY) & (tc != ACCOUNT_CURRENCY) & (fa > 0) & (ta > 0)
    into_eur = (tc == ACCOUNT_CURRENCY) & (fc != ACCOUNT_CURRENCY) & (fa > 0) & (ta > 0)
    return pd.concat([
        pd.DataFrame({"time": c.loc[out_of_eur, "_time"], "currency": tc[out_of_eur],
                      "per_eur": (ta / fa)[out_of_eur], "source": "conversion"}),
        pd.DataFrame({"time": c.loc[into_eur, "_time"], "currency": fc[into_eur],
                      "per_eur": (fa / ta)[into_eur], "source": "conversion"}),
    ], ignore_index=True)


# fx_lookup(currency, start 'YYYY-MM-DD') -> daily units of currency per EUR.
FxLookup = Callable[[str, str], Optional[pd.Series]]


def _daily_rates(currencies, start: pd.Timestamp, fx_lookup: FxLookup | None) -> dict[str, pd.Series]:
    """Daily rates from the caller (Yahoo in the app), per currency. Failures -> left out."""
    out: dict[str, pd.Series] = {}
    if fx_lookup is None:
        return out
    for cur in sorted(set(currencies) - {ACCOUNT_CURRENCY}):
        try:
            series = fx_lookup(cur, f"{start.year}-01-01")
        except Exception:                      # network, unknown pair, ...
            series = None
        if series is not None and len(series):
            out[cur] = series.sort_index()
    return out


def _rate_per_eur(times: pd.Series, currencies: pd.Series, rates: pd.DataFrame,
                  daily: dict[str, pd.Series] | None = None) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Units of each row's currency per EUR.

    1. Trading 212's own rate from the nearest trade in the file, if within
       FX_MAX_GAP_DAYS (a conversion's own rate is used only when there are no
       trade rates: it would make the conversion's fee vanish).
    2. Otherwise that day's rate from `daily` (Yahoo), when available.
    3. Otherwise the nearest rate in the file, however far away.
    Returns the rates (NaN where none exist), per row how far away in time the
    rate used was, and per row whether the daily rate was used.
    """
    daily = daily or {}
    used_daily = pd.Series(False, index=times.index)
    per_eur = pd.Series(np.where(currencies == ACCOUNT_CURRENCY, 1.0, np.nan), index=times.index)
    gaps = pd.Series(pd.Timedelta(0), index=times.index)
    for cur in sorted(set(currencies) - {ACCOUNT_CURRENCY}):
        r = rates[rates["currency"] == cur]
        if (r["source"] == "trade").any():
            r = r[r["source"] == "trade"]
        if r.empty:
            continue
        sel = currencies == cur
        left = pd.DataFrame({"time": times[sel].values, "row": times[sel].index}).sort_values("time")
        right = (r[["time", "per_eur"]].assign(rate_time=r["time"])
                 .sort_values("time").reset_index(drop=True))
        m = pd.merge_asof(left, right, on="time", direction="nearest")
        per_eur.loc[m["row"].values] = m["per_eur"].values
        gaps.loc[m["row"].values] = (m["time"] - m["rate_time"]).abs().values
    for cur, series in daily.items():
        sel = (currencies == cur) & ((gaps > pd.Timedelta(days=FX_MAX_GAP_DAYS)) | per_eur.isna())
        if not sel.any():
            continue
        s = series[~series.index.duplicated(keep="last")]
        dates = times[sel].dt.normalize()
        # Last known close on or before the day (weekends -> Friday); before the first close, the first.
        day_rate = s.reindex(s.index.union(pd.DatetimeIndex(dates.unique()))).ffill().bfill()
        found = pd.Series(day_rate.reindex(dates).values, index=dates.index)
        rows = found[found.notna()].index
        per_eur.loc[rows] = found[rows]
        gaps.loc[rows] = pd.Timedelta(0)
        used_daily.loc[rows] = True
    return per_eur, gaps, used_daily


def _conversion_fees(conversions: pd.DataFrame, rates: pd.DataFrame,
                     daily: dict[str, pd.Series]) -> pd.DataFrame:
    """One FEE row per currency conversion: what arrived minus what left, in EUR.

    Converting EUR to USD isn't money in or out; only the cost of converting
    (Trading 212's fee and spread) is. Rows without from/to amounts (older
    exports) are left out, as before.
    """
    c = conversions
    fa = _num(c["Currency conversion from amount"]).abs()
    ta = _num(c["Currency conversion to amount"]).abs()
    fc = _cur(c["Currency (Currency conversion from amount)"])
    tc = _cur(c["Currency (Currency conversion to amount)"])
    usable = (fa > 0) & (ta > 0) & (fc != "") & (tc != "")
    if not usable.any():
        return c.iloc[0:0]
    c, fa, ta, fc, tc = c[usable], fa[usable], ta[usable], fc[usable], tc[usable]
    per_from = _rate_per_eur(c["_time"], fc, rates, daily)[0]
    per_to = _rate_per_eur(c["_time"], tc, rates, daily)[0]
    fee = (ta / per_to - fa / per_from).round(2)
    fees = c[fee.notna()].copy()
    fees["_action"], fees["_total"], fees["_sign"] = "FEE", fee.abs(), np.sign(fee)
    fees["ISIN"], fees["_cur"] = "", ACCOUNT_CURRENCY
    return fees


def _apply_splits(out: pd.DataFrame, rows: pd.DataFrame, report: ParseReport) -> pd.DataFrame:
    """Restate trades before each stock split in post-split shares."""
    a = rows["Action"].str.strip().str.lower()
    rows = rows.assign(_kind=a, _isin=rows["ISIN"].str.strip())
    for (isin, time), grp in rows.groupby(["_isin", "_time"]):
        close = grp.loc[grp["_kind"] == SPLIT_CLOSE, "_qty"].abs().sum()
        opened = grp.loc[grp["_kind"] == SPLIT_OPEN, "_qty"].abs().sum()
        label = grp["Ticker"].str.strip().iloc[0] or isin
        if not isin or close <= 0 or opened <= 0:
            for action, n in grp["Action"].value_counts().items():
                report.corporate[action] = report.corporate.get(action, 0) + int(n)
            continue
        ratio = opened / close
        trades = (out["isin"] == isin) & (out["datetime"] <= time) & out["action"].isin(["BUY", "SELL"])
        held = out.loc[trades].pipe(lambda t: t["quantity"].where(t["action"] == "BUY", -t["quantity"]).sum())
        out.loc[trades, "quantity"] *= ratio
        report.splits.append(f"{label}: {_ratio_text(ratio)} on {time:%d %b %Y}")
        if abs(held - close) > max(1e-4, 1e-4 * close):
            report.warnings.append(
                f"{label}: the split on {time:%d %b %Y} covers {close:g} shares, but the files show "
                f"{held:g} held at that moment. An export from an earlier period is probably missing."
            )
    return out


def _ratio_text(ratio: float) -> str:
    """4.0 -> '1 → 4 split', 0.0333 -> '30 → 1 reverse split', else the exact factor."""
    if ratio >= 1 and abs(ratio - round(ratio)) < 1e-3:
        return f"1 → {round(ratio)} split"
    if ratio < 1 and abs(1 / ratio - round(1 / ratio)) < 1e-3:
        return f"{round(1 / ratio)} → 1 reverse split"
    return f"split, factor {ratio:.4g}"


# --- Main entry point -------------------------------------------------------------------

def parse_trading212(files: list[tuple[str, bytes | str]],
                     fx_lookup: FxLookup | None = None) -> ParseResult:
    """Parse one or more Trading 212 history exports. Raises ParseError when
    nothing usable can be read; smaller problems go to result.report.warnings.

    fx_lookup (optional) supplies daily exchange rates for days the file itself
    has no nearby rate for. The parser does no network calls of its own."""
    if not files:
        raise ParseError("No files uploaded.")
    report = ParseReport(files=len(files))
    frames = [_read_one(name, raw) for name, raw in files]
    raw = pd.concat(frames, ignore_index=True).fillna("")
    report.rows_read = len(raw)

    # --- De-duplicate overlapping exports -------------------------------------
    # Whole-row matching ignores the marker column, so a row in an old- and a
    # new-format file is only kept once when its values are identical.
    has_id = raw["ID"].str.strip() != ""
    keyed = raw[has_id].drop_duplicates(subset=["Action", "ID"])
    unkeyed = raw[~has_id]
    unkeyed = unkeyed[~unkeyed.drop(columns="_gross").duplicated()]
    df = pd.concat([keyed, unkeyed], ignore_index=True)
    report.duplicates = len(raw) - len(df)
    df["_gross"] = df["_gross"].astype(bool)

    df["_time"] = _parse_time(df["Time"])
    bad_time = df["_time"].isna()
    if bad_time.any():
        report.warnings.append(f"{int(bad_time.sum())} row(s) with an unreadable date were skipped.")
        df = df[~bad_time]
    if df.empty:
        raise ParseError("The file(s) contain no rows with a valid date.")

    df["_total"] = _num(df["Total"])
    df["_qty"] = _num(df["No. of shares"]).fillna(0.0)
    cls = df["Action"].map(_classify)
    df["_action"] = cls.str[0]
    df["_sign"] = cls.str[1]

    # --- Rows we don't turn into cash flows -----------------------------------
    unused = df[df["_action"].isna()]
    kind = unused["Action"].str.strip().str.lower()
    split_rows = unused[kind.isin([SPLIT_CLOSE, SPLIT_OPEN])]
    conv_rows = unused[kind == "currency conversion"].copy()
    for action, n in unused.loc[~kind.isin([SPLIT_CLOSE, SPLIT_OPEN]), "Action"].value_counts().items():
        a = action.strip().lower()
        if a in IGNORED_ACTIONS:
            continue
        if any(h in a for h in CORPORATE_HINTS):
            report.corporate[action] = int(n)
        else:
            report.skipped[action] = int(n)
    df = df[df["_action"].notna()].copy()
    if df.empty:
        raise ParseError("No buys, sells, dividends or deposits found in the file(s).")

    # --- Account currency -----------------------------------------------------
    # The account's currency is the one money is deposited in. Amounts in other
    # currencies (USD cash from US sales, interest on it) are converted below.
    df["_cur"] = _cur(df["Currency (Total)"]).replace({"": ACCOUNT_CURRENCY, "NAN": ACCOUNT_CURRENCY})
    conv_rows["_cur"] = ACCOUNT_CURRENCY
    home = set(df.loc[df["_action"] == "DEPOSIT", "_cur"]) or set(df["_cur"])
    if ACCOUNT_CURRENCY not in home:
        raise ParseError(
            f"Only euro accounts are supported for now; this export's deposits are in "
            f"{', '.join(sorted(home))}."
        )

    missing_total = df["_total"].isna()
    if missing_total.any():
        report.warnings.append(f"{int(missing_total.sum())} row(s) without a total were skipped.")
        df = df[~missing_total]

    is_trade = df["_action"].isin(["BUY", "SELL"])
    no_isin = is_trade & (df["ISIN"].str.strip() == "")
    if no_isin.any():
        report.warnings.append(f"{int(no_isin.sum())} trade(s) without an ISIN were skipped.")
        df = df[~no_isin]

    # --- Dividends: net of withholding tax ------------------------------------
    is_div = df["_action"] == "DIVIDEND"
    if is_div.any():
        net, unconverted = _net_dividends(df[is_div])
        df.loc[is_div, "_total"] = net
        if unconverted:
            report.warnings.append(
                f"{unconverted} dividend(s) have withholding tax in a currency that couldn't be "
                "converted; they are counted before tax."
            )

    # --- Deposits with a fee: full amount in, fee as a separate cost ----------
    fee_rows = _deposit_fees(df)
    df = pd.concat([df, fee_rows], ignore_index=True)

    # --- Amounts in other currencies -> EUR --------------------------------------
    # At Trading 212's own rate from the nearest trade (or conversion) in the file.
    foreign = df["_cur"] != ACCOUNT_CURRENCY
    if foreign.any() or not conv_rows.empty:
        rates = _fx_rates(df, conv_rows)
        needed = set(df["_cur"]) | set(_cur(conv_rows["Currency (Currency conversion to amount)"])) \
            | set(_cur(conv_rows["Currency (Currency conversion from amount)"]))
        daily = _daily_rates(needed - {""}, df["_time"].min(), fx_lookup)
        per_eur, gaps, used_daily = _rate_per_eur(df["_time"], df["_cur"], rates, daily)
        missing = sorted(set(df.loc[per_eur.isna(), "_cur"]))
        if missing:
            raise ParseError(
                f"This export has amounts in {', '.join(missing)}, but no trades or currency "
                "conversions to take an exchange rate from. Only euro accounts are supported for now."
            )
        df.loc[foreign, "_total"] = (df.loc[foreign, "_total"] / per_eur[foreign]).round(2)
        report.converted = {c: int(n) for c, n in df.loc[foreign, "_cur"].value_counts().items()}
        report.fx_daily_used = {c: int(n) for c, n in df.loc[foreign & used_daily, "_cur"].value_counts().items()}
        far = foreign & (gaps > pd.Timedelta(days=FX_MAX_GAP_DAYS))
        if df.loc[far, "_total"].abs().sum() > FX_WARN_EUR:
            report.warnings.append(
                f"€{df.loc[far, '_total'].abs().sum():,.0f} in {', '.join(sorted(set(df.loc[far, '_cur'])))} "
                f"was converted with an exchange rate from more than {FX_MAX_GAP_DAYS} days earlier "
                "or later (no trades in between), so its EUR value is approximate."
            )
        if not conv_rows.empty:
            df = pd.concat([df, _conversion_fees(conv_rows, rates, daily)], ignore_index=True)

    is_trade = df["_action"].isin(["BUY", "SELL"])
    amount = df["_total"].abs()
    out = pd.DataFrame({
        "datetime": df["_time"].values,
        "isin": df["ISIN"].str.strip().values,
        "action": df["_action"].values,
        "quantity": df["_qty"].abs().where(is_trade, 0.0).values,
        "net_amount": (amount * df["_sign"]).where(df["_action"] != "DIVIDEND", df["_total"]).values,
    })
    out.loc[~out["action"].isin(["BUY", "SELL", "DIVIDEND"]), "isin"] = ""
    # DEPOSIT before its FEE when both have the same time stamp.
    order = out["action"].map({"DEPOSIT": 0, "FEE": 1}).fillna(2)
    out = (out.assign(_o=order).sort_values(["datetime", "_o"], kind="stable")
           .drop(columns="_o").reset_index(drop=True))

    # --- Stock splits -----------------------------------------------------------
    if not split_rows.empty:
        out = _apply_splits(out, split_rows, report)

    # --- Sanity: never sell more than held (missing older export?) ------------
    t = out[out["action"].isin(["BUY", "SELL"])]
    signed = t["quantity"].where(t["action"] == "BUY", -t["quantity"])
    running = signed.groupby(t["isin"]).cumsum()
    short = sorted(t.loc[running < -1e-4, "isin"].unique())
    if short:
        report.warnings.append(
            "More shares sold than bought for " + ", ".join(short) + ". An export covering "
            "an earlier period is probably missing; upload all years back to the account opening."
        )

    # --- Securities seen in the file -------------------------------------------
    seen = pd.concat([df, split_rows]) if not split_rows.empty else df
    trades = seen[seen["ISIN"].str.strip() != ""].sort_values("_time")
    securities = (
        trades.groupby(trades["ISIN"].str.strip())
        .agg(ticker=("Ticker", "last"), name=("Name", "last"),
             currency=("Currency (Price / share)", "last"))
    )
    securities.index.name = "isin"
    securities = securities.apply(lambda c: c.str.strip().str.strip('"'))

    flow = out.loc[out["action"] != "BUY", "net_amount"].sum() - out.loc[out["action"] == "BUY", "net_amount"].sum()
    return ParseResult(out[OUTPUT_COLUMNS], securities, round(float(flow), 2), report)