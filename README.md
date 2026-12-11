# personal-pf-streamlit

A Streamlit dashboard for tracking investment portfolios: holdings, performance
against benchmarks, and dividends. It started as a replacement for a personal
Google Sheets setup and now also works for anyone who uploads their own broker
export.

## Two modes

When the app opens you pick a portfolio:

| Mode | Who | Data source | Pages |
|---|---|---|---|
| **Personal** | Owner only (password) | Cleaned DEGIRO transactions in a private S3 bucket | Overview, Holdings, Benchmark, Dividends, Realized vs Unrealized*, Watchlist* |
| **Generic** | Anyone, no login | Trading 212 CSV exports uploaded in the browser | Dashboard, Benchmark |

\* placeholder pages, not built yet.

In generic mode, uploaded files are kept in that browser session's memory only.
Nothing is written to disk, S3 or the shared Streamlit cache, and everything is
gone when the tab closes or you go back to the selection screen. A sample
export (`streamlit-app/sample_data/trading212_sample.csv`) can be loaded from
the Dashboard.

## How it works

**Personal mode**
1. DEGIRO exports (`Account.csv`, `Transactions.csv`) are cleaned and anonymised
   locally by `cleaning-pipeline/` (no PII, no broker metadata).
2. The cleaned file is uploaded to `cleaned/portfolio_transactions.csv` in a
   private S3 bucket; the raw exports are archived under `raw/` and deleted locally.
3. The app reads the cleaned file with a read-only IAM user, only after the
   password has been accepted.

**Generic mode**
1. The user uploads one or more Trading 212 history exports (one per 12 months).
2. `t212_parser.py` turns them into the same five-column format as the DEGIRO
   cleaner (`datetime, isin, action, quantity, net_amount`, amounts in EUR),
   handling duplicates across files, changing export layouts, stock splits,
   foreign currencies and dividend withholding tax.
3. Each ISIN is matched to a Yahoo Finance symbol; the user can override a match.

**Both modes** share `engine.py` for the analytics (positions, cash, time- and
money-weighted returns, drawdown, exposure, dividend history and forecast).
Live prices, price history, FX rates and fundamentals come from Yahoo Finance
via `yfinance`, cached by ticker only (never by anyone's holdings).

## Repository layout

```
streamlit-app/
  src/
    app.py                 entry point: mode selection and page navigation
    auth.py                selection screen, password check (scrypt), lockout
    s3_fetcher.py          personal mode: loads the cleaned CSV from S3
    t212_parser.py         generic mode: Trading 212 export -> transactions
    generic_session.py     generic mode: per-session upload state, symbol matching
    generic_benchmark.py   generic mode: benchmark comparison helpers
    engine.py              portfolio analytics (pure pandas)
    market_data.py         Yahoo prices, history, FX
    security_lookup.py     ISIN search, fundamentals, ETF valuation, betas
    views/                 personal pages
    views/generic/         generic pages
  tests/                   pytest suite for parser, engine, market data, benchmark, dividends
  sample_data/             example Trading 212 export
cleaning-pipeline/
  src/cleaner.py           DEGIRO exports -> cleaned transactions
  src/uploader.py          uploads raw + cleaned files to S3
  run_pipeline.sh          tests, cleans and uploads in one go (--dry-run to preview)
  tests/
shared-config/
  isin_map.json            ISIN -> ticker(s), name, sector etc. for the personal portfolio
  benchmarks.json          benchmarks offered on the Benchmark pages
  corporate_actions.json   manual handling of DEGIRO corporate actions
  etf_proxies.json         valuation proxies for ETFs without Yahoo ratios
infra/
  iam/reader-policy.json   read-only policy for the app's IAM user (cleaned/ only)
```

## Running locally

```bash
cd streamlit-app
python -m venv .venv && source .venv/bin/activate
pip install -r src/requirements.txt
streamlit run src/app.py
```

Generic mode works without any configuration. Personal mode needs
`streamlit-app/.streamlit/secrets.toml`:

```toml
[app_auth]
password_hash = "scrypt:<salt_hex>:<hash_hex>"

[aws]
aws_access_key_id     = "..."
aws_secret_access_key = "..."
bucket_name           = "..."
region_name           = "eu-central-1"
```

Tests:

```bash
pip install pytest
python -m pytest streamlit-app/tests
python -m pytest cleaning-pipeline/tests
```

Updating the personal data: put the DEGIRO exports in `cleaning-pipeline/raw_data/`
and run `cleaning-pipeline/run_pipeline.sh` (uses your own AWS credentials, not the app's).

## Security notes

- The S3 bucket is private with all public access blocked.
- The app's IAM user can only read the `cleaned/` prefix.
- Secrets live in `.streamlit/secrets.toml` locally and in Streamlit Cloud's
  secrets manager when deployed. They are never committed.
- Raw broker exports never leave the local machine except to the private `raw/` prefix.
- Generic-mode pages never import `s3_fetcher` or read AWS secrets, and the
  personal pages are not registered at all in generic mode.

## Status

Working: personal Overview, Holdings, Benchmark and Dividends pages; generic
Dashboard and Benchmark pages for Trading 212 uploads.

Planned:
- Realized vs Unrealized PnL and Watchlist pages
- DEGIRO upload in generic mode, so both brokers share one upload path
- User accounts with saved portfolios, towards a multi-user (possibly paid) service
- A licensed market-data provider alongside or instead of Yahoo Finance
