"""International gold, FX and macro price series.

Every loader returns a DataFrame indexed by observation date (tz-naive). The
availability lag for each source is applied later, in ``features.alignment``.
"""
from __future__ import annotations

import io
import logging

import pandas as pd
import requests

from goldsent.data.store import to_date_index

log = logging.getLogger(__name__)

LBMA_GOLD_PM_URL = "https://prices.lbma.org.uk/json/gold_pm.json"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
TIMEOUT = 60


def fetch_yahoo(tickers: dict[str, str], start: str, end: str | None = None) -> pd.DataFrame:
    """Daily closes from Yahoo Finance via ``yfinance``. Columns are the dict keys."""
    try:
        import yfinance as yf
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("Install the data extras: pip install 'goldsent[data]'") from e

    frames = {}
    for name, ticker in tickers.items():
        hist = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=False)
        if hist.empty:
            log.warning("Yahoo returned no data for %s (%s)", name, ticker)
            continue
        close = hist["Close"]
        if isinstance(close, pd.DataFrame):  # yfinance >= 0.2.40 returns a column per ticker
            close = close.iloc[:, 0]
        frames[name] = close
    if not frames:
        raise RuntimeError("No Yahoo series could be downloaded")
    df = pd.DataFrame(frames)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None).normalize()
    df.index.name = "date"
    return df.dropna(how="all")


def fetch_lbma_gold_pm(start: str | None = None) -> pd.DataFrame:
    """LBMA Gold Price PM (USD/oz). Published ~15:00 London, before the MCX close."""
    resp = requests.get(LBMA_GOLD_PM_URL, timeout=TIMEOUT, headers={"User-Agent": "goldsent"})
    resp.raise_for_status()
    rows = [(r["d"], r["v"][0]) for r in resp.json() if r.get("v") and r["v"][0]]
    df = to_date_index(pd.DataFrame(rows, columns=["date", "close"]))
    df["close"] = df["close"].astype(float)
    if start:
        df = df.loc[start:]
    return df


def fetch_fred(series: dict[str, str], start: str | None = None) -> pd.DataFrame:
    """FRED series through the public fredgraph CSV endpoint (no API key needed)."""
    frames = {}
    for name, sid in series.items():
        resp = requests.get(FRED_CSV_URL.format(series=sid), timeout=TIMEOUT)
        resp.raise_for_status()
        raw = pd.read_csv(io.StringIO(resp.text))
        date_col = raw.columns[0]
        s = pd.to_numeric(raw[sid], errors="coerce")
        s.index = pd.to_datetime(raw[date_col])
        frames[name] = s
    df = pd.DataFrame(frames)
    df.index.name = "date"
    if start:
        df = df.loc[start:]
    return df.dropna(how="all")


def load_rate_csv(path: str, value_col: str | None = None) -> pd.DataFrame:
    """Load a reference rate CSV (e.g. FBIL USD/INR) with a date column and one value column."""
    raw = pd.read_csv(path)
    date_col = next(c for c in raw.columns if c.lower() in ("date", "day", "as_of"))
    value_col = value_col or next(c for c in raw.columns if c != date_col)
    df = to_date_index(raw[[date_col, value_col]].rename(columns={date_col: "date", value_col: "close"}))
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return df.dropna()
