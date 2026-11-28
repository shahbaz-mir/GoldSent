"""MCX gold futures: read daily bhavcopy files and build a near-month continuous series.

MCX does not offer a free download API, so bhavcopy CSVs are downloaded by hand
from mcxindia.com (Market Data > Bhavcopy) into ``sources.mcx.bhavcopy_dir``.
Column names vary a little between years, so they are normalised here.

Returns are always computed within a single contract (close vs previous close of
the same expiry), so the continuous series has no artificial jumps at rolls.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

_COLUMN_ALIASES = {
    "date": ["date", "trade date", "tradedate", "timestamp"],
    "instrument": ["instrument name", "instrument", "instrumentname"],
    "symbol": ["symbol", "commodity"],
    "expiry": ["expiry date", "expiry", "expirydate", "contract"],
    "option_type": ["option type", "optiontype", "opt type"],
    "open": ["open", "open price"],
    "high": ["high", "high price"],
    "low": ["low", "low price"],
    "close": ["close", "close price", "settlement price"],
    "prev_close": ["previous close", "prev close", "previousclose", "prevclose"],
    "volume": ["volume(lots)", "volume (lots)", "volume", "traded quantity"],
    "open_interest": ["open interest(lots)", "open interest (lots)", "open interest", "openinterest", "oi"],
}


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    lookup = {re.sub(r"\s+", " ", c.strip().lower()): c for c in df.columns}
    rename = {}
    for target, aliases in _COLUMN_ALIASES.items():
        for a in aliases:
            if a in lookup and lookup[a] not in rename:
                rename[lookup[a]] = target
                break
    return df.rename(columns=rename)


def read_bhavcopy_dir(directory: str | Path, symbol: str = "GOLD") -> pd.DataFrame:
    """Read every CSV in ``directory`` and return futures rows for ``symbol``.

    Output columns: date, expiry, open, high, low, close, prev_close, volume, open_interest.
    """
    files = sorted(Path(directory).glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No bhavcopy CSV files found in {directory}")
    frames = []
    for f in files:
        df = _normalise_columns(pd.read_csv(f))
        missing = {"date", "symbol", "expiry", "close"} - set(df.columns)
        if missing:
            log.warning("Skipping %s: missing columns %s", f.name, sorted(missing))
            continue
        df = df[df["symbol"].astype(str).str.strip().str.upper() == symbol.upper()]
        if "instrument" in df.columns:
            df = df[df["instrument"].astype(str).str.upper().str.startswith("FUT")]
        if "option_type" in df.columns:
            df = df[df["option_type"].isna() | df["option_type"].astype(str).str.strip().isin(["", "-", "XX", "nan"])]
        frames.append(df)
    if not frames:
        raise ValueError("No usable bhavcopy rows found")
    out = pd.concat(frames, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"], dayfirst=True, format="mixed").dt.normalize()
    out["expiry"] = pd.to_datetime(out["expiry"], dayfirst=True, format="mixed").dt.normalize()
    for c in ["open", "high", "low", "close", "prev_close", "volume", "open_interest"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c].astype(str).str.replace(",", ""), errors="coerce")
        else:
            out[c] = np.nan
    out = out[out["close"] > 0]
    cols = ["date", "expiry", "open", "high", "low", "close", "prev_close", "volume", "open_interest"]
    return out[cols].drop_duplicates(["date", "expiry"], keep="last").sort_values(["date", "expiry"])


def build_continuous(contracts: pd.DataFrame, roll_days_before_expiry: int = 5,
                     roll_rule: str = "oi") -> pd.DataFrame:
    """Near-month continuous series.

    Contracts with ``roll_days_before_expiry`` calendar days or fewer to expiry
    are never used. With ``roll_rule="oi"`` (default) the series moves to the
    next contract as soon as that contract's open interest is larger, which is
    when trading has actually moved there (well before MCX's tender period);
    it never moves back. With ``roll_rule="days"`` it stays on the nearest
    eligible expiry. The daily return is the log change of the active
    contract's own close, so rolls do not create jumps.
    """
    df = contracts.sort_values(["expiry", "date"]).copy()
    # Same-contract previous close: prefer the exchange's value, else the prior row.
    own_prev = df.groupby("expiry")["close"].shift(1)
    df["prev_close"] = df["prev_close"].where(df["prev_close"] > 0, own_prev)
    df["ret"] = np.log(df["close"] / df["prev_close"])

    days_left = (df["expiry"] - df["date"]).dt.days
    eligible = df[days_left > roll_days_before_expiry]
    eligible = eligible.sort_values(["date", "expiry"])
    if roll_rule == "days":
        active = eligible.groupby("date").head(1)
    elif roll_rule == "oi":
        near_two = eligible.groupby("date").head(2)
        oi = near_two["open_interest"].fillna(-1)
        best = near_two.loc[oi.groupby(near_two["date"]).idxmax()]  # ties keep the nearer expiry
        target = best.set_index("date")["expiry"].sort_index().cummax()  # never roll back
        keyed = eligible.set_index(["date", "expiry"])
        keys = pd.MultiIndex.from_arrays([target.index, target.values], names=["date", "expiry"])
        active = keyed.loc[keyed.index.intersection(keys)].reset_index()
    else:
        raise ValueError(f"roll_rule must be 'oi' or 'days', got {roll_rule!r}")

    out = active.set_index("date")[["close", "ret", "volume", "open_interest", "expiry"]].sort_index()
    out.index.name = "date"
    return out


def _parse_number(s: pd.Series) -> pd.Series:
    """Parse numbers like '1,234.5', '12.3K', '1.2M' or '-' (missing)."""
    s = s.astype(str).str.strip().str.replace(",", "")
    mult = s.str[-1].map({"K": 1e3, "M": 1e6, "B": 1e9}).fillna(1.0)
    s = s.where(~s.str[-1].isin(["K", "M", "B"]), s.str[:-1])
    return pd.to_numeric(s, errors="coerce") * mult


def load_continuous_csv(path: str | Path) -> pd.DataFrame:
    """Load a pre-built continuous series.

    Accepts either our own layout (date, close, volume, open_interest[, ret]) or
    an Investing.com "Historical Data" download (Date, Price, Open, High, Low,
    Vol., Change %). A volume or open-interest column with more than 5% gaps is
    dropped rather than allowed to knock rows out of the feature table.
    """
    df = pd.read_csv(path, thousands=",")
    df.columns = [c.strip().lower() for c in df.columns]
    if "price" in df.columns and "close" not in df.columns:  # Investing.com layout
        df = df.rename(columns={"price": "close", "vol.": "volume"})
        df["date"] = pd.to_datetime(df["date"], format="mixed")
        df["close"] = _parse_number(df["close"])
        if "volume" in df.columns:
            df["volume"] = _parse_number(df["volume"])
    df["date"] = pd.to_datetime(df["date"], format="mixed").dt.normalize()
    df = df.dropna(subset=["close"]).drop_duplicates("date").set_index("date").sort_index()
    if "ret" not in df.columns:
        log.warning("No 'ret' column in %s: returns computed from closes include roll jumps", path)
        df["ret"] = np.log(df["close"]).diff()
    for c in ["volume", "open_interest"]:
        if c not in df.columns or df[c].isna().mean() > 0.05 or (df[c] <= 0).mean() > 0.05:
            df[c] = np.nan
        else:
            df[c] = df[c].where(df[c] > 0).ffill()
    return df[["close", "ret", "volume", "open_interest"]]
