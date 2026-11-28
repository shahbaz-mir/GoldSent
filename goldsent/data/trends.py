"""Google Trends interest for "gold price" in India (weekly, 0-100).

Google returns weekly data only for windows up to about five years, so longer
periods are fetched in overlapping chunks and rescaled onto one scale using
the overlap. The index is the week start date; ``features.alignment`` makes a
week usable only from the following week.
"""
from __future__ import annotations

import logging
import time

import pandas as pd

log = logging.getLogger(__name__)


def stitch(chunks: list[pd.Series]) -> pd.Series:
    """Chain overlapping chunks onto the scale of the latest chunk, then rescale to 0-100."""
    out = chunks[-1].astype(float)
    for prev in reversed(chunks[:-1]):
        prev = prev.astype(float)
        overlap = prev.index.intersection(out.index)
        if len(overlap) == 0 or prev.loc[overlap].mean() == 0:
            raise ValueError("Trends chunks do not overlap; cannot stitch")
        ratio = out.loc[overlap].mean() / prev.loc[overlap].mean()
        out = pd.concat([prev.loc[prev.index < overlap.min()] * ratio, out])
    return 100 * out / out.max()


def fetch_trends(keyword: str, geo: str, start: str, end: str | None = None,
                 chunk_years: int = 4, overlap_months: int = 6) -> pd.DataFrame:
    try:
        from pytrends.request import TrendReq
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("Install the data extras: pip install 'goldsent[data]'") from e

    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today().normalize()
    start_ts = pd.Timestamp(start)
    py = TrendReq(hl="en-US", tz=-330)
    chunks, lo = [], start_ts
    while True:
        hi = min(lo + pd.DateOffset(years=chunk_years), end_ts)
        py.build_payload([keyword], timeframe=f"{lo:%Y-%m-%d} {hi:%Y-%m-%d}", geo=geo)
        df = py.interest_over_time()
        if not df.empty:
            chunks.append(df[keyword])
        if hi >= end_ts:
            break
        lo = hi - pd.DateOffset(months=overlap_months)
        time.sleep(2)  # Google rate-limits aggressively
    series = stitch(chunks)
    out = series.to_frame("value")
    out.index = pd.DatetimeIndex(out.index).normalize()
    out.index.name = "date"
    return out[~out.index.duplicated(keep="last")]
