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


_TIME_HEADERS = {"week", "time", "date", "day", "month"}


def read_trends_csv(path) -> pd.DataFrame:
    """One CSV downloaded from trends.google.com (Explore -> download icon).

    Handles the classic layout (``Category: ...`` line, blank line, then
    ``Week,gold price: (India)``) and the newer one that starts straight with the
    header. Values of ``<1`` count as 0.5. Returns one column per search term.

    Weekly rows keep their week-start date. Monthly rows (what the current Trends
    site gives for long windows) are re-stamped to the last day of their month,
    because the value describes the whole month, and a month that has not ended
    yet is dropped. ``features.alignment`` then adds the usual release lag, so a
    month is used only from a week after it ends.
    """
    lines = open(path, encoding="utf-8-sig").read().splitlines()
    start = next((i for i, ln in enumerate(lines)
                  if ln.split(",")[0].strip().strip('"').lower() in _TIME_HEADERS), None)
    if start is None:
        raise ValueError(f"{path}: not a Google Trends CSV (no Week/Time header row)")
    from io import StringIO
    df = pd.read_csv(StringIO("\n".join(lines[start:])))
    time_col = df.columns[0]
    idx = pd.DatetimeIndex(pd.to_datetime(df.pop(time_col).astype(str).str[:10]), name="date").normalize()
    df.index = idx
    df.columns = [c.split(":")[0].strip().strip('"').lower() for c in df.columns]
    df = df.replace("<1", 0.5).apply(pd.to_numeric, errors="coerce")
    df = df.sort_index()
    step = pd.Series(df.index).diff().median()
    if pd.notna(step) and step > pd.Timedelta(days=20):
        df.index = (df.index + pd.offsets.MonthEnd(0)).rename("date")
        df = df[df.index < pd.Timestamp.today().normalize()]
        df.attrs["freq"] = "monthly"
    else:
        df.attrs["freq"] = "weekly"
    return df


def load_trends_csvs(paths) -> pd.DataFrame:
    """Stitch several weekly Trends downloads (overlapping windows) into one index.

    Each search term is chained across files on the overlap, rescaled to 0-100,
    and the terms are averaged into ``value`` (week start dates).
    """
    frames = [read_trends_csv(p) for p in paths]
    freqs = {f.attrs.get("freq") for f in frames}
    if len(freqs) > 1:
        raise ValueError("Some Trends files are weekly and some monthly. Download every window with "
                         "the same length so they all have the same frequency")
    terms = sorted({c for f in frames for c in f.columns})
    series = []
    for term in terms:
        chunks = sorted((f[term].dropna() for f in frames if term in f and f[term].notna().any()),
                        key=lambda s: (s.index.min(), s.index.max()))
        if not chunks:
            continue
        # Drop windows fully inside another one, then chain the rest.
        kept = []
        for c in chunks:
            if kept and c.index.max() <= kept[-1].index.max():
                continue
            kept.append(c)
        s = stitch(kept) if len(kept) > 1 else 100 * kept[0] / kept[0].max()
        series.append(s.rename(term))
    if not series:
        raise ValueError("No search terms found in the Trends files")
    wide = pd.concat(series, axis=1)
    out = pd.DataFrame({"value": wide.mean(axis=1)})
    for term in wide.columns:
        out[f"term_{term}"] = wide[term]
    out.index.name = "date"
    out.attrs["freq"] = freqs.pop()
    log.info("Google Trends (%s): %d rows, %s..%s, terms: %s", out.attrs["freq"], len(out), out.index[0].date(),
             out.index[-1].date(), ", ".join(terms))
    return out
