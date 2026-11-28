"""Point-in-time alignment of source series onto the MCX trading calendar.

The rule from the paper: a value enters the model only once it would have been
publicly available. Each source row gets an *availability date* and is joined
to trading day ``t`` only if that date is on or before ``t`` (an as-of join).
"""
from __future__ import annotations

import pandas as pd

# Release rules, in calendar days after the date stamped on the row.
COT_RELEASE_LAG_DAYS = 4      # Tuesday positions, Friday 15:30 ET release -> usable from Saturday on
TRENDS_RELEASE_LAG_DAYS = 7   # weekly index stamped with week start -> usable from the next week
WGC_RELEASE_LAG_DAYS = 1      # quarterly report -> usable the day after its release date


def asof_align(df: pd.DataFrame, trading_index: pd.DatetimeIndex, lag_days: int = 0,
               max_stale_days: int | None = None) -> pd.DataFrame:
    """Join ``df`` (indexed by observation date) to ``trading_index``.

    Row ``d`` of ``df`` becomes available on ``d + lag_days``; each trading day
    receives the latest row available on or before it. Values older than
    ``max_stale_days`` (measured from availability) are left missing.
    """
    if df is None or df.empty:
        return pd.DataFrame(index=trading_index)
    right = df.sort_index().copy()
    right["_avail"] = right.index + pd.Timedelta(days=lag_days)
    right = right.reset_index(drop=True).sort_values("_avail")
    left = pd.DataFrame({"_t": trading_index})
    tol = pd.Timedelta(days=max_stale_days) if max_stale_days is not None else None
    merged = pd.merge_asof(left, right, left_on="_t", right_on="_avail", direction="backward", tolerance=tol)
    merged = merged.drop(columns=["_avail"]).set_index("_t")
    merged.index = trading_index
    return merged


def asof_value(series: pd.Series, trading_index: pd.DatetimeIndex) -> pd.Series:
    """Unlagged as-of price on each trading day (used only for building targets)."""
    return asof_align(series.to_frame("v"), trading_index, lag_days=0)["v"]
