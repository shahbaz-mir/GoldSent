"""Monthly India gold demand indicators from a CSV you prepare (optional).

    month,release_date,gold_imports_usd_mn,etf_flow_inr_cr
    2015-01,2015-02-16,1520.4,-79.0

* ``gold_imports_usd_mn``: India's gold imports for the month in USD million
  (Ministry of Commerce monthly trade release, or tradestat.commerce.gov.in, HS 7108).
* ``etf_flow_inr_cr``: net inflow into Indian gold ETFs for the month in INR crore
  (AMFI monthly data, or the World Gold Council's ETF flow sheet).

Either column may be missing or blank. ``release_date`` is when the number was
published; leave it blank and the row is only used from 45 days after the end of
the month, which is later than both releases normally come out. Start the file a
year before ``period.start``: the import feature is a 12-month change.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_RELEASE_DAYS = 45
COLUMNS = ["gold_imports_usd_mn", "etf_flow_inr_cr"]


def load_india_monthly_csv(path: str) -> pd.DataFrame:
    """Known columns plus ``release_date``, indexed by month (a monthly PeriodIndex)."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    if "month" not in df:
        raise ValueError(f"{path}: needs a 'month' column (e.g. 2015-01)")
    cols = [c for c in COLUMNS if c in df]
    if not cols:
        raise ValueError(f"{path}: none of the columns {COLUMNS} found")
    month = pd.PeriodIndex(pd.to_datetime(df["month"].astype(str)), freq="M")
    default = pd.Series(month.to_timestamp(how="start") + pd.offsets.MonthEnd(0)
                        + pd.Timedelta(days=DEFAULT_RELEASE_DAYS), index=df.index)
    rel = pd.to_datetime(df["release_date"], errors="coerce") if "release_date" in df else pd.Series(pd.NaT, index=df.index)
    out = df[cols].apply(pd.to_numeric, errors="coerce")
    out["release_date"] = rel.fillna(default).dt.normalize()
    out.index = month
    out.index.name = "month"
    return out[~out.index.duplicated(keep="last")].sort_index()


def monthly_features(df: pd.DataFrame) -> pd.DataFrame:
    """12-month change in imports and ETF flow scaled by its typical size, indexed by release date."""
    full = df.reindex(pd.period_range(df.index.min(), df.index.max(), freq="M"))
    cols = {}
    if "gold_imports_usd_mn" in full and full["gold_imports_usd_mn"].notna().any():
        imp = full["gold_imports_usd_mn"].where(full["gold_imports_usd_mn"] > 0)
        cols["india_imports_yoy"] = np.log(imp).diff(12)
    if "etf_flow_inr_cr" in full and full["etf_flow_inr_cr"].notna().any():
        f = full["etf_flow_inr_cr"]
        scale = f.abs().rolling(12, min_periods=6).mean().shift(1)
        cols["india_etf_flow"] = (f / scale).clip(-5, 5)
    out = pd.DataFrame(cols, index=full.index)
    out.index = pd.DatetimeIndex(full["release_date"], name="date")
    return out[out.index.notna()].sort_index()
