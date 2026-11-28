"""Read and write source tables as parquet files under the configured data dirs."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from goldsent.config import path


def save(df: pd.DataFrame, name: str, cfg: dict, kind: str = "raw") -> Path:
    out = path(cfg, kind) / f"{name}.parquet"
    df.to_parquet(out)
    return out


def load(name: str, cfg: dict, kind: str = "raw") -> pd.DataFrame | None:
    p = Path(cfg["paths"][kind]) / f"{name}.parquet"
    if not p.exists():
        return None
    return pd.read_parquet(p)


def to_date_index(df: pd.DataFrame, col: str = "date") -> pd.DataFrame:
    """Set a tz-naive, normalised DatetimeIndex named ``date`` and sort it."""
    df = df.copy()
    idx = pd.DatetimeIndex(pd.to_datetime(df.pop(col)))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    df.index.name = "date"
    return df[~df.index.duplicated(keep="last")].sort_index()
