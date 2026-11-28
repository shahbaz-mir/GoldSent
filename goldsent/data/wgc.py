"""World Gold Council quarterly India demand (optional).

WGC data needs a free account to download, so this reads a CSV you prepare:

    quarter,release_date,jewellery_t,bar_coin_t
    2023Q4,2024-01-31,265.0,71.2

``release_date`` is the publication date of the Gold Demand Trends report; a
row is only used from the trading day after it.
"""
from __future__ import annotations

import pandas as pd


def load_wgc_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df["release_date"] = pd.to_datetime(df["release_date"]).dt.normalize()
    df = df.set_index("release_date").sort_index()
    df.index.name = "date"
    return df[["jewellery_t", "bar_coin_t"]].astype(float)
