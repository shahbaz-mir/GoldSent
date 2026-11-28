"""India policy and seasonal event features on the trading calendar."""
from __future__ import annotations

from importlib import resources

import numpy as np
import pandas as pd
import yaml


def load_india_calendar(path: str | None = None) -> dict:
    if path:
        with open(path) as f:
            return yaml.safe_load(f)
    with resources.files("goldsent.reference").joinpath("india_calendar.yaml").open() as f:
        return yaml.safe_load(f)


def window_before(trading_index: pd.DatetimeIndex, event_dates, window: int) -> pd.Series:
    """1 on the ``window`` trading days up to and including each event.

    An event on a non-trading day is mapped to the last trading day before it.
    """
    out = np.zeros(len(trading_index), dtype=float)
    for d in pd.to_datetime(list(event_dates)):
        pos = trading_index.searchsorted(d, side="right") - 1
        if pos < 0 or d - trading_index[pos] > pd.Timedelta(days=7):
            continue
        out[max(0, pos - window + 1): pos + 1] = 1.0
    return pd.Series(out, index=trading_index)


def window_after(trading_index: pd.DatetimeIndex, event_dates, window: int) -> pd.Series:
    """1 on the first ``window`` trading days on or after each event."""
    out = np.zeros(len(trading_index), dtype=float)
    for d in pd.to_datetime(list(event_dates)):
        pos = trading_index.searchsorted(d, side="left")
        if pos >= len(trading_index):
            continue
        out[pos: pos + window] = 1.0
    return pd.Series(out, index=trading_index)


def event_day(trading_index: pd.DatetimeIndex, event_dates) -> pd.Series:
    days = set(pd.to_datetime(list(event_dates)).normalize())
    return pd.Series([1.0 if d in days else 0.0 for d in trading_index], index=trading_index)


def india_features(trading_index: pd.DatetimeIndex, cal: dict, festival_window: int = 5,
                   duty_change_window: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (policy, seasonal) feature frames."""
    duty = pd.DataFrame(cal["import_duty"])
    duty["date"] = pd.to_datetime(duty["date"])
    duty_series = duty.set_index("date")["rate"].sort_index()
    duty_rate = duty_series.reindex(trading_index, method="ffill")

    policy = pd.DataFrame({
        "duty_rate": duty_rate,
        "duty_change_window": window_after(trading_index, duty_series.index[1:], duty_change_window),
        "rbi_mpc_day": event_day(trading_index, cal["rbi_mpc"]),
    }, index=trading_index)

    seasonal = pd.DataFrame({
        "dhanteras_window": window_before(trading_index, cal["dhanteras"], festival_window),
        "akshaya_window": window_before(trading_index, cal["akshaya_tritiya"], festival_window),
        "wedding_season": trading_index.month.isin(cal["wedding_months"]).astype(float),
    }, index=trading_index)
    return policy, seasonal
