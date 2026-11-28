"""Synthetic source data with the same schemas as the real loaders.

Used by the tests and by ``goldsent demo`` so the whole pipeline can run without
network access or data downloads. The numbers are made up: a weak signal is
planted in the news and COT series so the models have something to find. Never
report results computed on this data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from goldsent.features.build import RawData


def make_synthetic_raw(start: str = "2015-01-01", end: str = "2024-12-31", seed: int = 0,
                       signal: float = 0.3) -> RawData:
    rng = np.random.default_rng(seed)
    us_days = pd.bdate_range(start, end)
    n = len(us_days)

    # News sentiment leads the next day's global gold move a little.
    news_score = np.clip(rng.normal(0, 0.35, n), -1, 1)
    shock = rng.normal(0, 0.009, n)
    xau_ret = 0.0002 + shock
    xau_ret[1:] += signal * 0.009 * news_score[:-1]
    xau = pd.Series(1200 * np.exp(np.cumsum(xau_ret)), index=us_days)

    fx_ret = rng.normal(0.0001, 0.003, n)
    usdinr = pd.Series(65 * np.exp(np.cumsum(fx_ret)), index=us_days)

    # MCX trades on Indian trading days: drop a few random weekdays as holidays.
    holidays = rng.choice(n, size=n // 40, replace=False)
    mcx_days = us_days.delete(np.sort(holidays))
    duty = pd.Series(0.10, index=us_days)
    duty[us_days >= "2019-07-05"] = 0.12875
    duty[us_days >= "2021-02-02"] = 0.1075
    duty[us_days >= "2022-07-01"] = 0.15
    duty[us_days >= "2024-07-23"] = 0.06
    prem_noise = pd.Series(np.cumsum(rng.normal(0, 0.0008, n)) * 0.2, index=us_days)
    fair = xau * usdinr * 10 / 31.1035 * (1 + duty + prem_noise)
    # MCX closes before the US close, so it sees only part of the same-day move.
    mcx_close = (0.6 * fair + 0.4 * fair.shift(1).bfill()).reindex(mcx_days)
    mcx = pd.DataFrame({
        "close": mcx_close,
        "ret": np.log(mcx_close).diff(),
        "volume": rng.integers(5_000, 20_000, len(mcx_days)).astype(float),
        "open_interest": rng.integers(8_000, 15_000, len(mcx_days)).astype(float),
    }, index=mcx_days)
    mcx.index.name = "date"

    macro_us = pd.DataFrame({
        "dxy": 95 * np.exp(np.cumsum(rng.normal(0, 0.004, n))),
        "vix": np.clip(15 + np.cumsum(rng.normal(0, 0.8, n)) * 0.1 + rng.normal(0, 2, n), 9, 80),
        "crude": 60 * np.exp(np.cumsum(rng.normal(0, 0.02, n))),
    }, index=us_days)
    macro_fred = pd.DataFrame({"real_yield_10y": 0.5 + np.cumsum(rng.normal(0, 0.03, n))}, index=us_days)

    tuesdays = pd.date_range(start, end, freq="W-TUE")
    mm_net = np.clip(0.2 + np.cumsum(rng.normal(0, 0.02, len(tuesdays))), -0.3, 0.6)
    oi = rng.integers(400_000, 600_000, len(tuesdays)).astype(float)
    cot = pd.DataFrame({"open_interest": oi, "mm_long": oi * (0.3 + mm_net / 2),
                        "mm_short": oi * (0.3 - mm_net / 2)}, index=tuesdays)

    sundays = pd.date_range(start, end, freq="W-SUN")
    trends = pd.DataFrame({"value": np.clip(40 + rng.normal(0, 10, len(sundays)), 0, 100)}, index=sundays)

    news_daily = pd.DataFrame({
        "score": pd.Series(news_score, index=us_days).reindex(mcx_days).values,
        "count": rng.poisson(30, len(mcx_days)).astype(float),
    }, index=mcx_days)
    social_daily = pd.DataFrame({
        "score": np.clip(0.5 * news_daily["score"].values + rng.normal(0, 0.4, len(mcx_days)), -1, 1),
        "count": rng.poisson(12, len(mcx_days)).astype(float),
    }, index=mcx_days)

    for df in (macro_us, macro_fred, cot, trends):
        df.index.name = "date"
    return RawData(
        mcx=mcx, xau=xau.to_frame("close"), usdinr=usdinr.to_frame("close"),
        macro_us=macro_us, macro_fred=macro_fred, cot=cot, trends=trends,
        news_daily=news_daily, social_daily=social_daily,
        lags={"xau": 1, "usdinr": 1, "macro_us": 1, "macro_fred": 1},
    )
