import numpy as np
import pandas as pd
import pytest

from goldsent.config import load_config
from goldsent.data.synthetic import make_synthetic_raw
from goldsent.features import alignment as al
from goldsent.features.build import build_features, make_targets
from goldsent.features.calendar import window_after, window_before
from goldsent.features.cross_market import implied_premium


def test_asof_lag_zero_and_one():
    idx = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-05"])
    src = pd.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]},
                       index=pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03", "2024-01-04"]))
    same_day = al.asof_align(src, idx, 0)["v"].tolist()
    assert same_day == [1.0, 2.0, 3.0, 4.0]   # Jan 5 sees the Jan 4 value
    next_day = al.asof_align(src, idx, 1)["v"].tolist()
    assert np.isnan(next_day[0]) and next_day[1:] == [1.0, 2.0, 4.0]


def test_cot_tuesday_positions_used_from_monday():
    idx = pd.bdate_range("2024-03-04", "2024-03-15")  # Mon 4th .. Fri 15th
    cot = pd.DataFrame({"x": [10.0]}, index=pd.DatetimeIndex(["2024-03-05"]))  # Tuesday
    out = al.asof_align(cot, idx, al.COT_RELEASE_LAG_DAYS)["x"]
    assert out.loc[:"2024-03-08"].isna().all()       # not usable through Friday's MCX close
    assert out.loc["2024-03-11"] == 10.0             # usable from Monday


def test_implied_premium():
    # 1 oz = 31.1035 g. At 83 INR/USD and 2000 USD/oz, parity is 2000*83/31.1035*10 INR per 10 g.
    parity = 2000 * 83 / 31.1035 * 10
    p = implied_premium(pd.Series([parity * 1.06]), pd.Series([83.0]), pd.Series([2000.0]))
    assert p.iloc[0] == pytest.approx(0.06)


def test_festival_window_on_holiday_maps_to_previous_trading_day():
    idx = pd.bdate_range("2024-10-21", "2024-11-08")
    w = window_before(idx, ["2024-11-02"], 5)       # Saturday
    assert w.sum() == 5
    assert w.loc["2024-11-01"] == 1 and w.loc["2024-10-28"] == 1 and w.loc["2024-10-25"] == 0
    a = window_after(idx, ["2024-10-26"], 2)          # Saturday -> Mon, Tue
    assert a[a == 1].index.tolist() == [pd.Timestamp("2024-10-28"), pd.Timestamp("2024-10-29")]


def test_targets():
    idx = pd.bdate_range("2024-01-01", periods=6)
    ret = pd.Series([0.0, 0.01, -0.02, 0.005, 0.005, 0.01], index=idx)
    xau = pd.Series([100, 101, 99, 100, 102, 101.0], index=idx)
    t = make_targets(ret, xau, idx, [1, 2])
    assert t["fwd_mcx_1"].iloc[0] == pytest.approx(0.01)
    assert t["y_mcx_2"].iloc[1] == 0.0                # -0.02 + 0.005 < 0
    assert np.isnan(t["y_mcx_1"].iloc[-1])
    # XAU target for day 0 runs from the day-1 print to the day-2 print
    assert t["fwd_xauusd_1"].iloc[0] == pytest.approx(np.log(99 / 101))


def test_no_lookahead_when_future_data_changes():
    """Changing every source after a date must not change any feature on or before it."""
    cfg = load_config()
    raw = make_synthetic_raw("2018-01-01", "2020-12-31", seed=1)
    base = build_features(raw, cfg).X
    cut = pd.Timestamp("2020-06-15")

    raw2 = make_synthetic_raw("2018-01-01", "2020-12-31", seed=1)
    rng = np.random.default_rng(5)
    for name in ["mcx", "xau", "usdinr", "macro_us", "macro_fred", "cot", "trends", "news_daily", "social_daily"]:
        df = getattr(raw2, name)
        future = df.index > cut
        num = df.select_dtypes("number").columns
        df.loc[future, num] = df.loc[future, num] * rng.uniform(0.5, 1.5, (future.sum(), len(num)))
    changed = build_features(raw2, cfg).X
    pd.testing.assert_frame_equal(base.loc[:cut], changed.loc[:cut])
    assert not base.loc[cut + pd.Timedelta(days=1):].equals(changed.loc[cut + pd.Timedelta(days=1):])


def test_build_features_groups_and_shapes():
    cfg = load_config()
    fs = build_features(make_synthetic_raw("2018-01-01", "2020-12-31"), cfg)
    assert set(fs.groups) == {"price_mcx", "price_xau", "cross_market", "macro", "policy", "seasonal",
                              "demand", "positioning", "news", "social"}
    assert fs.X.notna().all().all()
    assert len(fs.targets) == len(fs.X) == len(fs.meta)
    assert {"y_mcx_1", "y_mcx_3", "y_mcx_7", "y_xauusd_1"} <= set(fs.targets.columns)


def test_build_without_optional_sources():
    cfg = load_config()
    raw = make_synthetic_raw("2018-01-01", "2020-12-31")
    raw.cot = raw.trends = raw.news_daily = raw.social_daily = raw.macro_us = raw.macro_fred = None
    fs = build_features(raw, cfg)
    # demand stays: the import-parity gap only needs MCX, gold and USD/INR
    assert set(fs.groups) == {"price_mcx", "price_xau", "cross_market", "policy", "seasonal", "demand"}
    assert fs.groups["demand"] == ["parity_gap", "parity_gap_chg5"]
