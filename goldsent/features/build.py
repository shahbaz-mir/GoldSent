"""Assemble the model feature table (Table II of the paper) from source data.

Everything is put on the MCX trading calendar with point-in-time alignment,
grouped as the paper groups it, and paired with direction targets for each
horizon.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from goldsent.features import alignment as al
from goldsent.features.calendar import india_features, load_india_calendar
from goldsent.features.cross_market import implied_premium, import_parity_gap

log = logging.getLogger(__name__)

# Feature groups. The India-specific block used in the ablation is policy + seasonal + demand.
GROUPS = ["price_mcx", "price_xau", "cross_market", "macro", "policy", "seasonal",
          "demand", "positioning", "news", "social"]
INDIA_GROUPS = ["policy", "seasonal", "demand"]


@dataclass
class RawData:
    """Source tables, each indexed by observation date. Only ``mcx`` and ``xau`` are required."""
    mcx: pd.DataFrame                       # close, ret, volume, open_interest
    xau: pd.DataFrame                       # close (USD/oz)
    usdinr: pd.DataFrame | None = None      # close (INR per USD)
    macro_us: pd.DataFrame | None = None    # dxy, vix, crude (US close)
    macro_fred: pd.DataFrame | None = None  # real_yield_10y
    cot: pd.DataFrame | None = None         # open_interest, mm_long, mm_short (Tuesday dates)
    trends: pd.DataFrame | None = None      # value (week start dates)
    wgc: pd.DataFrame | None = None         # jewellery_t, bar_coin_t (release dates)
    india_monthly: pd.DataFrame | None = None  # india_imports_yoy, india_etf_flow (release dates)
    news_daily: pd.DataFrame | None = None  # score, count on trading days (already cut at the MCX close)
    social_daily: pd.DataFrame | None = None
    lags: dict = field(default_factory=dict)  # xau, usdinr, macro_us, macro_fred (calendar days)


@dataclass
class FeatureSet:
    X: pd.DataFrame
    groups: dict[str, list[str]]
    targets: pd.DataFrame
    meta: pd.DataFrame   # columns used for subset reporting: festival, mcx_vol

    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.X.to_parquet(d / "features.parquet")
        self.targets.to_parquet(d / "targets.parquet")
        self.meta.to_parquet(d / "meta.parquet")
        (d / "groups.json").write_text(json.dumps(self.groups, indent=2))

    @classmethod
    def load(cls, directory: str | Path) -> "FeatureSet":
        d = Path(directory)
        if not (d / "features.parquet").exists():
            raise FileNotFoundError(f"No feature table in {d.resolve()}; run `goldsent build` first")
        return cls(
            X=pd.read_parquet(d / "features.parquet"),
            groups=json.loads((d / "groups.json").read_text()),
            targets=pd.read_parquet(d / "targets.parquet"),
            meta=pd.read_parquet(d / "meta.parquet"),
        )


def _logdiff(s: pd.Series, periods: int = 1) -> pd.Series:
    return np.log(s).diff(periods)


def build_features(raw: RawData, cfg: dict, calendar_path: str | None = None) -> FeatureSet:
    fcfg = cfg["features"]
    lags = {"xau": 0, "usdinr": 1, "macro_us": 1, "macro_fred": 1, **raw.lags}
    mcx = raw.mcx.sort_index()
    idx = pd.DatetimeIndex(mcx.index, name="date")
    vol_w = fcfg["vol_window"]
    blocks: dict[str, pd.DataFrame] = {}
    prem = None

    # --- Price: MCX (same-contract returns, so rolls do not jump)
    ret = mcx["ret"]
    blocks["price_mcx"] = pd.DataFrame({
        "mcx_ret": ret,
        "mcx_ret_5": ret.rolling(5).sum(),
        "mcx_vol": ret.rolling(vol_w).std(),
        "mcx_volume_chg": _logdiff(mcx["volume"].where(mcx["volume"] > 0)),
        "mcx_oi_chg": _logdiff(mcx["open_interest"].where(mcx["open_interest"] > 0)),
    }, index=idx)

    # --- Price: XAUUSD, aligned with its availability lag
    xau = al.asof_align(raw.xau[["close"]], idx, lags["xau"])["close"]
    xau_ret = _logdiff(xau)
    blocks["price_xau"] = pd.DataFrame({
        "xau_ret": xau_ret,
        "xau_ret_5": xau_ret.rolling(5).sum(),
        "xau_vol": xau_ret.rolling(vol_w).std(),
    }, index=idx)

    # --- Cross-market: USD/INR and the implied domestic premium (Eq. 1)
    if raw.usdinr is not None:
        fx = al.asof_align(raw.usdinr[["close"]], idx, lags["usdinr"])["close"]
        prem = implied_premium(mcx["close"], fx, xau)
        blocks["cross_market"] = pd.DataFrame({
            "usdinr_ret": _logdiff(fx),
            "premium": prem,
            "premium_chg": prem.diff(),
        }, index=idx)

    # --- Macro: DXY, VIX, crude (US close) and the 10y real yield (FRED)
    macro = []
    if raw.macro_us is not None:
        m = al.asof_align(raw.macro_us, idx, lags["macro_us"])
        cols = {}
        if "dxy" in m:
            cols["dxy_ret"] = _logdiff(m["dxy"])
        if "vix" in m:
            cols["vix_log"] = np.log(m["vix"])
            cols["vix_chg"] = _logdiff(m["vix"])
        if "crude" in m:
            cols["crude_ret"] = _logdiff(m["crude"].where(m["crude"] > 0))
        macro.append(pd.DataFrame(cols, index=idx))
    if raw.macro_fred is not None and "real_yield_10y" in raw.macro_fred:
        ry = raw.macro_fred[["real_yield_10y"]].dropna()
        ry = al.asof_align(ry, idx, lags["macro_fred"])["real_yield_10y"]
        macro.append(pd.DataFrame({"real_yield": ry, "real_yield_chg": ry.diff()}, index=idx))
    if macro:
        blocks["macro"] = pd.concat(macro, axis=1)

    # --- Policy and seasonal
    cal = load_india_calendar(calendar_path)
    blocks["policy"], blocks["seasonal"] = india_features(
        idx, cal, fcfg["festival_window"], fcfg["duty_change_window"])

    # --- Demand: local premium over import parity (daily), Google Trends (weekly),
    #     India imports and ETF flows (monthly) and WGC (quarterly)
    demand = []
    if prem is not None:
        gap = import_parity_gap(prem, blocks["policy"]["duty_rate"])
        demand.append(pd.DataFrame({"parity_gap": gap, "parity_gap_chg5": gap.diff(5)}, index=idx))
    if raw.trends is not None:
        tr = raw.trends[["value"]].astype(float).copy()
        tr["trends_chg"] = tr["value"].diff() / 100.0
        tr["trends"] = tr.pop("value") / 100.0
        demand.append(al.asof_align(tr, idx, al.TRENDS_RELEASE_LAG_DAYS))
    if raw.wgc is not None:
        w = raw.wgc.sort_index()
        w = pd.DataFrame({
            "wgc_jewellery_yoy": _logdiff(w["jewellery_t"], 4),
            "wgc_barcoin_yoy": _logdiff(w["bar_coin_t"], 4),
        })
        demand.append(al.asof_align(w, idx, al.WGC_RELEASE_LAG_DAYS))
    if raw.india_monthly is not None and not raw.india_monthly.empty:
        demand.append(al.asof_align(raw.india_monthly, idx, 0))
    if demand:
        blocks["demand"] = pd.concat(demand, axis=1)

    # --- Positioning: managed-money net long share of open interest (COMEX gold)
    if raw.cot is not None:
        c = raw.cot.sort_index()
        net = (c["mm_long"] - c["mm_short"]) / c["open_interest"]
        cot = pd.DataFrame({"cot_net_share": net, "cot_net_chg": net.diff()})
        blocks["positioning"] = al.asof_align(cot, idx, al.COT_RELEASE_LAG_DAYS)

    # --- Text sentiment (already aggregated to trading days before the MCX close)
    for name, df in [("news", raw.news_daily), ("social", raw.social_daily)]:
        if df is not None:
            blocks[name] = text_features(name, df.reindex(idx), cfg["features"].get("text_columns"))

    # --- Assemble, drop empty columns, record groups
    groups: dict[str, list[str]] = {}
    frames = []
    for g in GROUPS:
        if g not in blocks:
            continue
        b = blocks[g].replace([np.inf, -np.inf], np.nan).dropna(axis=1, how="all")
        if b.shape[1]:
            groups[g] = list(b.columns)
            frames.append(b)
    X = pd.concat(frames, axis=1)

    targets = make_targets(mcx["ret"], raw.xau["close"], idx, cfg["target"]["horizons"])
    meta = pd.DataFrame({
        "festival": ((blocks["seasonal"]["dhanteras_window"] + blocks["seasonal"]["akshaya_window"]) > 0).astype(float),
        "mcx_vol": blocks["price_mcx"]["mcx_vol"],
    }, index=idx)

    first_valid = X.apply(lambda s: s.first_valid_index())
    keep = X.notna().all(axis=1)
    if not keep.any():
        raise ValueError(f"No rows with every feature present. First valid dates:\n{first_valid}")
    start = keep.idxmax()
    log.info("Feature table starts %s (latest-starting column: %s)", start.date(), first_valid.idxmax())
    X = X.loc[keep]
    return FeatureSet(X=X, groups=groups, targets=targets.loc[X.index], meta=meta.loc[X.index])


def text_features(name: str, d: pd.DataFrame, keep: list[str] | None = None) -> pd.DataFrame:
    """Daily text features; every rolling window looks only backwards.

    ``keep`` limits the output to these features (names without the ``news_``
    prefix, e.g. ``["score", "gold_dir"]``); None keeps all of them.
    """
    score = d["score"].fillna(0.0)
    log_count = np.log1p(d["count"].fillna(0.0))
    roll = log_count.rolling(20, min_periods=5)
    cols = {
        f"{name}_score": score,
        f"{name}_log_count": log_count,
        f"{name}_score_5d": score.rolling(5, min_periods=1).mean(),
        f"{name}_count_z": ((log_count - roll.mean()) / roll.std()).replace([np.inf, -np.inf], np.nan).fillna(0.0),
    }
    if "score_std" in d:
        cols[f"{name}_score_std"] = d["score_std"].fillna(0.0)
    if "gold_score" in d:
        cols[f"{name}_gold_score"] = d["gold_score"].fillna(0.0)
        cols[f"{name}_gold_dir"] = d["gold_dir"].fillna(0.0)
        cols[f"{name}_gold_dir_5d"] = d["gold_dir"].fillna(0.0).rolling(5, min_periods=1).mean()
    if keep:
        wanted = {f"{name}_{k}" for k in keep}
        cols = {k: v for k, v in cols.items() if k in wanted} or cols  # fall back if none exist
    return pd.DataFrame(cols, index=d.index)


def make_targets(mcx_ret: pd.Series, xau_close: pd.Series, idx: pd.DatetimeIndex,
                 horizons: list[int]) -> pd.DataFrame:
    """Direction targets.

    MCX (primary): sign of the roll-adjusted log return from close t to close t+h.
    XAUUSD (secondary): sign of the log return from the first XAU print after the
    MCX close of day t (the next trading day's print) to h trading days later,
    so the target never overlaps information already in the features.
    """
    cum = mcx_ret.reindex(idx).fillna(0.0).cumsum()
    xau = al.asof_value(xau_close, idx)
    out = {}
    for h in horizons:
        fwd = cum.shift(-h) - cum
        out[f"fwd_mcx_{h}"] = fwd
        out[f"y_mcx_{h}"] = (fwd > 0).astype(float).where(fwd.notna())
        fx = np.log(xau.shift(-(h + 1)) / xau.shift(-1))
        out[f"fwd_xauusd_{h}"] = fx
        out[f"y_xauusd_{h}"] = (fx > 0).astype(float).where(fx.notna())
    return pd.DataFrame(out, index=idx)
