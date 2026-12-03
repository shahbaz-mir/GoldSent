"""Forward test: freeze trained models today, score them on days that have not happened yet.

Every past day has already been looked at in earlier runs, so a truly fresh test can
only use the future. ``freeze`` trains the pre-registered models on all labelled data
(the last ``val_months`` as the early-stopping block, as in walk-forward) and saves
them with their scalers. Weeks or months later, after fetching fresh data and
rebuilding the feature table, ``forward`` applies the frozen models, unchanged, to the
days after the freeze date and scores them. Nothing is refitted.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pickle
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from goldsent.evaluation.metrics import classification_metrics
from goldsent.evaluation.runner import _md_table, make_model, prereg_tests
from goldsent.features.build import FeatureSet
from goldsent.models.base import prepare_fold
from goldsent.models.registry import ModelSpec

log = logging.getLogger(__name__)

BUNDLE = "frozen_models.pkl"


def _git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parent, timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001 - informational only
        return None


def _past_return(fs: FeatureSet, h: int) -> pd.Series:
    return fs.X["mcx_ret"].rolling(h).sum()


def freeze(fs: FeatureSet, specs: list[ModelSpec], cfg: dict, out_dir: str | Path,
           horizons: list[int] | None = None) -> dict:
    horizons = horizons or cfg["target"]["horizons"]
    specs = [s.available(fs.groups) for s in specs if s.runnable(fs.groups)]
    specs = [s for s in specs if s.groups]
    seq_len, val_months = cfg["model"]["seq_len"], cfg["evaluation"]["val_months"]
    dates, pos = fs.X.index, np.arange(len(fs.X))
    entries = {}
    for h in horizons:
        y = fs.targets[f"y_mcx_{h}"]
        last_labelled = y.last_valid_index()
        val_start = last_labelled - pd.DateOffset(months=val_months)
        train = pos[dates <= val_start][:-h]
        val = pos[(dates > val_start) & (dates <= last_labelled)]
        for spec in specs:
            d = prepare_fold(fs.X, y, fs.groups, list(spec.groups), train, val, np.array([], dtype=int),
                             seq_len, _past_return(fs, h))
            log.info("Freezing %s h=%d (train %d days, validation %d days)", spec.name, h, len(d.train), len(d.val))
            model = make_model(spec, cfg).fit(d)
            entries[(h, spec.name)] = {"spec": spec, "model": model, "scaler": d.scaler,
                                       "groups": {g: list(fs.groups[g]) for g in spec.groups}}
    cfg_text = json.dumps(cfg, sort_keys=True, default=str)
    meta = {
        "frozen_at": pd.Timestamp.now().isoformat(timespec="seconds"),
        "cutoff": str(dates[-1].date()),
        "first_day": str(dates[0].date()),
        "horizons": horizons,
        "models": [s.name for s in specs],
        "groups": {s.name: list(s.groups) for s in specs},
        "seq_len": seq_len,
        "git_commit": _git_commit(),
        "config_sha256": hashlib.sha256(cfg_text.encode()).hexdigest(),
    }
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / BUNDLE, "wb") as f:
        pickle.dump({"meta": meta, "entries": entries}, f)
    (out / "freeze.json").write_text(json.dumps(meta, indent=2))
    return meta


def forward(fs: FeatureSet, frozen_dir: str | Path, out_dir: str | Path | None = None,
            alpha: float = 0.05) -> dict:
    frozen_dir = Path(frozen_dir)
    with open(frozen_dir / BUNDLE, "rb") as f:
        bundle = pickle.load(f)
    meta, entries = bundle["meta"], bundle["entries"]
    cutoff = pd.Timestamp(meta["cutoff"])
    dates = fs.X.index
    seq_len = meta["seq_len"]
    rows = np.arange(len(dates))[(dates > cutoff)]
    rows = rows[rows >= seq_len - 1]
    if len(rows) == 0:
        raise FileNotFoundError(
            f"The feature table ends {dates[-1].date()}, which is not after the freeze date {cutoff.date()}. "
            "Fetch fresh data and run `goldsent build` first")

    warnings = _stale_columns(fs, cutoff, rows)
    pred_rows = []
    for (h, name), e in entries.items():
        missing = [c for cols in e["groups"].values() for c in cols if c not in fs.X.columns]
        if missing:
            raise ValueError(f"The new feature table lacks columns the frozen {name} model uses: {missing}")
        y = fs.targets[f"y_mcx_{h}"]
        d = prepare_fold(fs.X, y, e["groups"], list(e["spec"].groups), np.array([], dtype=int),
                         np.array([], dtype=int), rows, seq_len, _past_return(fs, h), scaler=e["scaler"])
        model = e["model"]
        if hasattr(model, "restore"):
            model.restore(d)
        pred_rows.append(pd.DataFrame({"date": dates[rows], "target": "mcx", "horizon": h, "model": name,
                                       "y": d.y[rows], "prob": model.predict_proba(d, rows)}))
    preds = pd.concat(pred_rows, ignore_index=True)
    scored = preds.dropna(subset=["y"])

    metric_rows = []
    for (h, name), g in scored.groupby(["horizon", "model"]):
        m = classification_metrics(g["y"].to_numpy(), g["prob"].to_numpy(), horizon=int(h))
        metric_rows.append({"horizon": h, "model": name, **m})
    metrics = pd.DataFrame(metric_rows)
    pre = prereg_tests(scored, alpha) if not scored.empty else pd.DataFrame()
    latest = preds[preds["date"] == preds["date"].max()][["date", "horizon", "model", "prob"]]

    result = {"meta": meta, "predictions": preds, "metrics": metrics, "prereg": pre,
              "latest": latest, "warnings": warnings}
    if out_dir:
        _write(result, Path(out_dir))
    return result


def _stale_columns(fs: FeatureSet, cutoff: pd.Timestamp, rows: np.ndarray) -> list[str]:
    """Columns that varied before the freeze but are flat afterwards: usually a source not refreshed."""
    before, after = fs.X[fs.X.index <= cutoff].tail(250), fs.X.iloc[rows]
    if len(after) < 5:
        return []
    flat = [c for c in fs.X.columns if before[c].std() > 0 and after[c].std() == 0
            and not set(np.unique(before[c].dropna())) <= {0.0, 1.0}]  # event dummies can be flat for weeks
    for c in flat:
        log.warning("Column %s has not changed since the freeze date. Was its source refreshed?", c)
    return flat


def _write(r: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    r["predictions"].to_csv(out / "forward_predictions.csv", index=False)
    r["metrics"].to_csv(out / "forward_metrics.csv", index=False)
    if not r["prereg"].empty:
        r["prereg"].to_csv(out / "forward_prereg_tests.csv", index=False)
    meta, scored = r["meta"], r["predictions"].dropna(subset=["y"])
    n_days = scored.groupby("horizon")["date"].nunique().to_dict()
    parts = ["# GoldSent forward test", "",
             f"Models frozen on {meta['frozen_at']} with data up to **{meta['cutoff']}** "
             f"(code {meta.get('git_commit') or 'unknown'}). Nothing has been refitted since. "
             "Only days after the freeze date are scored.", "",
             "Scored days per horizon: " + (", ".join(f"{h}-day: {n}" for h, n in sorted(n_days.items())) or "none yet")
             + ". A few months of days can only show a large effect: with 120 days a balanced accuracy "
             "needs to be about 0.09 above 0.5 before it stands out from chance.", ""]
    if r["warnings"]:
        parts += ["**Check your data:** these inputs have not changed since the freeze date, so their source "
                  "was probably not refreshed: " + ", ".join(r["warnings"]), ""]
    if not r["prereg"].empty:
        parts += ["## Pre-registered test on the forward days", "",
                  _md_table(r["prereg"].drop(columns=["target"]), floatfmt="{:.4f}"), ""]
    if not r["metrics"].empty:
        keep = [c for c in ["horizon", "model", "n", "balanced_accuracy", "mcc", "brier", "pt_hac_pvalue"]
                if c in r["metrics"]]
        parts += ["## Forward metrics", "", _md_table(r["metrics"][keep].sort_values(["horizon", "brier"])), ""]
    parts += ["## Latest forecasts (probability that MCX gold closes higher after h days)", "",
              _md_table(r["latest"].assign(date=r["latest"]["date"].dt.date.astype(str))), ""]
    (out / "forward_report.md").write_text("\n".join(parts))
