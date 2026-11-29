"""Run benchmarks and ablations under walk-forward evaluation and write a report."""
from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from goldsent.evaluation.metrics import classification_metrics, diebold_mariano
from goldsent.evaluation.walk_forward import walk_forward_splits
from goldsent.features.build import FeatureSet
from goldsent.models.base import Model, prepare_fold
from goldsent.models.baselines import NaiveMajority, NaivePrevious, TreeModel
from goldsent.models.registry import ModelSpec

log = logging.getLogger(__name__)

DM_REFERENCES = ["naive_prev", "price_only"]


def make_model(spec: ModelSpec, cfg: dict) -> Model:
    mcfg = cfg["model"]
    if spec.arch == "naive_prev":
        return NaivePrevious()
    if spec.arch == "naive_majority":
        return NaiveMajority()
    if spec.arch == "tree":
        t = mcfg.get("tree", {})
        return TreeModel(max_iter=t.get("max_iter", 300), learning_rate=t.get("learning_rate", 0.03),
                         max_depths=tuple(t.get("max_depths", (2, 3))),
                         min_samples_leaf=t.get("min_samples_leaf", 50), seed=mcfg["seed"])
    from goldsent.models.neural import NeuralModel
    return NeuralModel(spec.arch, **mcfg)


def run_experiment(fs: FeatureSet, specs: list[ModelSpec], cfg: dict,
                   targets: list[str] | None = None, horizons: list[int] | None = None,
                   out_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    ecfg, mcfg = cfg["evaluation"], cfg["model"]
    targets = targets or [cfg["target"]["market"]]
    horizons = horizons or cfg["target"]["horizons"]
    dates = fs.X.index
    skipped = [s.name for s in specs if not s.runnable(fs.groups)]
    if skipped:
        log.warning("Skipping models whose defining data is missing: %s", ", ".join(skipped))
    specs = [s.available(fs.groups) for s in specs if s.runnable(fs.groups)]
    specs = [s for s in specs if s.groups]
    pred_rows, attn_rows = [], []

    for market in targets:
        base_ret = fs.X["mcx_ret"] if market == "mcx" else fs.X["xau_ret"]
        for h in horizons:
            y = fs.targets[f"y_{market}_{h}"]
            past = base_ret.rolling(h).sum()
            folds = walk_forward_splits(dates, h, ecfg["initial_train_years"], ecfg["val_months"],
                                        ecfg["test_months"], ecfg["step_months"])
            log.info("%s h=%d: %d folds, first %s", market, h, len(folds), folds[0].describe(dates))
            for fold in folds:
                vol_thr = fs.meta["mcx_vol"].iloc[fold.train].quantile(ecfg["high_vol_quantile"])
                for spec in specs:
                    t0 = time.time()
                    d = prepare_fold(fs.X, y, fs.groups, list(spec.groups), fold.train, fold.val,
                                     fold.test, mcfg["seq_len"], past)
                    if len(d.train) < 50 or len(d.test) == 0:
                        continue
                    model = make_model(spec, cfg).fit(d)
                    prob = model.predict_proba(d, d.test)
                    test_dates = dates[d.test]
                    pred_rows.append(pd.DataFrame({
                        "date": test_dates, "target": market, "horizon": h, "model": spec.name,
                        "fold": fold.k, "y": d.y[d.test], "prob": prob,
                        "festival": fs.meta["festival"].iloc[d.test].to_numpy(),
                        "high_vol": (fs.meta["mcx_vol"].iloc[d.test] > vol_thr).to_numpy(),
                    }))
                    att = model.explain(d, d.test)
                    if att is not None:
                        att.insert(0, "date", test_dates)
                        att.insert(1, "target", market)
                        att.insert(2, "horizon", h)
                        att.insert(3, "model", spec.name)
                        attn_rows.append(att)
                    log.debug("%s fold %d %s: %.1fs", market, fold.k, spec.name, time.time() - t0)
                log.info("%s h=%d fold %d/%d done", market, h, fold.k + 1, len(folds))

    preds = pd.concat(pred_rows, ignore_index=True)
    results = summarise(preds)
    results["predictions"] = preds
    if attn_rows:
        attn = pd.concat(attn_rows, ignore_index=True)
        w = attn.drop(columns=["date", "target", "horizon", "model"])
        p = w.to_numpy(dtype=float)
        # Per-day entropy scaled to [0, 1]: 1 = equal weight on every group, 0 = all weight on one.
        ent = -(np.where(p > 0, p * np.log(np.where(p > 0, p, 1)), 0)).sum(1) / np.log(max(p.shape[1], 2))
        attn = attn.assign(entropy=ent, top_group=w.idxmax(axis=1))
        summary = attn.groupby(["target", "horizon", "model"]).mean(numeric_only=True)
        summary["most_often_top"] = attn.groupby(["target", "horizon", "model"])["top_group"].agg(
            lambda s: s.value_counts().index[0])
        results["attention"] = summary.reset_index()
        results["attention_daily"] = attn
    results["skipped"] = skipped
    if out_dir:
        write_outputs(results, Path(out_dir), cfg, specs)
    return results


def summarise(preds: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rows = []
    subsets = {"all": None, "festival": "festival", "high_vol": "high_vol"}
    for (market, h, model), g in preds.groupby(["target", "horizon", "model"], sort=False):
        for subset, col in subsets.items():
            s = g if col is None else g[g[col].astype(bool)]
            m = classification_metrics(s["y"].to_numpy(), s["prob"].to_numpy())
            rows.append({"target": market, "horizon": h, "model": model, "subset": subset, **m})
    metrics = pd.DataFrame(rows)

    dm_rows = []
    for (market, h), g in preds.groupby(["target", "horizon"]):
        wide = g.assign(loss=(g["prob"] - g["y"]) ** 2).pivot_table(index="date", columns="model", values="loss")
        for ref in DM_REFERENCES:
            if ref not in wide:
                continue
            for model in wide.columns:
                if model == ref:
                    continue
                both = wide[[model, ref]].dropna()
                stat, p = diebold_mariano(both[model].to_numpy(), both[ref].to_numpy(), h)
                dm_rows.append({"target": market, "horizon": h, "model": model, "reference": ref,
                                "n": len(both), "dm_stat": stat, "dm_pvalue": p,
                                "brier_model": both[model].mean(), "brier_reference": both[ref].mean()})
    return {"metrics": metrics, "dm": pd.DataFrame(dm_rows)}


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = [floatfmt.format(v) if isinstance(v, (float, np.floating)) else str(v) for v in r]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_outputs(results: dict, out: Path, cfg: dict, specs: list[ModelSpec]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    results["predictions"].to_parquet(out / "predictions.parquet")
    results["metrics"].to_csv(out / "metrics.csv", index=False)
    results["dm"].to_csv(out / "dm_tests.csv", index=False)
    if "attention" in results:
        results["attention"].to_csv(out / "attention_by_group.csv", index=False)
        results["attention_daily"].to_parquet(out / "attention_daily.parquet")
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))

    m = results["metrics"]
    parts = ["# GoldSent evaluation report", "",
             "Walk-forward, expanding window. Metrics on concatenated out-of-sample test blocks.",
             "PT = Pesaran-Timmermann (one-sided p). DM = Diebold-Mariano on Brier loss "
             "(negative statistic = lower loss than the reference).", ""]
    if results.get("skipped"):
        parts += [f"Skipped because their data is missing: {', '.join(results['skipped'])}.", ""]
    parts += ["## Models", "", _md_table(pd.DataFrame(
        [{"model": s.name, "architecture": s.arch, "groups": ", ".join(s.groups), "question": s.question}
         for s in specs])), ""]
    keep = ["model", "n", "balanced_accuracy", "mcc", "f1", "brier", "pt_stat", "pt_pvalue"]
    for (market, h), g in m.groupby(["target", "horizon"]):
        parts.append(f"## {market.upper()} direction, {h}-day horizon")
        for subset in ["all", "festival", "high_vol"]:
            s = g[g["subset"] == subset]
            if s.empty:
                continue
            parts += ["", f"**Subset: {subset}**", "", _md_table(s[keep].sort_values("mcc", ascending=False))]
        dm = results["dm"]
        if not dm.empty:
            dm = dm[(dm["target"] == market) & (dm["horizon"] == h)]
        if not dm.empty:
            parts += ["", "**Diebold-Mariano vs references**", "",
                      _md_table(dm[["model", "reference", "n", "dm_stat", "dm_pvalue"]])]
        parts.append("")
    if "attention" in results:
        parts += ["## Mean attention weight by feature group (GoldSent models)", "",
                  "`entropy` is the mean per-day attention entropy scaled to 0-1 (1 = equal weight on all "
                  "groups, 0 = one group). `most_often_top` is the group with the largest weight on the most days.",
                  "", _md_table(results["attention"]), ""]
    (out / "report.md").write_text("\n".join(parts))
