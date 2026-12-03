"""Run benchmarks and ablations under walk-forward evaluation and write a report."""
from __future__ import annotations

import copy
import dataclasses
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from goldsent.evaluation.metrics import classification_metrics, diebold_mariano, holm
from goldsent.evaluation.walk_forward import walk_forward_splits
from goldsent.features.build import FeatureSet
from goldsent.models.base import Model, prepare_fold
from goldsent.models.baselines import NaiveMajority, NaivePrevious, TreeModel
from goldsent.models.registry import PREREG_PAIRS, ModelSpec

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


def permutation_losses(model: Model, d, rows: np.ndarray, rng: np.random.Generator,
                       repeats: int = 3) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Per-day Brier loss, and the loss after shuffling each feature group across days.

    Rows of one group's columns are permuted jointly over the test days and
    their look-back window, so the group loses its link to the outcome while
    its distribution is unchanged. Nothing is refitted.
    """
    y = d.y[rows]
    base = (model.predict_proba(d, rows) - y) ** 2
    span = np.arange(max(int(rows.min()) - d.seq_len + 1, 0), int(rows.max()) + 1)
    out = {}
    for g, idx in d.group_slices:
        acc = np.zeros(len(rows))
        for _ in range(repeats):
            Xp = d.X.copy()
            Xp[np.ix_(span, idx)] = d.X[np.ix_(rng.permutation(span), idx)]
            acc += (model.predict_proba(dataclasses.replace(d, X=Xp), rows) - y) ** 2
        out[g] = acc / repeats
    return base, out


def run_experiment(fs: FeatureSet, specs: list[ModelSpec], cfg: dict,
                   targets: list[str] | None = None, horizons: list[int] | None = None,
                   out_dir: str | Path | None = None, repeats: int = 1) -> dict[str, pd.DataFrame]:
    """Walk-forward evaluation.

    ``repeats`` > 1 reruns everything with different random seeds. The headline
    tables use the first run (identical to a single run); the others only feed
    the run-to-run spread table, so no seed is picked after the fact.
    """
    targets = targets or [cfg["target"]["market"]]
    horizons = horizons or cfg["target"]["horizons"]
    skipped = [s.name for s in specs if not s.runnable(fs.groups)]
    if skipped:
        log.warning("Skipping models whose defining data is missing: %s", ", ".join(skipped))
    specs = [s.available(fs.groups) for s in specs if s.runnable(fs.groups)]
    specs = [s for s in specs if s.groups]

    all_preds, attn_rows, imp_rows = [], [], []
    for r in range(max(1, repeats)):
        rcfg = copy.deepcopy(cfg)
        rcfg["model"]["seed"] = cfg["model"]["seed"] + 1000 * r
        if repeats > 1:
            log.info("=== run %d of %d (seed %d) ===", r + 1, repeats, rcfg["model"]["seed"])
        preds, attn, imp = _run_once(fs, specs, rcfg, targets, horizons, extras=(r == 0))
        all_preds.append(preds.assign(repeat=r))
        attn_rows += attn
        imp_rows += imp

    preds = all_preds[0].drop(columns="repeat")
    results = summarise(preds)
    results["predictions"] = preds
    if repeats > 1:
        results["repeats"] = repeat_spread(pd.concat(all_preds, ignore_index=True))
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
    if imp_rows:
        results["importance_daily"] = pd.concat(imp_rows, ignore_index=True)
        results["importance"] = summarise_importance(results["importance_daily"])
    alpha = cfg["evaluation"].get("significance", 0.05)
    results["verdict"] = verdict(results, alpha)
    results["prereg"] = prereg_tests(preds, alpha, pd.concat(all_preds, ignore_index=True) if repeats > 1 else None)
    results["skipped"] = skipped
    if out_dir:
        write_outputs(results, Path(out_dir), cfg, specs)
    return results


def _run_once(fs: FeatureSet, specs: list[ModelSpec], cfg: dict, targets: list[str],
              horizons: list[int], extras: bool):
    ecfg, mcfg = cfg["evaluation"], cfg["model"]
    imp_models = set(ecfg.get("importance_models", [])) if extras else set()
    rng = np.random.default_rng(mcfg["seed"])
    dates = fs.X.index
    pred_rows, attn_rows, imp_rows = [], [], []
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
                    if extras:
                        att = model.explain(d, d.test)
                        if att is not None:
                            att.insert(0, "date", test_dates)
                            att.insert(1, "target", market)
                            att.insert(2, "horizon", h)
                            att.insert(3, "model", spec.name)
                            attn_rows.append(att)
                    if spec.name in imp_models and len(d.group_slices) > 1:
                        base, perm = permutation_losses(model, d, d.test, rng, ecfg.get("importance_repeats", 3))
                        for g, loss in perm.items():
                            imp_rows.append(pd.DataFrame({
                                "date": test_dates, "target": market, "horizon": h, "model": spec.name,
                                "group": g, "loss_base": base, "loss_perm": loss}))
                    log.debug("%s fold %d %s: %.1fs", market, fold.k, spec.name, time.time() - t0)
                log.info("%s h=%d fold %d/%d done", market, h, fold.k + 1, len(folds))
    return pd.concat(pred_rows, ignore_index=True), attn_rows, imp_rows


def prereg_tests(preds: pd.DataFrame, alpha: float = 0.05,
                 all_runs: pd.DataFrame | None = None) -> pd.DataFrame:
    """The pre-registered family: each model with the new data vs the same model without it.

    One-sided Diebold-Mariano on daily Brier loss (HAC, h-1 lags), Holm across every
    pair and horizon. ``all_runs`` (predictions with a ``repeat`` column) adds how many
    seeds gave the model with new data the lower Brier score.
    """
    rows = []
    for (market, h), g in preds.groupby(["target", "horizon"]):
        wide = g.assign(loss=(g["prob"] - g["y"]) ** 2).pivot_table(index="date", columns="model", values="loss")
        for model, base in PREREG_PAIRS:
            if model not in wide or base not in wide:
                continue
            both = wide[[model, base]].dropna().sort_index()
            stat, p2 = diebold_mariano(both[model].to_numpy(), both[base].to_numpy(), int(h))
            p1 = float("nan") if np.isnan(p2) else (p2 / 2 if stat < 0 else 1 - p2 / 2)
            row = {"target": market, "horizon": h, "model": model, "baseline": base, "n": len(both),
                   "brier_model": both[model].mean(), "brier_baseline": both[base].mean(),
                   "brier_diff": both[model].mean() - both[base].mean(), "dm_stat": stat, "p_raw": p1}
            if all_runs is not None:
                a = all_runs[(all_runs["target"] == market) & (all_runs["horizon"] == h)
                             & all_runs["model"].isin([model, base])]
                b = a.assign(loss=(a["prob"] - a["y"]) ** 2).groupby(["repeat", "model"])["loss"].mean().unstack()
                row["seeds_better"] = f"{int((b[model] < b[base]).sum())}/{len(b)}"
            rows.append(row)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["p_holm"] = holm(out["p_raw"])
        out["holds"] = out["p_holm"] < alpha
    return out


def summarise_importance(daily: pd.DataFrame) -> pd.DataFrame:
    """Mean Brier increase when a group is shuffled, with a one-sided DM-style test (HAC, h-1 lags)."""
    rows = []
    for (market, h, model, g), s in daily.groupby(["target", "horizon", "model", "group"], sort=False):
        s = s.sort_values("date")
        stat, p2 = diebold_mariano(s["loss_perm"].to_numpy(), s["loss_base"].to_numpy(), int(h))
        p1 = float("nan") if np.isnan(p2) else (p2 / 2 if stat > 0 else 1 - p2 / 2)
        rows.append({"target": market, "horizon": h, "model": model, "group": g, "n": len(s),
                     "brier_increase": float((s["loss_perm"] - s["loss_base"]).mean()),
                     "stat": stat, "pvalue": p1})
    out = pd.DataFrame(rows)
    out["pvalue_holm"] = holm(out["pvalue"])
    return out.sort_values(["target", "horizon", "model", "brier_increase"],
                           ascending=[True, True, True, False]).reset_index(drop=True)


def repeat_spread(preds: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of the headline metrics across repeated runs."""
    rows = []
    for (market, h, model, r), g in preds.groupby(["target", "horizon", "model", "repeat"]):
        for subset, mask in [("all", None), ("high_vol", g["high_vol"].astype(bool))]:
            s = g if mask is None else g[mask]
            m = classification_metrics(s["y"].to_numpy(), s["prob"].to_numpy(), horizon=int(h))
            rows.append({"target": market, "horizon": h, "model": model, "subset": subset, "repeat": r,
                         "balanced_accuracy": m.get("balanced_accuracy"), "mcc": m.get("mcc"),
                         "brier": m.get("brier")})
    df = pd.DataFrame(rows)
    agg = df.groupby(["target", "horizon", "model", "subset"]).agg(
        runs=("repeat", "nunique"),
        bal_acc_mean=("balanced_accuracy", "mean"), bal_acc_sd=("balanced_accuracy", "std"),
        mcc_mean=("mcc", "mean"), mcc_sd=("mcc", "std"),
        mcc_min=("mcc", "min"), mcc_max=("mcc", "max"), brier_mean=("brier", "mean"))
    return agg.reset_index()


def verdict(results: dict, alpha: float = 0.05) -> pd.DataFrame:
    """Which claims survive a Holm correction across every test in this run.

    Family 1: overlap-robust directional tests for every model, horizon and subset
    (naive_majority excluded: it has no direction). Family 2: Diebold-Mariano vs
    price_only (one-sided: lower Brier loss). Everything else in the report is descriptive.
    """
    m = results["metrics"]
    m = m[m["model"] != "naive_majority"].copy()
    rows = []
    if "pt_hac_pvalue" in m:
        m["p_holm"] = holm(m["pt_hac_pvalue"])
        for _, r in m.iterrows():
            rows.append({"claim": "beats chance (direction)", "target": r["target"], "horizon": r["horizon"],
                         "model": r["model"], "subset": r["subset"], "estimate": r.get("balanced_accuracy"),
                         "p_raw": r["pt_hac_pvalue"], "p_holm": r["p_holm"]})
    dm = results["dm"]
    if not dm.empty:
        dm = dm[dm["reference"] == "price_only"].copy()
        if not dm.empty:
            p1 = np.where(dm["dm_stat"] < 0, dm["dm_pvalue"] / 2, 1 - dm["dm_pvalue"] / 2)
            dm["p_holm"] = holm(p1)
            for (_, r), p in zip(dm.iterrows(), p1):
                rows.append({"claim": "lower Brier than price_only", "target": r["target"], "horizon": r["horizon"],
                             "model": r["model"], "subset": "all",
                             "estimate": r["brier_model"] - r["brier_reference"], "p_raw": p, "p_holm": r["p_holm"]})
    out = pd.DataFrame(rows)
    if not out.empty:
        out["holds"] = out["p_holm"] < alpha
    return out


def summarise(preds: pd.DataFrame) -> dict[str, pd.DataFrame]:
    rows = []
    subsets = {"all": None, "festival": "festival", "high_vol": "high_vol"}
    for (market, h, model), g in preds.groupby(["target", "horizon", "model"], sort=False):
        for subset, col in subsets.items():
            s = g if col is None else g[g[col].astype(bool)]
            m = classification_metrics(s["y"].to_numpy(), s["prob"].to_numpy(), horizon=int(h))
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
    results["verdict"].to_csv(out / "verdict.csv", index=False)
    if "attention" in results:
        results["attention"].to_csv(out / "attention_by_group.csv", index=False)
        results["attention_daily"].to_parquet(out / "attention_daily.parquet")
    if "importance" in results:
        results["importance"].to_csv(out / "permutation_importance.csv", index=False)
    if "repeats" in results:
        results["repeats"].to_csv(out / "repeat_spread.csv", index=False)
    (out / "config.json").write_text(json.dumps(cfg, indent=2, default=str))
    alpha = cfg["evaluation"].get("significance", 0.05)

    m = results["metrics"]
    parts = ["# GoldSent evaluation report", "",
             "Walk-forward, expanding window. Metrics on concatenated out-of-sample test blocks. "
             "No setting was chosen on the test blocks: model settings and early stopping use the "
             "validation block of each fold only.", ""]
    if results.get("skipped"):
        parts += [f"Skipped because their data is missing: {', '.join(results['skipped'])}.", ""]

    pre = results.get("prereg")
    if pre is not None and not pre.empty:
        pre.to_csv(out / "prereg_tests.csv", index=False)
        held = pre[pre["holds"]]
        parts += ["## Pre-registered test: does the new data help?", "",
                  "Fixed in docs/preregistration.md before this run: each model trained with the new "
                  "data groups (demand, social) against the same model without them. One-sided "
                  f"Diebold-Mariano on Brier loss, Holm-corrected across the rows below at {alpha:.0%}. "
                  "Negative `brier_diff` = the new data lowered the loss.", "",
                  ("**Yes, at least one comparison holds:** " + ", ".join(
                      f"{r.model} at {r.horizon} day(s)" for r in held.itertuples()) + ".")
                  if not held.empty else "**No.** The new data did not lower the Brier loss in any "
                  "pre-registered comparison once the number of tests is taken into account.", "",
                  _md_table(pre.drop(columns=["target"]), floatfmt="{:.4f}"), ""]

    v = results["verdict"]
    parts += ["## Verdict", "",
              f"Every directional test and every DM test against price_only in this run is one family, "
              f"corrected with Holm at {alpha:.0%}. Directional tests use Newey-West errors with h-1 lags, "
              "so overlapping 3- and 7-day labels are not counted as independent. A claim listed here "
              "survives that correction; anything else in the report is descriptive.", ""]
    held = v[v["holds"]] if not v.empty else v
    if held.empty:
        parts += ["**No claim survives.** No model's direction forecasts beat chance, and no model has lower "
                  "Brier loss than price_only, once the number of tests is taken into account.", ""]
    else:
        parts += [_md_table(held[["claim", "target", "horizon", "model", "subset", "estimate", "p_raw", "p_holm"]]), ""]
    if not v.empty:
        near = v[(~v["holds"]) & (v["p_raw"] < alpha)]
        if not near.empty:
            parts += [f"Nominally significant (raw p < {alpha}) but not after correction, so likely chance:", "",
                      _md_table(near.sort_values("p_raw")[["claim", "target", "horizon", "model", "subset",
                                                           "estimate", "p_raw", "p_holm"]].head(15)), ""]

    if "repeats" in results:
        r = results["repeats"]
        parts += ["## Run-to-run spread", "",
                  f"Everything rerun with {int(r['runs'].max())} different seeds. Headline tables use the first run. "
                  "If a model's MCC range spans zero, its ranking against other models is not reliable.", "",
                  _md_table(r.drop(columns=["runs"]).sort_values(["target", "horizon", "subset", "mcc_mean"],
                                                                 ascending=[True, True, True, False])), ""]

    if "importance" in results:
        parts += ["## Permutation importance by feature group", "",
                  "How much the out-of-sample Brier score worsens when one group's values are shuffled across "
                  "the test days (model not refitted). Positive = the model uses that group to good effect. "
                  "p is one-sided (HAC, h-1 lags); `pvalue_holm` corrects across every row of this table. "
                  "This measures use, unlike attention weights, which only show where the model looks.", "",
                  _md_table(results["importance"], floatfmt="{:.4f}"), ""]

    parts += ["## Models", "", _md_table(pd.DataFrame(
        [{"model": s.name, "architecture": s.arch, "groups": ", ".join(s.groups), "question": s.question}
         for s in specs])), ""]
    parts += ["PT_hac = overlap-robust directional test (one-sided p). DM = Diebold-Mariano on Brier loss "
              "(negative statistic = lower loss than the reference). p-values in these tables are raw.", ""]
    keep = ["model", "n", "balanced_accuracy", "mcc", "f1", "brier", "pt_hac_stat", "pt_hac_pvalue"]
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
