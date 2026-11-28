import numpy as np
import pandas as pd
import pytest

from goldsent.config import load_config
from goldsent.data.synthetic import make_synthetic_raw
from goldsent.evaluation.metrics import diebold_mariano, pesaran_timmermann
from goldsent.evaluation.runner import run_experiment
from goldsent.evaluation.walk_forward import walk_forward_splits
from goldsent.features.build import build_features
from goldsent.models.registry import BENCHMARKS, ablation_specs, get_specs


def test_walk_forward_blocks_are_ordered_purged_and_contiguous():
    dates = pd.bdate_range("2015-01-01", "2020-12-31")
    folds = walk_forward_splits(dates, horizon=3, initial_train_years=3)
    assert len(folds) > 4
    for f in folds:
        assert f.train.max() < f.val.min() and f.val.max() < f.test.min()
        assert f.val.min() - f.train.max() > 3          # purged gap
        assert f.test.min() - f.val.max() > 3
        assert f.train.min() == 0                      # expanding window
    for a, b in zip(folds, folds[1:]):
        assert dates[b.test.min()] > dates[a.test.max()]   # test blocks do not overlap
        assert (dates[b.test.min()] - dates[a.test.max()]).days < 7


def test_pesaran_timmermann():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    s, p = pesaran_timmermann(y, y)
    assert s > 10 and p < 1e-6
    s, p = pesaran_timmermann(y, rng.integers(0, 2, 2000))
    assert p > 0.01
    assert np.isnan(pesaran_timmermann(y, np.ones(2000))[0])


def test_diebold_mariano_sign():
    rng = np.random.default_rng(1)
    good, bad = rng.uniform(0, 0.2, 500), rng.uniform(0.1, 0.3, 500)
    stat, p = diebold_mariano(good, bad, horizon=3)
    assert stat < 0 and p < 0.01
    stat2, p2 = diebold_mariano(bad, good, horizon=3)
    assert stat2 == pytest.approx(-stat) and p2 == pytest.approx(p)


def test_registry_matches_paper_tables():
    names = {s.name for s in BENCHMARKS}
    assert {"naive_prev", "price_only", "price_macro", "price_macro_news", "price_macro_social",
            "price_macro_cot", "single_market_mcx", "full_no_attention", "full_tree", "goldsent"} <= names
    assert {s.name for s in ablation_specs()} == {"ablate_cross_market", "ablate_news", "ablate_social",
                                                  "ablate_cot", "ablate_india_specific", "ablate_attention"}
    with pytest.raises(KeyError):
        get_specs(["nope"])


def test_runner_end_to_end_fast_models(tmp_path):
    cfg = load_config(overrides={"evaluation": {"initial_train_years": 4, "step_months": 6, "test_months": 6}})
    fs = build_features(make_synthetic_raw("2016-01-01", "2021-12-31"), cfg)
    res = run_experiment(fs, get_specs(["naive_prev", "naive_majority", "full_tree"]), cfg,
                         targets=["mcx", "xauusd"], horizons=[1, 3], out_dir=tmp_path)
    m = res["metrics"]
    assert set(m["model"]) == {"naive_prev", "naive_majority", "full_tree"}
    assert set(m["subset"]) == {"all", "festival", "high_vol"}
    assert set(m["target"]) == {"mcx", "xauusd"}
    preds = res["predictions"]
    # every model is scored on exactly the same test days
    counts = preds.groupby(["target", "horizon", "model"]).size().unstack()
    assert (counts.nunique(axis=1) == 1).all()
    assert (tmp_path / "report.md").exists() and (tmp_path / "dm_tests.csv").exists()
    tree = m[(m.model == "full_tree") & (m.subset == "all") & (m.target == "mcx") & (m.horizon == 1)]
    assert tree["balanced_accuracy"].iloc[0] > 0.55   # synthetic data has a planted signal


def test_models_without_their_data_are_skipped(tmp_path):
    cfg = load_config(overrides={"evaluation": {"initial_train_years": 4, "step_months": 12, "test_months": 6}})
    raw = make_synthetic_raw("2016-01-01", "2021-12-31")
    raw.news_daily = None
    fs = build_features(raw, cfg)
    res = run_experiment(fs, get_specs(["naive_majority", "price_macro_news"]), cfg, horizons=[1])
    assert res["skipped"] == ["price_macro_news"]
    assert set(res["metrics"]["model"]) == {"naive_majority"}
