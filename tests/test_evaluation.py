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
    imp = res["importance"]
    assert set(imp["model"]) == {"full_tree"} and imp["pvalue_holm"].notna().all()
    top = imp[(imp.target == "mcx") & (imp.horizon == 1)].iloc[0]
    assert top["brier_increase"] > 0                  # the group carrying the planted signal matters
    assert (tmp_path / "permutation_importance.csv").exists() and (tmp_path / "verdict.csv").exists()
    assert "## Verdict" in (tmp_path / "report.md").read_text()


def test_repeats_report_spread_but_headline_is_first_run(tmp_path):
    cfg = load_config(overrides={"evaluation": {"initial_train_years": 4, "step_months": 12, "test_months": 6,
                                                "importance_models": []}})
    fs = build_features(make_synthetic_raw("2016-01-01", "2021-12-31"), cfg)
    one = run_experiment(fs, get_specs(["naive_prev", "full_tree"]), cfg, horizons=[1])
    two = run_experiment(fs, get_specs(["naive_prev", "full_tree"]), cfg, horizons=[1], repeats=2, out_dir=tmp_path)
    pd.testing.assert_frame_equal(one["metrics"], two["metrics"])
    assert set(two["repeats"]["runs"]) == {2}
    assert "Run-to-run spread" in (tmp_path / "report.md").read_text()


def test_models_without_their_data_are_skipped(tmp_path):
    cfg = load_config(overrides={"evaluation": {"initial_train_years": 4, "step_months": 12, "test_months": 6}})
    raw = make_synthetic_raw("2016-01-01", "2021-12-31")
    raw.news_daily = None
    fs = build_features(raw, cfg)
    res = run_experiment(fs, get_specs(["naive_majority", "price_macro_news"]), cfg, horizons=[1])
    assert res["skipped"] == ["price_macro_news"]
    assert set(res["metrics"]["model"]) == {"naive_majority"}


def test_hac_directional_test_and_holm():
    from goldsent.evaluation.metrics import directional_test_hac, holm, pesaran_timmermann
    rng = np.random.default_rng(0)
    # Overlapping 7-day labels and overlapping (persistent) predictions, independent of each other:
    # the plain PT test rejects far too often, the HAC version close to the nominal 5%.
    rej_pt = rej_hac = 0
    for _ in range(300):
        y = (np.convolve(rng.normal(size=1006), np.ones(7), "valid") > 0).astype(int)
        z = (np.convolve(rng.normal(size=1006), np.ones(7), "valid") > 0).astype(int)
        rej_pt += pesaran_timmermann(y, z)[1] < 0.05
        rej_hac += directional_test_hac(y, z, horizon=7)[1] < 0.05
    assert rej_pt / 300 > 0.12 and rej_hac / 300 < 0.10
    y = (np.convolve(rng.normal(size=3006), np.ones(7), "valid") > 0).astype(int)
    # Real signal is still detected.
    pred2 = np.where(rng.random(len(y)) < 0.8, y, 1 - y)
    assert directional_test_hac(y, pred2, horizon=7)[1] < 1e-3
    adj = holm([0.01, 0.04, np.nan, 0.03])
    assert np.isnan(adj[2]) and adj[0] == pytest.approx(0.03) and adj[3] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)
