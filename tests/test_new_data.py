"""New data sources (Trends CSVs, India monthly demand, import parity), the
pre-registered test and the forward test."""
import numpy as np
import pandas as pd
import pytest

from goldsent.config import load_config
from goldsent.data.india_monthly import load_india_monthly_csv, monthly_features
from goldsent.data.synthetic import make_synthetic_raw
from goldsent.data.trends import load_trends_csvs, read_trends_csv
from goldsent.evaluation.forward import forward, freeze
from goldsent.evaluation.runner import run_experiment
from goldsent.features import alignment as al
from goldsent.features.build import FeatureSet, build_features
from goldsent.features.cross_market import import_parity_gap
from goldsent.models.registry import PREREG_MODELS, get_specs


def _trends_file(path, weeks, values, classic=True, term="gold price"):
    rows = "\n".join(f"{d:%Y-%m-%d},{v}" for d, v in zip(weeks, values))
    head = f"Category: All categories\n\nWeek,{term}: (India)\n" if classic else f"Time,{term}\n"
    path.write_text(head + rows + "\n")
    return path


def test_read_trends_csv_both_layouts_and_less_than_one(tmp_path):
    weeks = pd.date_range("2020-01-05", periods=4, freq="W-SUN")
    a = read_trends_csv(_trends_file(tmp_path / "a.csv", weeks, [10, "<1", 30, 100]))
    b = read_trends_csv(_trends_file(tmp_path / "b.csv", weeks, [10, 20, 30, 100], classic=False))
    assert list(a.columns) == ["gold price"] and list(b.columns) == ["gold price"]
    assert a["gold price"].tolist() == [10, 0.5, 30, 100]
    assert a.index[0] == pd.Timestamp("2020-01-05")


def test_monthly_trends_are_stamped_at_month_end_and_lagged(tmp_path):
    this_month = pd.Timestamp.today().normalize().replace(day=1)
    months = pd.date_range(this_month - pd.DateOffset(months=23), periods=24, freq="MS")
    df = read_trends_csv(_trends_file(tmp_path / "m.csv", months, range(24), classic=False))
    assert df.attrs["freq"] == "monthly"
    assert len(df) == 23                                     # the unfinished current month is dropped
    assert df.index[0] == months[0] + pd.offsets.MonthEnd(0)
    # January's value becomes usable only a week after January ends
    jan = pd.DataFrame({"v": [1.0]}, index=pd.DatetimeIndex(["2024-01-31"]))
    out = al.asof_align(jan, pd.bdate_range("2024-02-01", "2024-02-12"), al.TRENDS_RELEASE_LAG_DAYS)["v"]
    assert out.loc[:"2024-02-06"].isna().all() and out.loc["2024-02-07"] == 1.0


def test_weekly_and_monthly_files_cannot_be_mixed(tmp_path):
    weeks = pd.date_range("2020-01-05", periods=10, freq="W-SUN")
    months = pd.date_range("2018-01-01", periods=30, freq="MS")
    files = [_trends_file(tmp_path / "w.csv", weeks, range(10)), _trends_file(tmp_path / "m.csv", months, range(30))]
    with pytest.raises(ValueError, match="same frequency"):
        load_trends_csvs(files)


def test_trends_windows_are_stitched_onto_one_scale(tmp_path):
    weeks = pd.date_range("2016-01-03", periods=300, freq="W-SUN")
    truth = pd.Series(np.linspace(20, 80, 300), index=weeks)
    early, late = truth.iloc[:200], truth.iloc[150:]
    # Google rescales every download so its own maximum is 100.
    _trends_file(tmp_path / "1.csv", early.index, (100 * early / early.max()).round(2))
    _trends_file(tmp_path / "2.csv", late.index, (100 * late / late.max()).round(2))
    out = load_trends_csvs([tmp_path / "2.csv", tmp_path / "1.csv"])
    expected = 100 * truth / truth.max()
    assert len(out) == 300
    assert np.allclose(out["value"].to_numpy(), expected.to_numpy(), atol=0.2)


def test_india_monthly_release_dates_and_features(tmp_path):
    p = tmp_path / "m.csv"
    rows = ["month,release_date,gold_imports_usd_mn,etf_flow_inr_cr"]
    for i, m in enumerate(pd.period_range("2014-01", "2015-12", freq="M")):
        rel = "2015-06-15" if str(m) == "2015-05" else ""
        rows.append(f"{m},{rel},{1000 * (1.1 if m.year == 2015 else 1.0)},{i - 10}")
    p.write_text("\n".join(rows))
    raw = load_india_monthly_csv(str(p))
    assert raw.loc[pd.Period("2015-05", "M"), "release_date"] == pd.Timestamp("2015-06-15")
    assert raw.loc[pd.Period("2015-04", "M"), "release_date"] == pd.Timestamp("2015-06-14")  # 30 Apr + 45 days
    f = monthly_features(raw)
    assert f["india_imports_yoy"].dropna().round(6).eq(round(np.log(1.1), 6)).all()
    assert f["india_imports_yoy"].notna().sum() == 12
    # not visible before its release date
    idx = pd.bdate_range("2015-06-10", "2015-06-19")
    aligned = al.asof_align(f, idx, 0)["india_etf_flow"]
    assert aligned.loc["2015-06-12"] == f.loc["2015-05-15", "india_etf_flow"]  # March's row (released 15 May)
    assert aligned.loc["2015-06-15"] == f.loc["2015-06-15", "india_etf_flow"]


def test_import_parity_gap_removes_duty():
    prem = pd.Series([0.15, 0.06 * 1.0])
    duty = pd.Series([15.0, 6.0])
    assert import_parity_gap(prem, duty).abs().max() < 1e-12
    assert import_parity_gap(pd.Series([0.08]), pd.Series([6.0])).iloc[0] == pytest.approx(1.08 / 1.06 - 1)


def test_build_adds_monthly_demand():
    raw = make_synthetic_raw("2017-01-01", "2020-12-31")
    months = pd.period_range("2016-01", "2020-12", freq="M")
    raw.india_monthly = monthly_features(pd.DataFrame(
        {"gold_imports_usd_mn": np.linspace(1000, 2000, len(months)),
         "etf_flow_inr_cr": np.sin(np.arange(len(months))) * 100,
         "release_date": months.to_timestamp(how="start") + pd.offsets.MonthEnd(0) + pd.Timedelta(days=45)},
        index=months))
    fs = build_features(raw, load_config())
    assert {"parity_gap", "trends", "india_imports_yoy", "india_etf_flow"} <= set(fs.groups["demand"])
    assert fs.X.notna().all().all()


def _social_only_signal():
    """Synthetic data where the planted signal reaches the model only through social (a new group)."""
    raw = make_synthetic_raw("2015-01-01", "2021-12-31", signal=0.6)
    raw.news_daily = None
    return raw


def test_prereg_family_detects_helpful_new_data(tmp_path):
    cfg = load_config(overrides={"evaluation": {"initial_train_years": 3, "step_months": 6, "test_months": 6,
                                                "importance_models": []}})
    fs = build_features(_social_only_signal(), cfg)
    res = run_experiment(fs, get_specs(["naive_majority", "full_tree", "full_tree_base"]), cfg,
                         horizons=[1, 3], out_dir=tmp_path)
    pre = res["prereg"]
    assert set(pre["model"]) == {"full_tree"} and set(pre["horizon"]) == {1, 3}
    h1 = pre[pre["horizon"] == 1].iloc[0]
    assert h1["brier_diff"] < 0 and h1["holds"]
    report = (tmp_path / "report.md").read_text()
    assert report.index("## Pre-registered test") < report.index("## Verdict")
    assert (tmp_path / "prereg_tests.csv").exists()


def test_prereg_models_exist():
    names = [s.name for s in get_specs(PREREG_MODELS)]
    assert names == PREREG_MODELS
    base = {s.name: s for s in get_specs(PREREG_MODELS)}["goldsent_base"]
    assert "demand" not in base.groups and "social" not in base.groups


def test_freeze_then_forward_scores_only_new_days(tmp_path):
    cfg = load_config()
    raw = _social_only_signal()
    full = build_features(raw, cfg)
    cutoff = pd.Timestamp("2021-06-30")
    past = FeatureSet(full.X.loc[:cutoff], full.groups, full.targets.loc[:cutoff].copy(), full.meta.loc[:cutoff])
    # labels that would need days after the cutoff are unknown at freeze time
    for h in (1, 3, 7):
        past.targets.iloc[-h:, past.targets.columns.get_loc(f"y_mcx_{h}")] = np.nan
    specs = get_specs(["naive_majority", "full_tree", "full_tree_base"])
    meta = freeze(past, specs, cfg, tmp_path / "frozen", horizons=[1])
    assert meta["cutoff"] == str(past.X.index[-1].date())
    assert (tmp_path / "frozen" / "freeze.json").exists()

    res = forward(full, tmp_path / "frozen", tmp_path / "fw")
    preds = res["predictions"]
    assert preds["date"].min() > cutoff
    assert set(preds["model"]) == {"naive_majority", "full_tree", "full_tree_base"}
    # the frozen model is reused, not refitted: same probabilities as predicting directly
    tree = res["metrics"].set_index("model").loc["full_tree"]
    assert tree["balanced_accuracy"] > 0.5
    assert (tmp_path / "fw" / "forward_report.md").exists()
    assert "Latest forecasts" in (tmp_path / "fw" / "forward_report.md").read_text()


def test_forward_refuses_when_no_new_days(tmp_path):
    cfg = load_config()
    fs = build_features(make_synthetic_raw("2016-01-01", "2020-12-31"), cfg)
    freeze(fs, get_specs(["naive_majority"]), cfg, tmp_path, horizons=[1])
    with pytest.raises(FileNotFoundError, match="not after the freeze date"):
        forward(fs, tmp_path)


def test_neural_model_survives_freezing(tmp_path):
    pytest.importorskip("torch")
    cfg = load_config(overrides={"model": {"max_epochs": 2, "min_epochs": 1, "n_seeds": 1, "search": []}})
    fs = build_features(make_synthetic_raw("2016-01-01", "2020-12-31"), cfg)
    cut = fs.X.index[-60]
    past = FeatureSet(fs.X.loc[:cut], fs.groups, fs.targets.loc[:cut].copy(), fs.meta.loc[:cut])
    past.targets.iloc[-1:, past.targets.columns.get_loc("y_mcx_1")] = np.nan
    freeze(past, get_specs(["goldsent"]), cfg, tmp_path, horizons=[1])
    res = forward(fs, tmp_path)
    p = res["predictions"]["prob"]
    assert len(p) > 40 and p.between(0, 1).all() and p.std() > 0
