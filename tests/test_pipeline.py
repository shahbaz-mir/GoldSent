import pandas as pd
import pytest

from goldsent import pipeline
from goldsent.cli import main
from goldsent.config import load_config

INVESTING = ('"Date","Price","Open","High","Low","Vol.","Change %"\n'
             '"01/05/2016","25,400.0","25,300.0","25,500.0","25,250.0","12.34K","0.40%"\n'
             '"01/04/2016","25,300.0","25,100.0","25,350.0","25,050.0","10.00K","0.80%"\n')


def _cfg(tmp_path):
    return load_config(overrides={
        "paths": {k: str(tmp_path / k) for k in ["raw", "interim", "processed", "runs"]},
        "sources": {"mcx": {"bhavcopy_dir": str(tmp_path / "raw" / "mcx_bhavcopy"),
                            "continuous_csv": str(tmp_path / "raw" / "mcx_gold_continuous.csv")}},
    })


def test_fetch_mcx_uses_investing_csv_when_bhavcopy_dir_is_empty(tmp_path):
    cfg = _cfg(tmp_path)
    (tmp_path / "raw" / "mcx_bhavcopy").mkdir(parents=True)          # left behind by a blocked download
    (tmp_path / "raw" / "MCX Gold Futures Historical Data.csv").write_text(INVESTING)  # not renamed
    pipeline.fetch_mcx(cfg)
    mcx = pd.read_parquet(tmp_path / "raw" / "mcx.parquet")
    assert mcx["close"].tolist() == [25300.0, 25400.0]


def test_fetch_mcx_names_expected_path_when_nothing_found(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(FileNotFoundError, match="mcx_gold_continuous.csv"):
        pipeline.fetch_mcx(cfg)


def test_cli_prints_short_error_instead_of_traceback(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["evaluate"]) == 1
    assert "run `goldsent build` first" in capsys.readouterr().err
