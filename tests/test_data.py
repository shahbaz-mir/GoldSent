import numpy as np
import pandas as pd
import pytest

from goldsent.data.cot import normalise
from goldsent.data.mcx import build_continuous, read_bhavcopy_dir
from goldsent.data.trends import stitch


def _write_bhavcopy(tmp_path):
    rows = []
    # Two contracts: Feb (expires 2024-02-05) and Apr (expires 2024-04-05)
    for day, feb, apr in [("29-01-2024", 62000, 62500), ("30-01-2024", 62100, 62700),
                          ("31-01-2024", 62200, 62900), ("01-02-2024", None, 63100)]:
        if feb:
            rows.append({"Date": day, "Instrument Name": "FUTCOM", "Symbol": "GOLD", "Expiry Date": "05-02-2024",
                         "Close": f"{feb:,}", "Previous Close": "", "Volume(Lots)": 100, "Open Interest(Lots)": 1000})
        rows.append({"Date": day, "Instrument Name": "FUTCOM", "Symbol": "GOLD", "Expiry Date": "05-04-2024",
                     "Close": f"{apr:,}", "Previous Close": "", "Volume(Lots)": 50, "Open Interest(Lots)": 500})
        rows.append({"Date": day, "Instrument Name": "FUTCOM", "Symbol": "SILVER", "Expiry Date": "05-03-2024",
                     "Close": 72000, "Previous Close": "", "Volume(Lots)": 1, "Open Interest(Lots)": 1})
    pd.DataFrame(rows).to_csv(tmp_path / "bhav.csv", index=False)


def test_bhavcopy_and_roll(tmp_path):
    _write_bhavcopy(tmp_path)
    contracts = read_bhavcopy_dir(tmp_path, "GOLD")
    assert set(contracts["expiry"].dt.month) == {2, 4}
    cont = build_continuous(contracts, roll_days_before_expiry=5)
    # Feb contract is active until fewer than 6 days remain (rolls on 31 Jan)
    assert cont.loc["2024-01-30", "close"] == 62100
    assert cont.loc["2024-01-31", "close"] == 62900
    # Return on the roll day is the Apr contract's own change, not the jump between contracts
    assert cont.loc["2024-01-31", "ret"] == pytest.approx(np.log(62900 / 62700))


def test_cot_normalise_socrata():
    raw = pd.DataFrame({
        "report_date_as_yyyy_mm_dd": ["2024-01-02T00:00:00.000", "2024-01-09T00:00:00.000"],
        "cftc_contract_market_code": ["088691", "088691"],
        "open_interest_all": ["500000", "510000"],
        "m_money_positions_long_all": ["200000", "210000"],
        "m_money_positions_short_all": ["50000", "40000"],
    })
    df = normalise(raw)
    assert list(df.columns) == ["open_interest", "mm_long", "mm_short"]
    assert df.index[0] == pd.Timestamp("2024-01-02")


def test_trends_stitch():
    a = pd.Series([50, 100, 80, 40], index=pd.date_range("2020-01-05", periods=4, freq="W"))
    b = pd.Series([40, 20, 10], index=pd.date_range("2020-01-19", periods=3, freq="W"))  # half of a's scale
    s = stitch([a, b])
    assert s.max() == 100
    assert s.iloc[0] / s.iloc[1] == pytest.approx(0.5)
    assert len(s) == 5


def test_real_mcx_bhavcopy_format():
    """Rows copied from MCX's BhavCopyDateWise file for 27 Nov 2026."""
    from pathlib import Path
    contracts = read_bhavcopy_dir(Path(__file__).parent / "fixtures", "GOLD")
    assert len(contracts) == 6                                  # GOLD futures only: no GOLDM, no options
    assert (contracts["date"] == pd.Timestamp("2026-11-27")).all()
    assert contracts["expiry"].min() == pd.Timestamp("2026-12-04")
    dec = contracts[contracts["expiry"] == "2026-12-04"].iloc[0]
    assert dec["close"] == 125198 and dec["prev_close"] == 122272 and dec["open_interest"] == 4854


def test_oi_roll_moves_early_and_never_back():
    dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04", "2024-01-05"])
    rows = []
    # near (expires 2024-02-05) vs next (2024-04-05); next overtakes OI on day 3, near briefly recovers on day 4
    for d, oi_near, oi_next in zip(dates, [900, 800, 400, 600], [100, 300, 700, 500]):
        rows.append({"date": d, "expiry": pd.Timestamp("2024-02-05"), "close": 100.0, "prev_close": 99.0,
                     "open_interest": oi_near, "volume": 1, "open": None, "high": None, "low": None})
        rows.append({"date": d, "expiry": pd.Timestamp("2024-04-05"), "close": 102.0, "prev_close": 101.0,
                     "open_interest": oi_next, "volume": 1, "open": None, "high": None, "low": None})
    c = pd.DataFrame(rows)
    oi = build_continuous(c, roll_rule="oi")
    assert oi["expiry"].dt.month.tolist() == [2, 2, 4, 4]
    days = build_continuous(c, roll_rule="days")
    assert days["expiry"].dt.month.tolist() == [2, 2, 2, 2]
