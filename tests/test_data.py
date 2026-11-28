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
