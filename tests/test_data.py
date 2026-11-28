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


class _FakeResponse:
    def __init__(self, payload, content_type="application/json; charset=utf-8", status=200):
        self._payload, self.status_code = payload, status
        self.headers = {"Content-Type": content_type}

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


class _FakeSession:
    def __init__(self, by_date):
        self.by_date, self.posts = by_date, []

    def get(self, *a, **k):
        return _FakeResponse({})

    def post(self, url, json, **k):
        self.posts.append(json["Date"])
        return _FakeResponse({"d": {"Data": self.by_date.get(json["Date"], [])}})


def test_bhavcopy_downloader_writes_loader_compatible_files(tmp_path):
    from goldsent.data.mcx_download import download_bhavcopies

    def row(sym, expiry, close, prev, oi):
        return {"InstrumentName": "FUTCOM", "Symbol": sym, "ExpiryDate": expiry, "OptionType": "-",
                "StrikePrice": 0, "Open": close, "High": close, "Low": close, "Close": close,
                "PreviousClose": prev, "Volume": 10, "OpenInterest": oi}

    session = _FakeSession({
        "20240102": [row("GOLD", "05FEB2024", 63000, 62800, 900), row("GOLD", "05APR2024", 63500, 63300, 300),
                     row("GOLDM", "05FEB2024", 62990, 62790, 5000)],
        "20240104": [row("GOLD", "05FEB2024", 63200, 63000, 800), row("GOLD", "05APR2024", 63700, 63500, 400)],
    })
    s = download_bhavcopies(tmp_path, "2024-01-02", "2024-01-04", sleep=0, session=session)
    assert s == {"saved": 2, "skipped": 0, "no_trading": 1}       # 3 Jan had no data
    contracts = read_bhavcopy_dir(tmp_path, "GOLD")
    assert len(contracts) == 4
    cont = build_continuous(contracts)
    assert cont["close"].tolist() == [63000, 63200]
    # rerun skips saved days and known no-trading days without calling MCX
    again = download_bhavcopies(tmp_path, "2024-01-02", "2024-01-04", sleep=0, session=session)
    assert again["skipped"] == 3 and len(session.posts) == 3


def test_bhavcopy_downloader_stops_when_blocked(tmp_path):
    from goldsent.data.mcx_download import BhavcopyBlocked, download_bhavcopies

    class Blocked(_FakeSession):
        def post(self, *a, **k):
            return _FakeResponse("<html>", content_type="text/html", status=403)

    with pytest.raises(BhavcopyBlocked):
        download_bhavcopies(tmp_path, "2024-01-02", "2024-01-03", sleep=0, session=Blocked({}))
    assert not list(tmp_path.glob("bhav_*.csv"))


def test_investing_com_csv(tmp_path):
    from goldsent.data.mcx import load_continuous_csv
    p = tmp_path / "mcx_gold_continuous.csv"
    p.write_text(
        '"Date","Price","Open","High","Low","Vol.","Change %"\n'
        '"01/05/2016","25,400.0","25,300.0","25,500.0","25,250.0","12.34K","0.40%"\n'
        '"01/04/2016","25,300.0","25,100.0","25,350.0","25,050.0","-","0.80%"\n'
        '"01/01/2016","25,100.0","25,000.0","25,150.0","24,990.0","1.98K","0.10%"\n')
    df = load_continuous_csv(p)
    assert list(df.index) == list(pd.to_datetime(["2016-01-01", "2016-01-04", "2016-01-05"]))
    assert df["close"].tolist() == [25100.0, 25300.0, 25400.0]
    assert df["ret"].iloc[2] == pytest.approx(np.log(25400 / 25300))
    assert df["volume"].isna().all()          # one gap in three rows is too many to keep
    assert df["open_interest"].isna().all()
