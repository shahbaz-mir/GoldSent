"""CFTC Disaggregated Commitments of Traders for COMEX gold (market code 088691).

Positions are dated Tuesday and published the following Friday at 15:30 ET,
which is after the MCX close in India. ``features.alignment`` makes the value
usable from the first trading day after that Friday.
"""
from __future__ import annotations

import pandas as pd
import requests

# Socrata endpoint for "Disaggregated Futures Only" reports.
SOCRATA_URL = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"

_FIELDS = {
    "report_date": ["report_date_as_yyyy_mm_dd", "Report_Date_as_YYYY-MM-DD"],
    "open_interest": ["open_interest_all", "Open_Interest_All"],
    "mm_long": ["m_money_positions_long_all", "M_Money_Positions_Long_All"],
    "mm_short": ["m_money_positions_short_all", "M_Money_Positions_Short_All"],
    "market_code": ["cftc_contract_market_code", "CFTC_Contract_Market_Code"],
}


def normalise(raw: pd.DataFrame, market_code: str = "088691") -> pd.DataFrame:
    """Normalise either the Socrata JSON or the yearly text-file layout."""
    cols = {}
    for target, options in _FIELDS.items():
        for o in options:
            if o in raw.columns:
                cols[o] = target
                break
    df = raw.rename(columns=cols)
    if "market_code" in df.columns:
        df = df[df["market_code"].astype(str).str.strip() == market_code]
    df = df[["report_date", "open_interest", "mm_long", "mm_short"]].copy()
    df["report_date"] = pd.to_datetime(df["report_date"]).dt.tz_localize(None).dt.normalize()
    for c in ["open_interest", "mm_long", "mm_short"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna().drop_duplicates("report_date").set_index("report_date").sort_index()
    df.index.name = "date"
    return df


def fetch_cot(market_code: str = "088691", start: str | None = None) -> pd.DataFrame:
    params = {
        "cftc_contract_market_code": market_code,
        "$order": "report_date_as_yyyy_mm_dd",
        "$limit": 50000,
    }
    if start:
        params["$where"] = f"report_date_as_yyyy_mm_dd >= '{start}T00:00:00'"
    resp = requests.get(SOCRATA_URL, params=params, timeout=120)
    resp.raise_for_status()
    return normalise(pd.DataFrame(resp.json()), market_code)
