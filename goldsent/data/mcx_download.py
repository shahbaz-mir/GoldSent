"""Download MCX daily bhavcopies for gold futures, one CSV per trading day.

The mcxindia.com bhavcopy page loads its table from a JSON endpoint. This
module calls that endpoint for each weekday and saves the GOLD futures rows in
the same column layout as the CSV you get from the page's download button, so
``goldsent.data.mcx.read_bhavcopy_dir`` reads both.

MCX does not document this endpoint and may change or block it. If a request
does not return JSON, the download stops with a message instead of saving bad
files. Already-downloaded days are skipped, so you can rerun it to resume.
"""
from __future__ import annotations

import logging
import re
import time
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

PAGE_URL = "https://www.mcxindia.com/market-data/bhavcopy"
API_URL = "https://www.mcxindia.com/backpage.aspx/GetDateWiseBhavCopy"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Content-Type": "application/json; charset=UTF-8",
    "X-Requested-With": "XMLHttpRequest",
    "Referer": PAGE_URL,
    "Origin": "https://www.mcxindia.com",
}
HOLIDAY_FILE = "_no_trading_days.txt"

# JSON key (lower-cased, no spaces/underscores) -> CSV header used by MCX's download
_KEYS = {
    "instrumentname": "Instrument Name",
    "symbol": "Symbol",
    "expirydate": "Expiry Date",
    "optiontype": "Option Type",
    "strikeprice": "Strike Price",
    "open": "Open",
    "high": "High",
    "low": "Low",
    "close": "Close",
    "previousclose": "Previous Close",
    "volume": "Volume(Lots)",
    "volumeinlots": "Volume(Lots)",
    "openinterest": "Open Interest(Lots)",
    "openinterestinlots": "Open Interest(Lots)",
}


class BhavcopyBlocked(RuntimeError):
    pass


def _norm(key: str) -> str:
    return re.sub(r"[\s_()]", "", key).lower()


def _fix_date(value):
    """MCX JSON sometimes encodes dates as /Date(1700000000000)/."""
    if isinstance(value, str):
        m = re.fullmatch(r"/Date\((-?\d+)\)/", value.strip())
        if m:
            return pd.to_datetime(int(m.group(1)), unit="ms", utc=True).tz_convert("Asia/Kolkata").strftime("%d%b%Y").upper()
    return value


def rows_to_frame(rows: list[dict], day: pd.Timestamp, symbol: str = "GOLD") -> pd.DataFrame:
    """Turn the endpoint's JSON rows into the bhavcopy CSV layout, keeping one symbol's futures."""
    records = []
    for r in rows:
        rec = {"Date": day.strftime("%d %b %Y")}
        for k, v in r.items():
            col = _KEYS.get(_norm(k))
            if col and col not in rec:
                rec[col] = _fix_date(v) if col == "Expiry Date" else v
        records.append(rec)
    df = pd.DataFrame(records)
    if df.empty or "Symbol" not in df:
        return df
    sym = df["Symbol"].astype(str).str.strip().str.upper()
    keep = sym == symbol.upper()
    if "Instrument Name" in df:
        keep &= df["Instrument Name"].astype(str).str.upper().str.startswith("FUT")
    return df[keep]


def fetch_day(session: requests.Session, day: pd.Timestamp, instrument: str = "FUTCOM") -> list[dict]:
    resp = session.post(API_URL, json={"Date": day.strftime("%Y%m%d"), "InstrumentName": instrument},
                        headers=HEADERS, timeout=60)
    if resp.status_code in (401, 403) or "json" not in resp.headers.get("Content-Type", ""):
        raise BhavcopyBlocked(
            f"MCX refused the automated request (HTTP {resp.status_code}) for {day.date()}. "
            "MCX blocks scripted downloads from many networks; use the Investing.com CSV "
            "described in docs/data.md instead.")
    resp.raise_for_status()
    body = resp.json()
    data = body.get("d", body)
    if isinstance(data, dict):
        data = data.get("Data") or data.get("data") or []
    return data or []


def download_bhavcopies(out_dir: str | Path, start: str, end: str | None = None, symbol: str = "GOLD",
                        sleep: float = 1.5, session: requests.Session | None = None) -> dict:
    """Save ``bhav_YYYYMMDD.csv`` for each trading day in [start, end]. Returns a summary."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    holidays_path = out / HOLIDAY_FILE
    known_holidays = set(holidays_path.read_text().split()) if holidays_path.exists() else set()
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    session = session or requests.Session()
    try:
        session.get(PAGE_URL, headers={"User-Agent": HEADERS["User-Agent"]}, timeout=60)  # cookies
    except requests.RequestException as e:
        log.warning("Could not open the MCX bhavcopy page first: %s", e)

    saved = skipped = holidays = 0
    for day in pd.bdate_range(start, end):
        tag = day.strftime("%Y%m%d")
        target = out / f"bhav_{tag}.csv"
        if target.exists() or tag in known_holidays:
            skipped += 1
            continue
        for attempt in range(3):
            try:
                rows = fetch_day(session, day)
                break
            except BhavcopyBlocked:
                raise
            except (requests.RequestException, ValueError) as e:
                if attempt == 2:
                    raise
                log.warning("%s: %s, retrying", day.date(), e)
                time.sleep(5 * (attempt + 1))
        df = rows_to_frame(rows, day, symbol)
        if df.empty:
            holidays += 1
            known_holidays.add(tag)
            holidays_path.write_text("\n".join(sorted(known_holidays)) + "\n")
        else:
            df.to_csv(target, index=False)
            saved += 1
        if (saved + holidays) % 50 == 0:
            log.info("%s: %d days saved, %d without trading", day.date(), saved, holidays)
        time.sleep(sleep)
    log.info("Done: %d saved, %d already present, %d without trading", saved, skipped, holidays)
    return {"saved": saved, "skipped": skipped, "no_trading": holidays}
