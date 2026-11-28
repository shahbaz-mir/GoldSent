"""Gold news history from the GDELT GKG table on Google BigQuery (Feb 2015 onwards).

GDELT's free DOC API only covers the last three months; the GKG table on
BigQuery covers every article GDELT has seen since 18 Feb 2015. Querying it is
free within BigQuery's monthly allowance (1 TB scanned per month, no card
needed in the BigQuery sandbox), but GKG is large, so this module:

* scans as few columns as possible. By default only the article URL, date and
  source are read, and the headline is rebuilt from the URL slug (most news
  URLs are the headline, e.g. ``/gold-prices-hit-record-as-dollar-slides``).
  ``with_titles=True`` also reads the page-title field, which is far bigger.
* runs one query per calendar year, estimates each with a free dry run first,
  and stops before going over ``max_gb`` for this run;
* saves each finished year, so rerunning skips years already downloaded (you
  can spread a long history over two months' allowance).
"""
from __future__ import annotations

import hashlib
import logging
import re
import sys
from pathlib import Path
from urllib.parse import unquote, urlparse

import pandas as pd

log = logging.getLogger(__name__)

GKG_TABLE = "gdelt-bq.gdeltv2.gkg_partitioned"
GKG_START = pd.Timestamp("2015-02-18")

# Applied to the lower-cased URL inside BigQuery (RE2 syntax, also valid in Python).
GOLD_RE = r"(?:^|[^a-z])(?:gold|bullion|xauusd|xau)(?:[^a-z]|$)"
CONTEXT_RE = (r"(?:^|[^a-z])(?:price|prices|rate|rates|futures|rall(?:y|ies)|fall|falls|rise|rises|gain|gains"
              r"|slip|slips|drop|drops|jump|jumps|surge|surges|plunge|plunges|ounce|mcx|comex|fed|dollar"
              r"|demand|etf|etfs|record|hits|market|markets|investors?|haven|inflation|bullion|xau|xauusd)"
              r"(?:[^a-z]|$)")
EXCLUDE_RE = (r"(?:^|[^a-z])(?:medal|medals|olympic|olympics|golden|goldman|coast|cup|glove|globes|album|"
              r"award|awards|jewelry-box|gold-star|gold-standard-of)(?:[^a-z]|$)")


def build_query(start: str, end: str, with_titles: bool) -> str:
    for d in (start, end):
        pd.Timestamp(d)  # validate before putting dates into SQL
    title = (",\n  REGEXP_EXTRACT(Extras, r'<PAGE_TITLE>(.*?)</PAGE_TITLE>') AS title" if with_titles else "")
    return f"""
SELECT
  DATE AS date,
  DocumentIdentifier AS url,
  SourceCommonName AS source{title}
FROM `{GKG_TABLE}`
WHERE _PARTITIONTIME >= TIMESTAMP('{start}') AND _PARTITIONTIME < TIMESTAMP('{end}')
  AND REGEXP_CONTAINS(LOWER(DocumentIdentifier), r'{GOLD_RE}')
  AND REGEXP_CONTAINS(LOWER(DocumentIdentifier), r'{CONTEXT_RE}')
  AND NOT REGEXP_CONTAINS(LOWER(DocumentIdentifier), r'{EXCLUDE_RE}')
"""


_ID_TOKEN = re.compile(r"^(?:\d+|[0-9a-f]{8,}|[a-z]?\d{4,}[a-z0-9]*)$")


def slug_to_text(url: str) -> str | None:
    """Rebuild a headline from a URL path, e.g. '/2020/08/06/gold-hits-record-2000.html'."""
    path = unquote(urlparse(str(url)).path).lower()
    best = ""
    for seg in path.split("/"):
        seg = re.sub(r"\.(s?html?|php|aspx?|cms|ece)$", "", seg)
        if seg.count("-") + seg.count("_") > best.count("-") + best.count("_"):
            best = seg
    words = [w for w in re.split(r"[-_+]", best) if w and not _ID_TOKEN.match(w)]
    return " ".join(words) if len(words) >= 3 else None


def _client(project: str | None):
    try:
        from google.cloud import bigquery
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("BigQuery needs: pip install 'goldsent[data]'") from e
    return bigquery, bigquery.Client(project=project)


def to_texts(df: pd.DataFrame, max_per_day: int | None = 100, seed: int = 0) -> pd.DataFrame:
    """Turn query rows into the standard text table (id, timestamp, text, source)."""
    if df.empty:
        return pd.DataFrame(columns=["id", "timestamp", "text", "source"])
    text = df["title"].where(df["title"].fillna("").str.len() > 10) if "title" in df else None
    slug = df["url"].map(slug_to_text)
    out = pd.DataFrame({
        "id": df["url"].map(lambda u: hashlib.sha1(str(u).encode()).hexdigest()[:16]),
        "timestamp": pd.to_datetime(df["date"].astype("int64").astype(str), format="%Y%m%d%H%M%S", utc=True),
        "text": slug if text is None else text.fillna(slug),
        "source": "gdelt:" + df["source"].fillna("").astype(str),
    }).dropna(subset=["text"])
    # The same story is syndicated many times: keep one copy per day.
    out["day"] = out["timestamp"].dt.date
    out["_key"] = out["text"].str.lower().str.strip()
    out = out.drop_duplicates(["day", "_key"]).drop(columns="_key")
    if max_per_day:
        out = out.sample(frac=1.0, random_state=seed)            # random subset per busy day
        out = out[out.groupby("day").cumcount() < max_per_day]
    return out.drop(columns="day").sort_values("timestamp").reset_index(drop=True)


def fetch_gdelt_bigquery(out_dir: str | Path, start: str, end: str, project: str | None = None,
                         with_titles: bool = False, max_gb: float = 900, max_per_day: int | None = 100,
                         assume_yes: bool = False, client=None) -> pd.DataFrame:
    """Download gold headlines year by year into ``out_dir`` and return all years found there."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    start_ts = max(pd.Timestamp(start), GKG_START)
    end_ts = pd.Timestamp(end) + pd.Timedelta(days=1)
    if client is None:
        bigquery, client = _client(project)
        dry_cfg = lambda: bigquery.QueryJobConfig(dry_run=True, use_query_cache=False)  # noqa: E731
    else:
        dry_cfg = lambda: {"dry_run": True}  # noqa: E731  (test clients)
    suffix = "titles" if with_titles else "urls"

    chunks = []
    for year in range(start_ts.year, end_ts.year + 1):
        lo = max(start_ts, pd.Timestamp(f"{year}-01-01"))
        hi = min(end_ts, pd.Timestamp(f"{year + 1}-01-01"))
        if lo >= hi:
            continue
        path = out / f"gdelt_{suffix}_{lo:%Y%m%d}_{hi:%Y%m%d}.parquet"
        if not path.exists():
            chunks.append((lo, hi, path))

    if chunks:
        plans = []
        for lo, hi, path in chunks:
            sql = build_query(f"{lo:%Y-%m-%d}", f"{hi:%Y-%m-%d}", with_titles)
            gb = client.query(sql, job_config=dry_cfg()).total_bytes_processed / 1e9
            plans.append((lo, hi, path, sql, gb))
        total = sum(p[4] for p in plans)
        print(f"\nBigQuery will scan about {total:,.0f} GB for {len(plans)} year(s) "
              f"(free allowance: 1,000 GB per month; this run is capped at {max_gb:,.0f} GB).")
        for lo, hi, _, _, gb in plans:
            print(f"  {lo:%Y-%m-%d} to {hi - pd.Timedelta(days=1):%Y-%m-%d}: {gb:,.0f} GB")
        if not assume_yes:
            if not sys.stdin.isatty():
                raise RuntimeError("Add --yes to confirm the BigQuery scan when not running interactively")
            if input("Continue? [y/N] ").strip().lower() not in ("y", "yes"):
                print("Cancelled.")
                return load_years(out)
        used = 0.0
        for lo, hi, path, sql, gb in plans:
            if used + gb > max_gb:
                print(f"Stopping before {lo.year} to stay under {max_gb:,.0f} GB "
                      f"({used:,.0f} GB used). Rerun later (the free allowance resets monthly) "
                      "and the remaining years will be fetched.")
                break
            log.info("Querying %s..%s (%.0f GB)", lo.date(), hi.date(), gb)
            rows = client.query(sql).to_dataframe()
            to_texts(rows, max_per_day).to_parquet(path)
            used += gb
            log.info("Saved %s", path.name)
    return load_years(out)


def load_years(out_dir: str | Path) -> pd.DataFrame:
    files = sorted(Path(out_dir).glob("gdelt_*.parquet"))
    if not files:
        return pd.DataFrame(columns=["id", "timestamp", "text", "source"])
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
