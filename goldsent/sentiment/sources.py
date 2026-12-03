"""Collect gold-related text from news and Reddit.

All collectors return the same table: ``id, timestamp (UTC), text, source``.

Coverage notes (important for the paper's sample period):
* GDELT DOC 2.0 API only searches roughly the last three months. For history,
  export headlines from the GDELT GKG tables on BigQuery (see docs/data.md) and
  load them with :func:`load_text_file`.
* NewsAPI needs a key (``NEWSAPI_KEY``) and the free plan only covers the last month.
* The Reddit API (PRAW, needs ``REDDIT_CLIENT_ID`` / ``REDDIT_CLIENT_SECRET``)
  only lists recent posts. History comes from the Arctic Shift archive API.
"""
from __future__ import annotations

import hashlib
import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
NEWSAPI_URL = "https://newsapi.org/v2/everything"
ARCTIC_SHIFT_URL = "https://arctic-shift.photon-reddit.com/api/posts/search"
COLUMNS = ["id", "timestamp", "text", "source"]
UA = {"User-Agent": "goldsent-research"}


def _frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    if df.empty:
        return df
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"].str.len() > 0]
    return df.drop_duplicates("id").sort_values("timestamp").reset_index(drop=True)


def _hash(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:16]


def fetch_gdelt(query: str, start: str, end: str, sleep: float = 1.0) -> pd.DataFrame:
    """Headlines from the GDELT DOC API, one request per day (max 250 articles per day)."""
    rows = []
    for day in pd.date_range(start, end, freq="D"):
        params = {"query": f"{query} sourcelang:english", "mode": "artlist", "format": "json",
                  "maxrecords": 250, "sort": "datedesc",
                  "startdatetime": f"{day:%Y%m%d}000000", "enddatetime": f"{day:%Y%m%d}235959"}
        try:
            resp = requests.get(GDELT_DOC_URL, params=params, timeout=60, headers=UA)
            resp.raise_for_status()
            arts = resp.json().get("articles", []) if resp.text.strip().startswith("{") else []
        except (requests.RequestException, ValueError) as e:
            log.warning("GDELT %s failed: %s", day.date(), e)
            arts = []
        for a in arts:
            rows.append({"id": _hash(a.get("url", a.get("title", ""))),
                         "timestamp": pd.to_datetime(a["seendate"], format="%Y%m%dT%H%M%SZ", utc=True),
                         "text": a.get("title", ""), "source": "gdelt:" + a.get("domain", "")})
        time.sleep(sleep)
    return _frame(rows)


def fetch_newsapi(query: str, start: str, end: str, api_key: str | None = None) -> pd.DataFrame:
    api_key = api_key or os.environ.get("NEWSAPI_KEY")
    if not api_key:
        raise RuntimeError("Set NEWSAPI_KEY to use NewsAPI")
    rows, page = [], 1
    while True:
        resp = requests.get(NEWSAPI_URL, timeout=60, params={
            "q": query, "from": start, "to": end, "language": "en", "sortBy": "publishedAt",
            "pageSize": 100, "page": page, "apiKey": api_key})
        if resp.status_code == 426 or resp.status_code == 429:  # plan limit reached
            break
        resp.raise_for_status()
        arts = resp.json().get("articles", [])
        for a in arts:
            text = " ".join(x for x in [a.get("title"), a.get("description")] if x)
            rows.append({"id": _hash(a.get("url", text)), "timestamp": a["publishedAt"],
                         "text": text, "source": "newsapi:" + (a.get("source") or {}).get("name", "")})
        if len(arts) < 100 or page >= 5:
            break
        page += 1
    return _frame(rows)


def _matches(text: str, keywords: list[str]) -> bool:
    t = text.lower()
    return any(k.lower() in t for k in keywords)


def fetch_reddit_archive(subreddits: list[str], start: str, end: str, keywords: list[str],
                         gold_subreddits: tuple[str, ...] = ("Gold", "Silverbugs"),
                         sleep: float = 0.5) -> pd.DataFrame:
    """Historical Reddit posts from the Arctic Shift archive.

    Every post from a gold-focused subreddit is kept. In general subreddits the
    archive's own keyword search (``query``, title and body) fetches only posts
    that mention a keyword, one keyword at a time; the archive does not offer
    that search for its very largest subreddits, which are then skipped with a
    warning. Dates are sent as epoch seconds, one of the archive's documented
    formats.
    """
    rows = []
    for sub in subreddits:
        queries = [None] if sub in gold_subreddits else list(keywords)
        n_before = len(rows)
        for q in queries:
            rows += _arctic_shift_posts(sub, q, start, end, sleep)
        log.info("Arctic Shift r/%s: %d posts", sub, len(rows) - n_before)
    df = _frame(rows)
    return df.drop_duplicates("id") if len(df) else df


def _arctic_shift_posts(sub: str, query: str | None, start: str, end: str, sleep: float,
                        max_retries: int = 5) -> list[dict]:
    rows = []
    after = int(pd.Timestamp(start, tz="UTC").timestamp())
    end_s = int(pd.Timestamp(end, tz="UTC").timestamp())
    retries = 0
    while after < end_s:
        params = {"subreddit": sub, "after": after, "before": end_s, "limit": 100, "sort": "asc",
                  "fields": "id,created_utc,title,selftext,subreddit"}
        if query:
            params["query"] = query
        try:
            resp = requests.get(ARCTIC_SHIFT_URL, params=params, timeout=90, headers=UA)
            if resp.status_code == 429 and retries < max_retries:
                wait = float(resp.headers.get("X-RateLimit-Reset", 30))
                log.info("Arctic Shift rate limit; waiting %.0f s", wait)
                time.sleep(min(max(wait, 1.0), 300.0))
                retries += 1
                continue
            if resp.status_code >= 500 and retries < max_retries:
                time.sleep(5 * (retries + 1))
                retries += 1
                continue
            if resp.status_code >= 400:
                detail = resp.text[:200].replace("\n", " ")
                log.warning("Arctic Shift r/%s%s stopped at %s: HTTP %d %s", sub,
                            f" '{query}'" if query else "", pd.Timestamp(after, unit="s").date(),
                            resp.status_code, detail)
                break
            body = resp.json()
            if body.get("error"):
                log.warning("Arctic Shift r/%s%s: %s", sub, f" '{query}'" if query else "", body["error"])
                break
            posts = body.get("data") or []
        except (requests.RequestException, ValueError) as e:
            log.warning("Arctic Shift r/%s after %s failed: %s", sub, pd.Timestamp(after, unit="s").date(), e)
            break
        retries = 0
        if not posts:
            break
        for p in posts:
            text = " ".join(x for x in [p.get("title"), p.get("selftext")] if x and x not in ("[removed]", "[deleted]"))
            if text:
                rows.append({"id": p["id"], "timestamp": pd.to_datetime(int(p["created_utc"]), unit="s", utc=True),
                             "text": text[:2000], "source": f"reddit:{sub}"})
        last = int(posts[-1]["created_utc"])
        if last <= after:
            last = after + 1     # many posts in the same second: step past it rather than loop
        after = last
        time.sleep(sleep)
    return rows


def fetch_reddit_recent(subreddits: list[str], keywords: list[str], limit: int = 1000,
                        gold_subreddits: tuple[str, ...] = ("Gold", "Silverbugs")) -> pd.DataFrame:
    """Recent posts through the official API (PRAW). Good for keeping data current."""
    try:
        import praw
    except ImportError as e:  # pragma: no cover - optional dependency
        raise ImportError("Install the data extras: pip install 'goldsent[data]'") from e
    reddit = praw.Reddit(client_id=os.environ["REDDIT_CLIENT_ID"],
                         client_secret=os.environ["REDDIT_CLIENT_SECRET"],
                         user_agent=os.environ.get("REDDIT_USER_AGENT", "goldsent-research"))
    rows = []
    for sub in subreddits:
        for p in reddit.subreddit(sub).new(limit=limit):
            text = f"{p.title} {p.selftext or ''}".strip()
            if sub in gold_subreddits or _matches(text, keywords):
                rows.append({"id": p.id, "timestamp": pd.to_datetime(p.created_utc, unit="s", utc=True),
                             "text": text[:2000], "source": f"reddit:{sub}"})
    return _frame(rows)


def load_text_file(path: str | Path, text_col: str = "text", time_col: str = "timestamp",
                   source: str = "file") -> pd.DataFrame:
    """Load any CSV/parquet of texts (e.g. a GDELT BigQuery export or a Kaggle headline set).

    Naive timestamps are treated as UTC.
    """
    p = Path(path)
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(df[time_col], utc=True, format="mixed"),
        "text": df[text_col].astype(str),
        "source": df["source"] if "source" in df.columns else source,
    })
    out["id"] = df["id"].astype(str) if "id" in df.columns else [_hash(f"{t}|{x}") for t, x in zip(out["timestamp"], out["text"])]
    return _frame(out.to_dict("records"))
