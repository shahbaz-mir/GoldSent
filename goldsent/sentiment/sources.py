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
                         sleep: float = 1.5, cache_dir: str | Path | None = None,
                         max_failed_months: int = 3) -> pd.DataFrame:
    """Historical Reddit posts from the Arctic Shift archive.

    Every post from a gold-focused subreddit is kept. In general subreddits the
    archive's own keyword search on titles (``title``) fetches only posts
    whose title mentions a keyword, one keyword at a time. Dates are sent as epoch seconds.

    The archive times out (HTTP 422) on long date ranges, so each subreddit and
    keyword is fetched one calendar month at a time, slowly, with retries. With
    ``cache_dir`` every finished month is saved there, so an interrupted or partly
    failed run continues where it stopped when run again.
    """
    cache = _ArchiveCache(cache_dir) if cache_dir else None
    wanted = {f"reddit:{s}" for s in subreddits}
    # Cached posts from subreddits no longer in the list are left out, so coverage stays even.
    rows = [r for r in cache.rows if r["source"] in wanted] if cache else []
    months = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="M")
    end_ts = pd.Timestamp(end, tz="UTC")
    complete_before = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=2)
    failed = 0
    for sub in subreddits:
        queries = [None] if sub in gold_subreddits else list(keywords)
        n_sub = 0
        for q in queries:
            streak = 0
            for m in months:
                key = f"{sub}|{q or ''}|{m}"
                if cache and key in cache.done:
                    continue
                lo = max(m.start_time.tz_localize("UTC"), pd.Timestamp(start, tz="UTC"))
                hi = min((m + 1).start_time.tz_localize("UTC"), end_ts)
                if lo >= hi or hi > complete_before:
                    continue          # unfinished month: fetched once it is over
                got, ok = _arctic_shift_posts(sub, q, lo, hi, sleep)
                rows += got
                n_sub += len(got)
                if not ok:
                    failed += 1
                    streak += 1
                    if streak >= max_failed_months:
                        log.warning("Arctic Shift r/%s%s: %d months in a row failed; giving up on it for this "
                                    "run", sub, f" '{q}'" if q else "", streak)
                        break
                else:
                    streak = 0
                    if cache:
                        cache.mark(key, got)
        log.info("Arctic Shift r/%s: %d new posts", sub, n_sub)
    if failed:
        log.warning("%d subreddit-months could not be fetched. Run the same command again later to "
                    "fill them in%s.", failed, "" if cache else " (no cache directory, so everything is refetched)")
    df = _frame(rows)
    return df.drop_duplicates("id") if len(df) else df


class _ArchiveCache:
    """Finished subreddit-months and their posts, so reruns only fetch what is missing."""

    def __init__(self, directory):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.done_path, self.rows_path = self.dir / "done.txt", self.dir / "posts.parquet"
        self.done = set(self.done_path.read_text().split("\n")) - {""} if self.done_path.exists() else set()
        self.rows = (pd.read_parquet(self.rows_path).to_dict("records") if self.rows_path.exists() else [])

    def mark(self, key: str, rows: list[dict]) -> None:
        if rows:
            self.rows += rows
            pd.DataFrame(self.rows, columns=COLUMNS).to_parquet(self.rows_path)
        self.done.add(key)
        with open(self.done_path, "a") as f:
            f.write(key + "\n")


def _arctic_shift_posts(sub: str, query: str | None, lo: pd.Timestamp, hi: pd.Timestamp, sleep: float,
                        max_retries: int = 4) -> tuple[list[dict], bool]:
    """Posts in [lo, hi). Returns (posts, finished); finished is False if the archive kept failing."""
    rows = []
    after, end_s = int(lo.timestamp()), int(hi.timestamp())
    label = f"r/{sub}" + (f" '{query}'" if query else "") + f" {lo:%Y-%m}"
    retries, limit = 0, 100
    while after < end_s:
        params = {"subreddit": sub, "after": after, "before": end_s, "limit": limit, "sort": "asc",
                  "fields": "id,created_utc,title,selftext,subreddit"}
        if query:
            params["title"] = query   # title-only search: the archive times out on title+body search
        try:
            resp = requests.get(ARCTIC_SHIFT_URL, params=params, timeout=90, headers=UA)
            status = resp.status_code
        except requests.RequestException as e:
            status, resp = None, e
        if status == 200:
            try:
                body = resp.json()
            except ValueError:
                body = {"error": "invalid JSON"}
            if not body.get("error"):
                retries = 0
                limit = min(100, limit * 2)   # back to full pages once the archive copes again
                posts = body.get("data") or []
                for p in posts:
                    text = " ".join(x for x in [p.get("title"), p.get("selftext")]
                                    if x and x not in ("[removed]", "[deleted]"))
                    if text:
                        rows.append({"id": p["id"], "timestamp": pd.to_datetime(int(p["created_utc"]), unit="s", utc=True),
                                     "text": text[:2000], "source": f"reddit:{sub}"})
                if len(posts) < params["limit"]:
                    return rows, True
                last = int(posts[-1]["created_utc"])
                after = last if last > after else after + 1   # many posts in one second: step past it
                time.sleep(sleep)
                continue
            status = 422  # an error inside a 200 reply: treat like a timeout
        # Timeouts (422), rate limits (429) and server errors: wait longer each time, then try again.
        if status in (422, 429) or status is None or status >= 500:
            if retries >= max_retries:
                log.warning("Arctic Shift %s: still failing after %d tries, skipped for now", label, retries)
                return rows, False
            wait = 10 * 2 ** retries
            if status == 429:
                wait = max(wait, float(resp.headers.get("X-RateLimit-Reset", 0) or 0))
            if status == 422 and limit > 25:
                limit //= 2          # smaller pages are cheaper for the archive
            retries += 1
            log.info("Arctic Shift %s: %s, waiting %.0f s (try %d of %d)", label,
                     f"HTTP {status}" if status else "connection error", min(wait, 600), retries, max_retries)
            time.sleep(min(wait, 600))
            continue
        detail = resp.text[:200].replace("\n", " ")
        log.warning("Arctic Shift %s: HTTP %s %s; skipped", label, status, detail)
        return rows, status == 400 and bool(query)   # keyword search refused for this subreddit: nothing to retry
    return rows, True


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
