import numpy as np
import pytest
import pandas as pd

from goldsent.sentiment.scoring import assign_trading_day, daily_sentiment, score_texts
from goldsent.sentiment.sources import load_text_file


def test_assign_trading_day_uses_mcx_close_cutoff():
    idx = pd.DatetimeIndex(["2024-03-07", "2024-03-08", "2024-03-11"])  # Thu, Fri, Mon
    ts = pd.Series(pd.to_datetime([
        "2024-03-07 17:00:00+00:00",   # 22:30 IST Thu, before close -> Thu
        "2024-03-07 18:30:00+00:00",   # 00:00 IST Fri -> Fri
        "2024-03-08 18:05:00+00:00",   # 23:35 IST Fri, after close -> Mon
        "2024-03-09 10:00:00+00:00",   # Saturday -> Mon
        "2024-03-12 10:00:00+00:00",   # after the index -> NaT
    ]))
    out = assign_trading_day(ts, idx)
    assert out.iloc[0] == pd.Timestamp("2024-03-07")
    assert out.iloc[1] == pd.Timestamp("2024-03-08")
    assert out.iloc[2] == pd.Timestamp("2024-03-11")
    assert out.iloc[3] == pd.Timestamp("2024-03-11")
    assert pd.isna(out.iloc[4])


def test_score_cache_and_daily_aggregation(tmp_path):
    calls = []

    def fake_scorer(texts):
        calls.append(len(texts))
        return np.array([0.5 if "rally" in t else -0.5 for t in texts])

    df = pd.DataFrame({
        "id": ["a", "b", "c"],
        "timestamp": pd.to_datetime(["2024-03-07 05:00Z", "2024-03-07 06:00Z", "2024-03-08 05:00Z"]),
        "text": ["gold rally", "gold slump", "gold rally"],
        "source": "test",
    })
    cache = tmp_path / "cache.parquet"
    scored = score_texts(df, fake_scorer, cache)
    assert scored["score"].tolist() == [0.5, -0.5, 0.5]
    score_texts(df, fake_scorer, cache)
    assert calls == [3]                      # second call fully served from cache

    idx = pd.DatetimeIndex(["2024-03-07", "2024-03-08", "2024-03-11"])
    daily = daily_sentiment(scored, idx)
    assert daily.loc["2024-03-07", "score"] == 0.0 and daily.loc["2024-03-07", "count"] == 2
    assert daily.loc["2024-03-08", "score"] == 0.5
    assert daily.loc["2024-03-11", "count"] == 0 and np.isnan(daily.loc["2024-03-11", "score"])


def test_load_text_file(tmp_path):
    p = tmp_path / "headlines.csv"
    pd.DataFrame({"published": ["2024-01-02 10:00", "2024-01-02 11:00", "2024-01-02 11:00"],
                  "headline": ["Gold rises", "Gold falls", "Gold falls"]}).to_csv(p, index=False)
    df = load_text_file(p, text_col="headline", time_col="published")
    assert list(df.columns) == ["id", "timestamp", "text", "source"]
    assert len(df) == 2 and str(df["timestamp"].dt.tz) == "UTC"


def test_gold_relevance_and_direction():
    from goldsent.sentiment.gold_lexicon import relevance_and_direction as rd
    assert rd("Gold slips as stocks rally") == (1.0, -1)
    assert rd("gold prices hit record high on fed bets") == (1.0, 1)
    assert rd("Stocks and the dollar weigh on bullion, which falls") == (0.5, -1)
    assert rd("Central bank buying keeps gold in focus") == (0.5, 0)
    assert rd("Oil rises on supply cuts") == (0.0, 0)


def test_daily_gold_columns():
    df = pd.DataFrame({
        "id": ["a", "b", "c"],
        "timestamp": pd.to_datetime(["2024-03-07 05:00Z"] * 3),
        "text": ["Gold rises on weak dollar", "Gold slips as stocks rally", "Oil rises"],
        "source": "t", "score": [0.6, 0.4, 0.9],
    })
    d = daily_sentiment(df, pd.DatetimeIndex(["2024-03-07"])).iloc[0]
    assert d["count"] == 3 and d["gold_count"] == 2
    assert d["gold_dir"] == pytest.approx(0.0)               # +1, -1 and 0
    assert d["gold_score"] == pytest.approx(0.5)             # oil headline has zero gold relevance


def test_interrupted_scoring_resumes(tmp_path):
    cache = tmp_path / "news_score_cache.parquet"
    df = pd.DataFrame({"id": [f"t{i}" for i in range(10)], "timestamp": pd.Timestamp("2024-01-02", tz="UTC"),
                       "text": [f"gold {i}" for i in range(10)], "source": "t"})
    calls = []

    def crashing(texts):
        calls.append(len(texts))
        if len(calls) == 3:
            raise KeyboardInterrupt
        return np.zeros(len(texts))

    with pytest.raises(KeyboardInterrupt):
        score_texts(df, crashing, cache, chunk_size=3)
    seen = []
    score_texts(df, lambda t: seen.append(len(t)) or np.ones(len(t)), cache, chunk_size=3)
    assert sum(seen) == 4                                    # only the 4 unscored texts
    assert cache.exists() and not (tmp_path / "news_score_cache_parts").exists()


def _fake_archive(monkeypatch, fail_first=0, refuse=("wallstreetbets",)):
    """Archive with one post per subreddit on the 10th of each month; the first calls can time out."""
    from goldsent.sentiment import sources
    state = {"calls": [], "fails": fail_first}

    class Resp:
        def __init__(self, body, status=200):
            self.body, self.status_code, self.headers, self.text = body, status, {}, str(body)

        def json(self):
            return self.body

    def fake_get(url, params, timeout, headers):
        state["calls"].append(dict(params))
        if state["fails"] > 0:
            state["fails"] -= 1
            return Resp({"data": None, "error": "Timeout. Maybe slow down a bit"}, 422)
        if params["subreddit"] in refuse:
            return Resp({"error": "not supported"}, 400)
        lo, hi = params["after"], params["before"]
        assert isinstance(lo, int) and isinstance(hi, int) and hi - lo <= 31 * 86400   # month windows
        t = int((pd.Timestamp(lo, unit="s") + pd.Timedelta(days=9)).timestamp())
        posts = [{"id": f"{params['subreddit']}{params.get('title')}{t}", "created_utc": t,
                  "title": "Gold up", "selftext": ""}] if lo <= t < hi else []
        return Resp({"data": posts})

    monkeypatch.setattr(sources.requests, "get", fake_get)
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    return sources, state


def test_arctic_shift_month_windows_keyword_search_and_epoch_dates(monkeypatch):
    sources, state = _fake_archive(monkeypatch)
    df = sources.fetch_reddit_archive(["Gold", "IndiaInvestments", "wallstreetbets"], "2015-01-01", "2015-03-01",
                                      ["gold", "mcx"])
    calls = state["calls"]
    assert all("title" not in c for c in calls if c["subreddit"] == "Gold")
    assert {c["title"] for c in calls if c["subreddit"] == "IndiaInvestments"} == {"gold", "mcx"}
    assert calls[0]["after"] == 1420070400   # 2015-01-01 as epoch seconds
    # 2 months: Gold 2 posts, IndiaInvestments 2 keywords x 2 months, wallstreetbets refused
    assert df["source"].value_counts().to_dict() == {"reddit:IndiaInvestments": 4, "reddit:Gold": 2}


def test_arctic_shift_retries_timeouts_and_resumes_from_cache(monkeypatch, tmp_path):
    sources, state = _fake_archive(monkeypatch, fail_first=3)
    df = sources.fetch_reddit_archive(["Gold"], "2015-01-01", "2015-04-01", ["gold"], cache_dir=tmp_path)
    assert len(df) == 3                                  # the 422s were retried, not skipped
    assert any(c["limit"] < 100 for c in state["calls"])  # smaller pages after a timeout
    n = len(state["calls"])
    again = sources.fetch_reddit_archive(["Gold"], "2015-01-01", "2015-04-01", ["gold"], cache_dir=tmp_path)
    assert len(state["calls"]) == n and len(again) == 3  # everything came from the cache


def test_arctic_shift_gives_up_on_a_month_after_retries(monkeypatch, tmp_path):
    sources, state = _fake_archive(monkeypatch, fail_first=7)
    df = sources.fetch_reddit_archive(["Gold"], "2015-01-01", "2015-03-01", ["gold"], cache_dir=tmp_path)
    assert len(df) == 1                                  # January given up, February fetched
    assert (tmp_path / "done.txt").read_text().split() == ["Gold||2015-02"]


def test_cached_posts_from_dropped_subreddits_are_ignored(monkeypatch, tmp_path):
    sources, state = _fake_archive(monkeypatch)
    sources.fetch_reddit_archive(["Gold", "Silverbugs"], "2015-01-01", "2015-02-01", ["gold"], cache_dir=tmp_path)
    df = sources.fetch_reddit_archive(["Gold"], "2015-01-01", "2015-02-01", ["gold"], cache_dir=tmp_path)
    assert set(df["source"]) == {"reddit:Gold"}


def test_page_size_recovers_after_timeouts(monkeypatch, tmp_path):
    sources, state = _fake_archive(monkeypatch, fail_first=2)
    sources.fetch_reddit_archive(["Gold"], "2015-01-01", "2015-03-01", ["gold"])
    assert state["calls"][-1]["limit"] == 100


def test_keyword_that_keeps_timing_out_is_dropped_after_three_months(monkeypatch):
    sources, state = _fake_archive(monkeypatch, fail_first=10**6)
    df = sources.fetch_reddit_archive(["IndiaInvestments"], "2015-01-01", "2016-01-01", ["gold"])
    assert len(df) == 0
    months = {pd.Timestamp(c["after"], unit="s").strftime("%Y-%m") for c in state["calls"]}
    assert months == {"2015-01", "2015-02", "2015-03"}   # not all 12 months x 5 tries


def test_unfinished_month_is_not_requested(monkeypatch):
    sources, state = _fake_archive(monkeypatch)
    today = pd.Timestamp.now().normalize()
    sources.fetch_reddit_archive(["Gold"], (today - pd.DateOffset(months=2)).replace(day=1).strftime("%Y-%m-%d"),
                                 today.strftime("%Y-%m-%d"), ["gold"])
    assert all(pd.Timestamp(c["before"], unit="s") <= today for c in state["calls"])
    assert today.strftime("%Y-%m") not in {pd.Timestamp(c["after"], unit="s").strftime("%Y-%m") for c in state["calls"]}
