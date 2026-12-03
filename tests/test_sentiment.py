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


def test_arctic_shift_uses_epoch_dates_keyword_search_and_paginates(monkeypatch):
    from goldsent.sentiment import sources

    calls = []

    class Resp:
        def __init__(self, data, status=200):
            self._data, self.status_code, self.headers, self.text = data, status, {}, ""

        def json(self):
            return {"data": self._data}

    def fake_get(url, params, timeout, headers):
        calls.append(dict(params))
        if params["subreddit"] == "wallstreetbets":
            return Resp([], status=400)          # archive refuses keyword search on huge subreddits
        after = params["after"]
        assert isinstance(after, int) and isinstance(params["before"], int)
        if after < 1420070400 + 200:              # two pages, then empty
            t = after + 100
            return Resp([{"id": f"{params['subreddit']}{t}", "created_utc": t, "title": "Gold up", "selftext": ""}])
        return Resp([])

    monkeypatch.setattr(sources.requests, "get", fake_get)
    monkeypatch.setattr(sources.time, "sleep", lambda s: None)
    df = sources.fetch_reddit_archive(["Gold", "IndiaInvestments", "wallstreetbets"], "2015-01-01", "2015-02-01",
                                      ["gold", "mcx"])
    gold_calls = [c for c in calls if c["subreddit"] == "Gold"]
    assert all("query" not in c for c in gold_calls)
    india = [c for c in calls if c["subreddit"] == "IndiaInvestments"]
    assert {c["query"] for c in india} == {"gold", "mcx"}
    assert gold_calls[0]["after"] == 1420070400   # 2015-01-01 as epoch seconds
    # Gold: 2 posts; IndiaInvestments: same ids from both keyword searches are de-duplicated
    assert df["source"].value_counts().to_dict() == {"reddit:Gold": 2, "reddit:IndiaInvestments": 2}
