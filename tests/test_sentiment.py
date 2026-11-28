import numpy as np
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
