import re

import pandas as pd
import pytest

from goldsent.sentiment import gdelt_bq as g


@pytest.mark.parametrize("url,expected", [
    ("https://www.reuters.com/markets/commodities/gold-hits-record-as-dollar-slides-2024-03-08/",
     "gold hits record as dollar slides"),
    ("https://economictimes.com/markets/gold-prices-today-mcx-gold-futures-fall/articleshow/98765432.cms",
     "gold prices today mcx gold futures fall"),
    ("https://example.com/news/12345", None),
])
def test_slug_to_text(url, expected):
    assert g.slug_to_text(url) == expected


@pytest.mark.parametrize("url,keep", [
    ("https://x.com/gold-prices-rise-on-fed-bets", True),
    ("https://x.com/mcx-gold-futures-slip", True),
    ("https://x.com/olympics-gold-medal-for-india", False),
    ("https://x.com/goldman-sachs-raises-target", False),
    ("https://x.com/golden-globes-winners-list", False),
    ("https://x.com/gold-coast-weather-today", False),
])
def test_url_filters(url, keep):
    u = url.lower()
    passed = bool(re.search(g.GOLD_RE, u) and re.search(g.CONTEXT_RE, u) and not re.search(g.EXCLUDE_RE, u))
    assert passed == keep


class _Job:
    def __init__(self, gb=0, df=None):
        self.total_bytes_processed = gb * 1e9
        self._df = df

    def to_dataframe(self):
        return self._df


class _Client:
    def __init__(self):
        self.queries = []

    def query(self, sql, job_config=None):
        year = re.search(r"TIMESTAMP\('(\d{4})", sql).group(1)
        if job_config:
            return _Job(gb=400)
        self.queries.append(year)
        return _Job(df=pd.DataFrame({
            "date": [int(f"{year}0305093000"), int(f"{year}0305100000"), int(f"{year}0306120000")],
            "url": [f"https://a.com/gold-prices-rise-{year}", f"https://b.com/gold-prices-rise-{year}",
                    "https://c.com/gold-slips-as-dollar-firms"],
            "source": ["a.com", "b.com", "c.com"],
        }))


def test_fetch_by_year_with_budget_and_resume(tmp_path, capsys):
    client = _Client()
    df = g.fetch_gdelt_bigquery(tmp_path, "2015-01-01", "2017-12-31", max_gb=900, assume_yes=True, client=client)
    # 2015 starts at GKG's first day; 400 GB per year, so the third year would exceed 900 GB
    assert client.queries == ["2015", "2016"]
    assert "Stopping before 2017" in capsys.readouterr().out
    assert len(df) == 4                       # syndicated duplicate on the same day dropped
    assert str(df["timestamp"].dt.tz) == "UTC"
    files = sorted(p.name for p in tmp_path.glob("*.parquet"))
    assert files[0].startswith("gdelt_urls_20150218")
    # rerun fetches only the missing year
    client2 = _Client()
    g.fetch_gdelt_bigquery(tmp_path, "2015-01-01", "2017-12-31", max_gb=900, assume_yes=True, client=client2)
    assert client2.queries == ["2017"]


def test_query_reads_titles_only_when_asked():
    assert "Extras" not in g.build_query("2020-01-01", "2021-01-01", with_titles=False)
    assert "PAGE_TITLE" in g.build_query("2020-01-01", "2021-01-01", with_titles=True)
    with pytest.raises(ValueError):
        g.build_query("2020-01-01'; DROP", "2021-01-01", False)
