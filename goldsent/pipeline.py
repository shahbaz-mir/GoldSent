"""End-to-end steps used by the CLI: fetch sources, score text, build features."""
from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from goldsent.data import cot as cot_mod
from goldsent.data import mcx as mcx_mod
from goldsent.data import prices, store
from goldsent.features.build import FeatureSet, RawData, build_features

log = logging.getLogger(__name__)


def _period(cfg: dict) -> tuple[str, str]:
    end = cfg["period"]["end"] or pd.Timestamp.today().strftime("%Y-%m-%d")
    return cfg["period"]["start"], end


def fetch_prices(cfg: dict) -> None:
    start, end = _period(cfg)
    src = cfg["sources"]
    # International gold: LBMA PM fix (same-day usable), Yahoo COMEX futures as fallback.
    try:
        store.save(prices.fetch_lbma_gold_pm(start).loc[:end], "xau_lbma", cfg)
        log.info("Saved LBMA gold PM")
    except Exception as e:  # noqa: BLE001 - keep going with the fallback
        log.warning("LBMA download failed (%s); Yahoo %s will be used", e, src["xauusd"]["yahoo_ticker"])
    store.save(prices.fetch_yahoo({"close": src["xauusd"]["yahoo_ticker"]}, start, end), "xau_yahoo", cfg)
    if src["usdinr"]["primary"] == "csv":
        store.save(prices.load_rate_csv(src["usdinr"]["csv_path"]), "usdinr_fbil", cfg)
    store.save(prices.fetch_yahoo({"close": src["usdinr"]["yahoo_ticker"]}, start, end), "usdinr_yahoo", cfg)
    store.save(prices.fetch_yahoo(src["macro"]["yahoo"], start, end), "macro_us", cfg)
    store.save(prices.fetch_fred(src["macro"]["fred"], start), "macro_fred", cfg)
    log.info("Saved prices, FX and macro series to %s", cfg["paths"]["raw"])


def _find_investing_csv(raw_dir: Path) -> Path | None:
    """An Investing.com download saved in data/raw under any name (it has a 'Price' column)."""
    for p in sorted(raw_dir.glob("*.csv")):
        try:
            header = p.open(encoding="utf-8-sig").readline().lower()
        except OSError:
            continue
        if "price" in header and "change %" in header:
            return p
    return None


def fetch_mcx(cfg: dict) -> None:
    """Build the MCX continuous series from bhavcopies if there are any, else from a continuous CSV."""
    m = cfg["sources"]["mcx"]
    bhav_dir, cont_csv = Path(m["bhavcopy_dir"]), Path(m["continuous_csv"])
    if bhav_dir.is_dir() and any(bhav_dir.glob("*.csv")):
        log.info("Using MCX bhavcopies in %s", bhav_dir)
        contracts = mcx_mod.read_bhavcopy_dir(bhav_dir, m["symbol"])
        cont = mcx_mod.build_continuous(contracts, m["roll_days_before_expiry"], m.get("roll_rule", "oi"))
    else:
        src = cont_csv if cont_csv.exists() else _find_investing_csv(Path(cfg["paths"]["raw"]))
        if src is None:
            raise FileNotFoundError(
                "No MCX gold data found. Save your Investing.com download as\n"
                f"  {cont_csv.resolve()}\n"
                f"or put daily MCX bhavcopy CSVs in\n  {bhav_dir.resolve()}")
        log.info("Using MCX continuous series from %s", src)
        cont = mcx_mod.load_continuous_csv(src)
    store.save(cont, "mcx", cfg)
    log.info("Saved MCX continuous series: %d days, %s..%s", len(cont), cont.index[0].date(), cont.index[-1].date())


def fetch_cot(cfg: dict) -> None:
    store.save(cot_mod.fetch_cot(cfg["sources"]["cot"]["market_code"], cfg["period"]["start"]), "cot", cfg)


def fetch_trends(cfg: dict) -> None:
    """Stitch the Trends CSVs saved in sources.trends.csv_dir; fall back to pytrends if there are none."""
    t = cfg["sources"]["trends"]
    csv_dir = Path(t.get("csv_dir", "data/raw/trends"))
    files = sorted(csv_dir.glob("*.csv")) if csv_dir.is_dir() else []
    if files:
        from goldsent.data.trends import load_trends_csvs
        log.info("Reading %d Google Trends file(s) from %s", len(files), csv_dir)
        store.save(load_trends_csvs(files), "trends", cfg)
        return
    log.warning("No Trends CSVs in %s; trying pytrends, which Google often blocks. "
                "See docs/data.md for the browser download.", csv_dir.resolve())
    from goldsent.data.trends import fetch_trends as ft
    start, end = _period(cfg)
    store.save(ft(t["keyword"], t["geo"], start, end), "trends", cfg)


def fetch_text(cfg: dict, kind: str, start: str | None = None, end: str | None = None,
               method: str | None = None, bq: dict | None = None) -> None:
    """Append newly collected texts to raw/<kind>_texts.parquet."""
    from goldsent.sentiment import sources as s
    p_start, p_end = _period(cfg)
    start, end = start or p_start, end or p_end
    src = cfg["sources"]
    if kind == "news":
        method = method or "gdelt"
        if method == "bigquery":
            from goldsent.sentiment.gdelt_bq import fetch_gdelt_bigquery
            opts = {**src["news"]["bigquery"], **{k: v for k, v in (bq or {}).items() if v is not None}}
            df = fetch_gdelt_bigquery(Path(cfg["paths"]["raw"]) / "gdelt_bq", start, end,
                                      project=opts.get("project"), with_titles=opts.get("with_titles", False),
                                      max_gb=opts.get("max_gb", 900), max_per_day=opts.get("max_per_day", 100),
                                      assume_yes=opts.get("assume_yes", False))
        elif method == "gdelt":
            df = s.fetch_gdelt(src["news"]["gdelt_query"], start, end)
        else:
            df = s.fetch_newsapi(src["news"]["newsapi_query"], start, end)
    elif kind == "social":
        method = method or "archive"
        r = src["reddit"]
        df = (s.fetch_reddit_archive(r["subreddits"], start, end, r["keywords"],
                                     cache_dir=Path(cfg["paths"]["raw"]) / "reddit_archive_cache")
              if method == "archive"
              else s.fetch_reddit_recent(r["subreddits"], r["keywords"]))
    else:
        raise ValueError(kind)
    append_texts(df, kind, cfg)


def append_texts(df: pd.DataFrame, kind: str, cfg: dict) -> None:
    old = store.load(f"{kind}_texts", cfg)
    if old is not None:
        df = pd.concat([old, df]).drop_duplicates("id", keep="last")
    df = df.sort_values("timestamp").reset_index(drop=True)
    p = Path(cfg["paths"]["raw"])
    p.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p / f"{kind}_texts.parquet")
    log.info("%s texts: %d total", kind, len(df))


def score_text(cfg: dict, kind: str, scorer=None) -> None:
    from goldsent.sentiment.scoring import TransformerScorer, daily_sentiment, score_texts
    texts = store.load(f"{kind}_texts", cfg)
    if texts is None:
        raise FileNotFoundError(f"No {kind} texts; run `goldsent fetch {kind}` or `goldsent import-text` first")
    mcx = store.load("mcx", cfg)
    if mcx is None:
        raise FileNotFoundError("Run `goldsent fetch mcx` first: text is aggregated on MCX trading days")
    if scorer is None:
        s = cfg["sentiment"]
        model = s["news_model"] if kind == "news" else s["social_model"]
        scorer = TransformerScorer(model, s["batch_size"], s["device"])
    interim = Path(cfg["paths"]["interim"])
    interim.mkdir(parents=True, exist_ok=True)
    scored = score_texts(texts, scorer, interim / f"{kind}_score_cache.parquet")
    cal = cfg["calendar"]
    daily = daily_sentiment(scored, pd.DatetimeIndex(mcx.index), cal["timezone"], cal["mcx_close_time"])
    store.save(daily, f"{kind}_daily", cfg, kind="interim")
    log.info("Saved daily %s sentiment (%d days with texts)", kind, int((daily["count"] > 0).sum()))


def load_raw(cfg: dict) -> RawData:
    L = cfg["lags"]
    mcx = store.load("mcx", cfg)
    if mcx is None:
        raise FileNotFoundError("No MCX data; run `goldsent fetch mcx`")
    lbma, yahoo = store.load("xau_lbma", cfg), store.load("xau_yahoo", cfg)
    if cfg["sources"]["xauusd"]["primary"] == "lbma" and lbma is not None:
        xau, xau_lag = lbma, L["lbma"]
    elif yahoo is not None:
        xau, xau_lag = yahoo, L["yahoo_us"]
    else:
        raise FileNotFoundError("No XAUUSD data; run `goldsent fetch prices`")
    fbil = store.load("usdinr_fbil", cfg)
    if cfg["sources"]["usdinr"]["primary"] == "csv" and fbil is not None:
        fx, fx_lag = fbil, L["fbil"]
    else:
        fx, fx_lag = store.load("usdinr_yahoo", cfg), L["yahoo_fx"]
    log.info("XAUUSD source: %s (lag %d), USD/INR lag %d", "LBMA" if xau is lbma else "Yahoo", xau_lag, fx_lag)
    return RawData(
        mcx=mcx[["close", "ret", "volume", "open_interest"]], xau=xau, usdinr=fx,
        macro_us=store.load("macro_us", cfg), macro_fred=store.load("macro_fred", cfg),
        cot=store.load("cot", cfg), trends=store.load("trends", cfg),
        wgc=_load_wgc(cfg), india_monthly=_load_india_monthly(cfg),
        news_daily=store.load("news_daily", cfg, kind="interim"),
        social_daily=store.load("social_daily", cfg, kind="interim"),
        lags={"xau": xau_lag, "usdinr": fx_lag, "macro_us": L["yahoo_us"], "macro_fred": L["fred"]},
    )


def _load_wgc(cfg: dict):
    p = cfg["sources"]["wgc"]["csv_path"]
    if Path(p).exists():
        from goldsent.data.wgc import load_wgc_csv
        return load_wgc_csv(p)
    return None


def _load_india_monthly(cfg: dict):
    p = cfg["sources"].get("india_monthly", {}).get("csv_path")
    if p and Path(p).exists():
        from goldsent.data.india_monthly import load_india_monthly_csv, monthly_features
        return monthly_features(load_india_monthly_csv(p))
    return None


def build(cfg: dict, calendar_path: str | None = None) -> FeatureSet:
    raw = load_raw(cfg)
    fs = build_features(raw, cfg, calendar_path)
    fs.save(cfg["paths"]["processed"])
    missing = [g for g in ["cross_market", "macro", "demand", "positioning", "news", "social"] if g not in fs.groups]
    if missing:
        log.warning("Feature groups not available (models will run without them): %s", ", ".join(missing))
    log.info("Feature table: %d days x %d features, %s..%s", *fs.X.shape, fs.X.index[0].date(), fs.X.index[-1].date())
    return fs
