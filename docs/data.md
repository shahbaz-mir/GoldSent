# Getting the data

| Source | How | Key needed |
|---|---|---|
| LBMA Gold PM | `goldsent fetch prices` (prices.lbma.org.uk JSON) | no |
| COMEX gold, USD/INR, DXY, VIX, crude | `goldsent fetch prices` (yfinance) | no |
| 10-year real yield (DFII10) | `goldsent fetch prices` (FRED CSV) | no |
| MCX gold futures | `goldsent fetch mcx-download` (or manual bhavcopy download), then `goldsent fetch mcx` | no |
| CFTC COT | `goldsent fetch cot` (publicreporting.cftc.gov) | no |
| Google Trends | `goldsent fetch trends` (pytrends, unofficial and rate-limited) | no |
| WGC India demand | prepare a CSV by hand (see `goldsent/data/wgc.py`) | free WGC login |
| News headlines | GDELT (recent), NewsAPI (recent), or import a history file | NewsAPI: `NEWSAPI_KEY` |
| Reddit posts | Arctic Shift archive (history), PRAW (recent) | PRAW: `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` |

## MCX bhavcopy

MCX has no free bulk API. The loader reads the daily *BhavCopyDateWise* CSV from
mcxindia.com (*Market Data → Bhavcopy*), the same file with columns `Date, Instrument Name,
Symbol, Expiry Date, Option Type, ...`. Save one file per trading day (any names) in
`data/raw/mcx_bhavcopy/`. Only `FUTCOM` rows with symbol exactly `GOLD` (the 1 kg contract)
are kept. GOLDM, GOLDGUINEA, GOLDPETAL, GOLDTEN and options are ignored.

**Downloading many days.** `goldsent fetch mcx-download --start 2016-01-01` fetches one
bhavcopy per weekday from the endpoint behind the MCX bhavcopy page and saves the GOLD
futures rows as `bhav_YYYYMMDD.csv` in the same layout as the page's CSV download. It waits
1.5 s between requests (about 70 minutes for ten years) and skips days already saved, so you
can stop and rerun it to resume. Days that return no GOLD rows (holidays) are listed in
`_no_trading_days.txt`. Delete that file to retry them. MCX doesn't document this endpoint
and blocks scripted requests from many networks (HTTP 403). If that happens, use the
Investing.com download below.

**Investing.com (simplest).** Sign in (free account) at investing.com, open *MCX Gold
Futures → Historical Data*, set the time frame to Daily and the date range to 2016 through
today, click *Download*, and save the file as `data/raw/mcx_gold_continuous.csv`. Then run
`goldsent fetch mcx`. This series has no open interest, and Investing.com rolls the contract
on its own schedule, so the return on about six roll days a year includes the gap between
contracts. It's fine for a first run. Use bhavcopies for final results if you can get them.

Note that the *Historical Data → Date Wise / Year Wise* reports on mcxindia.com only contain
traded lots and turnover, with no prices or open interest. They can't be used here.

**How much history.** The default evaluation trains on 4 years, tunes on 6 months and tests
on 3-month blocks. That means at least 5 years of daily files before the first test result.
The paper's period (2015 to now) is about 2,900 trading days. If you start later, lower
`evaluation.initial_train_years`.

**Rolling.** The continuous series moves to the next GOLD contract as soon as that contract
has more open interest (`roll_rule: oi`), and never holds a contract within 5 days of expiry.
MCX GOLD expires in even months (Feb, Apr, Jun, Aug, Oct, Dec), so the series usually rolls
about a month before each expiry. Returns are always measured within one contract, so rolls
don't create jumps.

If you already have a continuous series from another vendor, save it as
`data/raw/mcx_gold_continuous.csv` with columns `date, close, volume, open_interest, ret`.
Include `ret` (the same-contract log return) if you can. Otherwise returns are taken from the
closes and include roll jumps.

## Historical news (GDELT on BigQuery)

The GDELT DOC API only covers about the last three months. `goldsent fetch news --method
bigquery` reads gold articles from the GDELT GKG table on Google BigQuery, which covers every
article since 18 Feb 2015. The BigQuery *sandbox* is free with a Google account (no card)
and allows 1,000 GB of scanning per month.

**One-time setup on a Mac**

1. Go to https://console.cloud.google.com, sign in, and create a project (top bar → project
   picker → *New project*). Name it, e.g. `goldsent`, and note its **Project ID**.
2. Open https://console.cloud.google.com/bigquery once with that project selected. This
   turns on the BigQuery sandbox.
3. Install the Google Cloud command-line tool. Download the macOS package from
   https://cloud.google.com/sdk/docs/install, or with Homebrew run `brew install --cask google-cloud-sdk`.
4. Sign in so Python can use BigQuery as you. Replace `YOUR_PROJECT_ID`:
   ```
   gcloud auth application-default login
   gcloud auth application-default set-quota-project YOUR_PROJECT_ID
   ```
5. Install the extra packages: `pip install -e ".[all]"`

**Download**

```
goldsent fetch news --method bigquery --project YOUR_PROJECT_ID --start 2015-02-18
```

It first does a free dry run and prints how many GB each year will scan, then asks before
running. Each year is saved to `data/raw/gdelt_bq/` as it finishes. If the run would go over
`--max-gb` (default 900), it stops, and rerunning next month fetches the remaining years.

By default only article URLs are scanned, and the headline is rebuilt from the URL (for
example `.../gold-prices-hit-record-as-dollar-slides`). `--with-titles` also reads page
titles. The text is better, but the scan is several times bigger. URLs mentioning gold medals,
Goldman, golden or Gold Coast are filtered out. At most 100 headlines per day are kept, after
syndicated duplicates are removed (`sources.news.bigquery.max_per_day`).

Then score and rebuild:

```
goldsent score news       # FinBERT; uses the Apple GPU (mps) when available
goldsent build
goldsent evaluate
```

Any other headline file can be added with `goldsent import-text news file.csv` (columns
`timestamp, text`; timestamps without a timezone are read as UTC).

## When text counts for a trading day

Texts are converted to IST. Anything published before 23:30 IST on day t (the conservative
MCX gold close) counts for day t. Anything later, or on a holiday, counts for the next
trading day. Days with no texts get score 0 and count 0.
