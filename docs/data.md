# Getting the data

| Source | How | Key needed |
|---|---|---|
| LBMA Gold PM | `goldsent fetch prices` (prices.lbma.org.uk JSON) | no |
| COMEX gold, USD/INR, DXY, VIX, crude | `goldsent fetch prices` (yfinance) | no |
| 10-year real yield (DFII10) | `goldsent fetch prices` (FRED CSV) | no |
| MCX gold futures | `goldsent fetch mcx-download` (or manual bhavcopy download), then `goldsent fetch mcx` | no |
| CFTC COT | `goldsent fetch cot` (publicreporting.cftc.gov) | no |
| Google Trends | download CSVs in the browser, then `goldsent fetch trends` (see below) | no |
| WGC India demand | prepare a CSV by hand (see below) | free WGC login |
| India gold imports, gold ETF flows | prepare a CSV by hand (see below) | no |
| Import parity gap | computed from MCX, gold, USD/INR and the duty in `india_calendar.yaml` | no |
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

## India demand and social data

These feed the `demand` and `social` groups that the pre-registered test
(`docs/preregistration.md`) is about. Start every series in 2014 if you can: the yearly-change
features need 12 months of history before the first day used.

### Google Trends (about 20 minutes)

pytrends, the unofficial Python client, is no longer reliable, so download the files in a browser.

1. Open https://trends.google.com/trends/explore, set the region to **India** and type the
   search term **gold price**.
2. Set the time range to **Custom time range**, for example 1 Jan 2014 to 31 Dec 2018. For windows
   this long the current Trends site gives **monthly** numbers. That is fine: each month is
   stamped at its last day and used only from a week after it ends. All files must have the same
   frequency, so download every window with the same length. Because the numbers are monthly
   anyway, a **single file from 1 Jan 2014 to today** also works.
3. Click the download icon (arrow) on the *Interest over time* chart. Save the CSV into
   `data/raw/trends/` (any name).
4. Repeat for the windows 1 Jun 2018 to 31 May 2023 and 1 Dec 2022 to today. Each window must
   overlap the previous one by at least 6 months: that overlap is how the files are put on one
   scale.
5. Optional: do the same for **gold rate** (same windows). Terms are averaged.
6. Run `goldsent fetch trends`. It prints the weeks and terms it found.

### Reddit (1–2 hours, unattended)

```
goldsent fetch social --method archive --start 2015-01-01
goldsent score social
```

This reads r/Gold, r/IndiaInvestments and r/IndianStockMarket from the Arctic Shift archive
(no key needed). r/Gold is read in full; in the other two the archive's keyword search fetches
only posts whose title mentions gold, XAU, bullion or MCX. r/Silverbugs and r/wallstreetbets are no
longer in the default list: they are very large, which made the download take more than a day,
and they say little about Indian demand. Posts already cached from them are ignored.

The archive times out on long date ranges ("Timeout. Maybe slow down a bit"), so the download
asks for one month at a time, pauses between requests and retries timeouts with growing waits.
That makes it slow (about 1–2 hours) but steady. Every finished month is saved in
`data/raw/reddit_archive_cache/`. If the run is interrupted, or ends saying some months could
not be fetched, run the same command again: it only fetches what is missing. The current month is skipped until it is
over. If one keyword keeps timing out for three months in a row, it is given up for that run
rather than retried for hours. Indian subreddits had few gold posts
before about 2019, so the early years are thin. X/Twitter is not included: its API is paid.

### WGC quarterly India demand (about 15 minutes)

Sign in (free) at https://www.gold.org/goldhub, open *Data → Gold Demand Trends*, and download
the full data file. From the India rows, copy jewellery and bar & coin demand in tonnes into
`data/raw/wgc_india_demand.csv`:

```
quarter,release_date,jewellery_t,bar_coin_t
2014Q1,2014-05-15,190.3,66.1
```

(The numbers in these examples only show the format.)

`release_date` is when that quarter's *Gold Demand Trends* report came out (usually about a
month after the quarter ends; the report pages on gold.org show the date). A row is only used
from the day after it.

### Monthly gold imports and gold ETF flows (optional, about 30 minutes)

Make `data/raw/india_monthly.csv`:

```
month,release_date,gold_imports_usd_mn,etf_flow_inr_cr
2014-01,,1100.0,-120.5
```

* `gold_imports_usd_mn`: India's gold imports that month, USD million. Source: the Ministry of
  Commerce monthly trade press release, or https://tradestat.commerce.gov.in (HS code 7108).
* `etf_flow_inr_cr`: net inflow into Indian gold ETFs that month, INR crore. Source: AMFI's
  monthly data (amfiindia.com, *Gold ETF* row), or the World Gold Council ETF flow sheet.
* `release_date` can be left blank: the row is then used from 45 days after the month ends,
  which is later than both are normally published. Either data column can be blank too.

These change slowly, so expect little from them at 1- to 7-day horizons. Skip them if time is short.

### Import parity gap (nothing to download)

`parity_gap` is the MCX price divided by the landed cost of imported gold (world price x USD/INR
x (1 + import duty)), minus one. A positive gap means Indian buyers are paying above import
parity; a negative one means dealers are offering discounts, a classic sign of weak local
demand. It uses the duty dates in `goldsent/reference/india_calendar.yaml`, so keep that file
current. MCX futures also carry a cost of carry, and the Investing.com series jumps on roll
days, so read the level as approximate.

## When text counts for a trading day

Texts are converted to IST. Anything published before 23:30 IST on day t (the conservative
MCX gold close) counts for day t. Anything later, or on a holiday, counts for the next
trading day. Days with no texts get score 0 and count 0.
