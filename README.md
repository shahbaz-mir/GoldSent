# GoldSent

Code for **GoldSent: An Attention-based Hybrid Model for Gold Price Forecasting using
Cross-Market Sentiment Analysis**. It forecasts whether MCX gold futures (primary) and
XAUUSD (secondary) go up or down over the next 1, 3 and 7 trading days. It combines
prices from both markets, USD/INR and the implied domestic premium, India policy and
festival calendars, Google Trends, CFTC COT positioning, FinBERT news sentiment,
RoBERTa Reddit sentiment and macro drivers. It then tests whether that beats simpler
models under walk-forward evaluation.

```
sources ──► point-in-time feature table ──► walk-forward folds ──► benchmarks + GoldSent ──► report
            (Table II, no look-ahead)        (Section V-B)          (Table III, ablation)     (PT, DM, subsets)
```

## Result

The pre-registered evaluation of 4 December 2026 (`docs/preregistration.md`) is negative. Adding
the India demand data (Google Trends, import-parity gap) and Reddit sentiment did not lower the
Brier loss in any of the six pre-registered comparisons after Holm correction (smallest adjusted
p = 0.23), and no model beats chance or the price-only benchmark once all tests in the run are
corrected. The six models were frozen for a forward test; the confirmatory result is due in June
2027. The manuscript reporting this is in `paper/` (Markdown source, Word and PDF).

## Quick start

```bash
pip install -e ".[all]"        # or ".[deep,dev]" to skip the NLP and data extras
goldsent demo --quick          # whole pipeline on SYNTHETIC data, about a minute on CPU
pytest
```

`goldsent demo` (without `--quick`) runs every benchmark and the ablation on synthetic data.
Synthetic numbers mean nothing. They only show that the pipeline works.

## Running on real data

```bash
goldsent fetch prices          # LBMA gold PM (Yahoo GC=F fallback), USD/INR, DXY, VIX, crude, FRED real yield
goldsent fetch mcx-download --start 2016-01-01   # daily MCX bhavcopies (see docs/data.md)
goldsent fetch mcx             # builds the continuous GOLD series from those files
goldsent fetch cot             # CFTC disaggregated COT, COMEX gold
goldsent fetch trends          # stitches Google Trends CSVs from data/raw/trends/ (docs/data.md)

goldsent fetch news            # GDELT, last ~3 months only; use import-text for history
goldsent import-text news my_headlines.csv --text-col title --time-col published_at
goldsent fetch social          # Reddit history via the Arctic Shift archive
goldsent score news            # FinBERT  -> daily score/count before the MCX close
goldsent score social          # RoBERTa  -> daily score/count

goldsent build                 # data/processed/: features, targets, groups
goldsent evaluate --ablation --targets mcx,xauusd --horizons 1,3,7
```

Each evaluation writes `runs/<timestamp>/` with `report.md`, `metrics.csv`, `dm_tests.csv`,
`predictions.parquet`, `attention_by_group.csv`, `permutation_importance.csv` and `verdict.csv`.
The report opens with a **Verdict**: only claims that survive a Holm correction across every
test in the run are listed there. Directional tests use Newey-West errors (h-1 lags), so
overlapping 3- and 7-day labels are not counted as independent. `--repeats 3` reruns
everything with three seeds and adds a run-to-run spread table (headline numbers always come
from the first run, so no seed is picked after seeing results). Any source you skip is left out, and
models that need it run without it. `goldsent models` lists every model and its inputs.

### Testing new data honestly

`docs/preregistration.md` fixes, before the run, which models are compared and how. Then:

```bash
goldsent evaluate --prereg --repeats 3   # with vs without the new demand and social data
goldsent freeze                          # save the trained models for the forward test
# ... months later, after fetching fresh data and `goldsent build`:
goldsent forward runs/frozen-YYYYMMDD    # score the frozen models on the days after the freeze
```

The report then opens with **Pre-registered test: does the new data help?**

### Results website

```bash
goldsent serve                 # opens http://localhost:8000 in your browser
```

A local website for every run in `runs/`, written in plain language for non-specialists: a
one-line answer first, then how the test works, one card per horizon (best model and GoldSent
against the coin-flip zone), every model side by side (all days, festival days, wild-swing days),
results that only looked good before the multiple-testing correction, what happens when each
data source is removed (ablation, or permutation importance when no ablation was run), seed
spread, and a glossary. The full tables (metrics, every corrected test, Brier and
Diebold-Mariano, importance, attention, models, report.md) sit in a "For researchers" section.
It reads the run folders on each request and checks for new runs every 20 seconds, so a fresh
`goldsent evaluate` shows up without restarting. Older runs that only have `report.md` work
too. It listens on 127.0.0.1 only. Options: `--port 9000`, `--runs other/folder`, `--no-browser`.
Stop it with Ctrl+C.

Settings live in `goldsent/default_config.yaml`. Override them with `goldsent --config my.yaml ...`
(see `configs/example.yaml`).

## How the paper maps to the code

| Paper | Code |
|---|---|
| Table II variables and availability rules | `goldsent/features/build.py`, `features/alignment.py` |
| Eq. 1 implied domestic premium | `goldsent/features/cross_market.py` |
| Duty, RBI MPC, Dhanteras, Akshaya Tritiya, wedding season | `goldsent/features/calendar.py`, `goldsent/reference/india_calendar.yaml` |
| MCX near-month continuous contract | `goldsent/data/mcx.py` |
| COT, Trends, WGC, prices, FRED | `goldsent/data/` |
| FinBERT / RoBERTa sentiment, before the MCX close | `goldsent/sentiment/` |
| Table III benchmarks, ablation | `goldsent/models/registry.py` |
| LSTM encoder with attention-based fusion | `goldsent/models/neural.py` (`GoldSentNet`) |
| Expanding window, 6-month tune, 3-month test, h-day gap | `goldsent/evaluation/walk_forward.py` |
| Balanced accuracy, MCC, F1, Pesaran–Timmermann (plain and overlap-robust), Diebold–Mariano, Holm | `goldsent/evaluation/metrics.py` |
| Permutation importance per feature group | `goldsent/evaluation/runner.py` (`permutation_losses`) |
| Festival and high-volatility subsets | `goldsent/evaluation/runner.py` |

### The GoldSent model

Each feature group (MCX prices, XAUUSD prices, cross-market, macro, policy, seasonal, demand,
COT, news, social) gets its own linear projection and LSTM encoder. Temporal attention runs
over the look-back window. A second attention layer scores the ten group summaries and gates
each one by its weight before the output head. Those weights are saved for every forecast day
(`attention_by_group.csv`), so you can see which sources the model relied on.

### Choices the paper leaves open

* **Timing of US closes.** COMEX/Yahoo gold, DXY, VIX, crude and FRED settle after the MCX
  close of the same calendar day in India. They are therefore lagged one day (`lags` in the
  config). The LBMA PM fix (15:00 London) comes before the MCX close and is used the same
  day. Table II says "same day close" for these series. With US closes that would leak
  several hours of future information into MCX forecasts.
* **XAUUSD target** runs from the first XAU print after the MCX close on day t, so it never
  overlaps information already in the features.
* **COT** positions (Tuesday) are used from the Saturday after the Friday release, which in
  practice means Monday's MCX session.
* **Single-market benchmark.** "MCX only" drops XAUUSD prices and the cross-market block.
  "XAUUSD only" also drops the India-specific groups.
* **Tuning.** Neural models use early stopping on the validation block. The tree model picks
  its depth and learning rate there. Nothing is refit on validation data.

## Not built yet

* TimeGAN augmentation and LLM explanations (Section III-G).
* Daily FBIL USD/INR download. Yahoo is used, or put the FBIL file at `sources.usdinr.csv_path`.
* Dealer premiums and retail jewellery sales, which the paper also excludes.

## Verify before publishing results

`goldsent/reference/india_calendar.yaml` (festival, MPC and duty dates) was compiled without
checking each entry against the official notices. Check it against RBI, CBIC and a panchang.
The LBMA, CFTC, GDELT and Arctic Shift endpoints were written to their public documentation
but could not be reached from the build environment. Run each `fetch` once and check the output.
