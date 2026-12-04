# Pre-registration: does social and India demand data help?

Written and committed **before** the new data was added to any run. The git history of this
file is the record of what was decided in advance. If anything here changes after a result has
been seen, the change and the reason go in the "Changes" section at the end, and the result
is reported as exploratory, not confirmatory.

## Background

The strict run of November 2026 (3 seeds, Holm correction) found that no model beats chance
or the price-only baseline for MCX gold direction at 1, 3 or 7 days. Two input groups from the
paper were empty in that run: **social** (no Reddit data) and **demand** (no Google Trends,
WGC or other India demand data). This test asks one question: does adding them help?

## What is new

| Group | Inputs | Source |
|---|---|---|
| demand | `parity_gap`, `parity_gap_chg5`: MCX price over the landed cost of imported gold (world price x USD/INR x (1 + import duty)) | already downloaded data + `india_calendar.yaml` |
| demand | `trends`, `trends_chg`: Google Trends India, average of the downloaded search terms (monthly, see "Data actually used") | trends.google.com CSVs |
| demand | `india_imports_yoy`, `india_etf_flow`: monthly gold imports (12-month change) and gold ETF net flows (scaled) | Ministry of Commerce, AMFI / WGC |
| demand | `wgc_jewellery_yoy`, `wgc_barcoin_yoy`: quarterly WGC India demand | WGC Goldhub |
| social | `social_score`, `social_score_5d` (and gold direction if available) | Reddit via Arctic Shift, RoBERTa sentiment |

Any of these that cannot be obtained is left out. That is decided while collecting data, before
the evaluation runs, and is written in the "Data actually used" section below.

The India calendar was also corrected (May 2026 duty rise from 6 % to 15 %, 2026 RBI MPC dates).
That change applies to models with and without the new data alike.

## Models (fixed)

`goldsent evaluate --prereg --repeats 3` runs exactly these, with the default configuration in
`goldsent/default_config.yaml` at the commit that adds this file:

* `goldsent` and `full_tree`: every group, including the new ones.
* `goldsent_base` and `full_tree_base`: the same models without `demand` and `social`.
* `price_only` and `naive_majority`: reference points.

No settings are tuned after seeing results. The validation-block search that the models already
do inside each fold is part of the method and stays as it is.

## Primary test (fixed)

* **Target:** MCX gold direction, horizons 1, 3 and 7 trading days.
* **Comparison:** `goldsent` vs `goldsent_base`, and `full_tree` vs `full_tree_base`: 6 tests.
* **Statistic:** one-sided Diebold-Mariano test on the daily Brier loss (HAC, h-1 lags) over the
  walk-forward test days of the first run.
* **Correction:** Holm across the 6 tests, family-wise level 5 %.
* **"The new data helps"** if at least one comparison survives Holm **and** the model with the new
  data has the lower Brier score in at least 2 of the 3 seeds for that comparison
  (`seeds_better` column). Otherwise the answer is no.

Everything else in the report (balanced accuracy, subsets, attention, permutation importance) is
descriptive and is not used to claim the new data helps.

## Forward test (fixed)

All of 2015–2026 has been looked at in earlier runs, so the history is not a clean test. Right
after the evaluation run, `goldsent freeze` trains the six models on all data up to the last
available day and saves them. No model is changed after that.

* **When to score:** the confirmatory forward result is the one at **6 months after the freeze
  date** (about 120 trading days), with `goldsent forward`. Earlier looks are allowed but are
  descriptive only.
* **Test:** the same 6 comparisons and Holm correction as above, on the forward days.
* **Expectation:** with about 120 days only a large effect can show up. A null forward result is
  likely even if the history result holds, and is reported as "not confirmed", not as proof of no
  effect.

## What will be reported regardless of outcome

The primary test table, the forward test table, the list of data actually used, and the
number of runs made. A negative result is a result.

## Data actually used

Recorded on 3 December 2026, before the pre-registered evaluation was run.

* **Import parity gap:** used (computed from the existing MCX, gold and USD/INR data).
* **Google Trends:** used. Search term "gold price", India, three windows (Dec 2013–Dec 2018,
  May 2018–May 2023, Nov 2022–Nov 2026) stitched on their overlaps. The Trends site gave
  **monthly** values for these windows, not weekly. Each month is used from 7 days after it ends.
* **Reddit (social):** r/Gold only (all posts), Arctic Shift archive, January 2015 to November
  2026. Decided on 4 December 2026, before any evaluation with social data:
  r/Silverbugs and r/wallstreetbets were dropped because the download ran for about a day without
  finishing r/Silverbugs, and both are far from Indian gold demand; r/IndiaInvestments and
  r/IndianStockMarket were dropped because the archive timed out (HTTP 422) on keyword search in
  most months, even title-only. So the social group reflects mostly global, US-heavy retail
  sentiment, not Indian sentiment.
* **WGC quarterly demand:** not used (skipped).
* **Monthly imports and gold ETF flows:** not used (skipped).

## Changes

_None yet._
