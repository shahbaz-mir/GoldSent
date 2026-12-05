---
title: "Does Cross-Market Sentiment and Demand Data Improve Short-Horizon Gold Forecasts? A Pre-registered Walk-Forward Evaluation of GoldSent on MCX Gold Futures"
author:
  - "Shahbaz Akhtar and Imran Akhtar"
  - "Department of Computer Science and Engineering, Galgotias University, Greater Noida, India"
  - "Corresponding author: Shahbaz Akhtar ([ADD YOUR EMAIL])"
---

# Abstract

Gold prices in India respond to international spot prices, the rupee, import duties, seasonal jewellery demand and the mood of investors, and several recent studies report that sentiment and deep learning improve gold forecasts. We test that claim under strict conditions. GoldSent is an attention-based hybrid model that forecasts the direction of Multi Commodity Exchange (MCX) gold futures over 1, 3 and 7 trading days. It combines MCX and international (XAUUSD) prices, USD/INR and an implied domestic premium, India policy and festival calendars, CFTC Commitments of Traders positioning, FinBERT news sentiment, macroeconomic drivers and, as new inputs, an India demand group (Google Trends search interest and an import-parity gap) and a social group (RoBERTa sentiment from Reddit). Every input enters only after it would have been public. Models are evaluated with an expanding-window walk-forward scheme over 1,879 out-of-sample trading days. Before the evaluation was run, we pre-registered the primary test: a one-sided Diebold–Mariano test on Brier loss of each model with versus without the new demand and social data, Holm-corrected across six comparisons. The result is negative. No comparison survives correction (smallest Holm-adjusted p = 0.23), and across the full family of directional and loss-based tests no model beats chance or a price-only benchmark. Brier scores of all models stay close to the 0.25 of an uninformative forecast. The largest nominal gain, a 7-day Brier reduction of 0.0067 for a gradient-boosting model, is consistent with chance once multiplicity is accounted for. These findings agree with recent evidence that complex models rarely beat naive benchmarks for gold, and they show how easily unadjusted tests could have produced a positive headline. The trained models have been frozen for a confirmatory forward test scheduled for June 2027. Code and the pre-registration record are publicly available.

**Keywords:** gold price forecasting; MCX; sentiment analysis; FinBERT; attention; pre-registration; Diebold–Mariano test; negative result

# 1. Introduction

Gold has been treated as a store of value for a very long time, and it still plays that role. Investors move into gold when markets become uncertain, central banks add it to their reserves, and households buy it as jewellery. Because so many different buyers are involved, the price of gold responds to a wide range of signals, from interest-rate decisions in the United States to the wedding season in India.

India deserves particular attention. It is one of the largest consumers of gold in the world, and its demand follows cultural and seasonal patterns that are rare elsewhere [17]. Festivals such as Dhanteras and Akshaya Tritiya, import duty changes and the value of the rupee all affect local buying. Indian traders follow gold futures on the Multi Commodity Exchange (MCX), whose prices move with, but are not identical to, the international spot price quoted as XAUUSD.

Natural language processing now makes it possible to turn news and social media into numerical signals, and transformer-based language models have made this considerably more reliable [10], [11]. A growing literature reports that adding such sentiment, or deep architectures, improves gold forecasts [23], [25]. Most of these studies, however, evaluate price levels rather than direction, compare models only with each other, and do not correct for the many tests that are run while a model is being developed. A recent benchmark study found that none of a range of flexible models significantly beat a naive random walk for gold once forecasts were evaluated on returns [26].

This paper asks whether a carefully built multimodal model can do better than simple benchmarks for Indian gold, and whether India-specific demand and social-media signals add information. Its contributions are:

1. **A point-in-time, cross-market data set for MCX gold.** We combine MCX and XAUUSD prices, an implied domestic premium, import-duty and festival calendars, COT positioning, news and social sentiment, Google Trends and macroeconomic drivers, each entered only after its public release, with explicit handling of the time-zone gap between Indian and US market closes.
2. **GoldSent**, a group-wise LSTM encoder with temporal attention and a second attention layer that weights feature groups, together with nine benchmark models that each remove one component.
3. **A pre-registered test with multiplicity control.** The comparison that decides whether the new demand and social data help was fixed in a public, time-stamped document before the evaluation was run, and all claims are Holm-corrected across the full family of tests.
4. **An honest negative result.** No model beats chance or a price-only benchmark after correction, and the new data does not lower forecast loss. We report the nominally significant results that disappear after correction, to show how a positive finding could have been reported by mistake.
5. **A frozen forward test** that will score the trained models on data that did not exist when they were fixed.

The rest of the paper is organised as follows. Section 2 reviews related work. Section 3 describes the data and variables, Section 4 the models, and Section 5 the evaluation design and pre-registration. Section 6 reports results, Section 7 discusses them, and Section 8 concludes.

# 2. Related Work

## 2.1 Gold as a safe-haven asset

Baur and Lucey showed that gold tends to hold its value during short periods of extreme stock market losses, although the effect does not last [1]. Baur and McDermott extended this to developed and emerging markets and found that the safe-haven role is stronger in some markets than others [2]. Because gold is partly priced on fear and uncertainty, which are hard to measure from prices alone, these studies motivate sentiment and stress indicators as forecasting inputs.

## 2.2 Statistical and deep learning models

ARIMA models [3] and the ARCH/GARCH family [4], [5] remain standard baselines for financial series. LSTM networks [6] capture non-linear dependence and have been reported to outperform traditional machine learning on daily stock returns [7]. Attention mechanisms [13] and the Temporal Fusion Transformer [15] allow a model to weight heterogeneous inputs and to show which inputs drove each forecast. Deep models need more data and can overfit noise, which makes strict out-of-sample evaluation essential.

## 2.3 Financial sentiment

Tetlock found that pessimistic media coverage predicts downward pressure on stock prices [8], and Bollen et al. linked Twitter mood to later index changes [12]. Loughran and McDonald showed that general-purpose word lists misclassify financial language [9], which led to pretrained models such as BERT [10], RoBERTa [14] and the finance-specific FinBERT [11]. Most of this work concerns equities. Gold news is dominated by central banks, inflation and geopolitics, and social media text is noisier than news.

## 2.4 Positioning and the Indian market

The CFTC Commitments of Traders (COT) reports show how hedgers and speculators are positioned in futures markets [16], and the level of speculation has been used to choose variables for gold futures models [22]. The World Gold Council documents the weight of jewellery, investment demand and seasonality in Indian gold demand [17], but academic forecasting studies rarely combine these local factors with international data.

## 2.5 Comparison with recent gold forecasting studies

Table 1 compares recent studies on the dimensions that define the gap. None combines an Indian domestic market with international spot data, more than one text source and institutional positioning, and few evaluate direction against simple benchmarks with formal tests.

**Table 1.** Comparison of related gold forecasting studies.

| Study | Target market and frequency | Target | Text source | Structured inputs | Model | India-specific variables | Benchmarks and tests |
|---|---|---|---|---|---|---|---|
| Aldemir et al. (2026) [26] | COMEX gold futures, daily, 2014–2026 | Return, 1 day | None | Not stated in abstract | Ridge, SVR, RF, GARCH, BiLSTM | None | Random walk, ARIMA, ES; Diebold–Mariano |
| Ji et al. (2026) [25] | London spot and Shanghai Gold Exchange, daily | Price level, quantiles | Chinese news, lexicon | Macro, monetary, commodity, climate risk | EEMD + CNN-QRLSTM | None | Comparison models |
| Aljohani et al. (2024) [24] | Gold in INR, monthly, 2001–2019 | Price level, 1 month | None | None | ARIMA, LSTM, GRU, LR | INR price only | Models compared with each other |
| Boongasame et al. (2023) [23] | Gold spot in USD, daily, 2010–2020 | Price level | None | US Dollar Index | LSTM + association rules | None | SMA, WMA, EMA, ARIMA |
| Coyle et al. (2019) [22] | COMEX gold futures | Futures price | None | Macro, latent factors, COT | Composite factor model | None | Macro-only, latent-only |
| **This study** | MCX and XAUUSD gold, daily, 2015–2026 | Direction, 1, 3, 7 days | News (FinBERT), Reddit (RoBERTa) | Macro, COT, USD/INR, premium, duty, festivals, Google Trends | Group LSTM + attention fusion; gradient boosting | Yes | Naive, price-only and 7 ablation benchmarks; pre-registered DM test; Holm correction; Newey–West PT tests |

# 3. Data and Variables

## 3.1 Variables and availability rules

Each input is a measurable series with a fixed source, frequency and release lag (Table 2). A value enters the model only on the first MCX trading day on or after the day it would have been public, so no forecast uses information from its own future.

**Table 2.** Input groups, sources and availability rules.

| Group | Variables | Source | Frequency | Availability rule |
|---|---|---|---|---|
| MCX prices | Near-month GOLD (1 kg) continuous contract: close, same-contract log return, volume, open interest | MCX bhavcopy | Daily | Same-day close |
| XAUUSD prices | LBMA Gold PM fix (COMEX front month as fallback), log return | LBMA, Yahoo Finance | Daily | LBMA PM same day; COMEX lagged 1 day |
| Cross-market | USD/INR and its return; implied domestic premium (Eq. 1) and its change | Yahoo Finance / FBIL; derived | Daily | Lagged 1 day for US-timed closes |
| Policy | Effective import duty (step series), dummy for 5 days after each duty change, RBI MPC announcement days | Union Budget, CBIC, RBI | Event | From notification date |
| Seasonal | Dummies for the 5 trading days up to and including Dhanteras and Akshaya Tritiya; wedding season (Nov–Feb) | Hindu calendar | Daily | Known in advance |
| Positioning | Managed-money net long as a share of open interest, COMEX gold | CFTC Disaggregated COT | Weekly | Tuesday positions used from the session after Friday release |
| News | Daily mean FinBERT score and 5-day mean, gold-direction score, for articles before the MCX close | GDELT | Daily | Before 23:30 IST on day *t* |
| Macro | US Dollar Index, 10-year US real yield, VIX, crude oil | Yahoo Finance, FRED | Daily | Lagged 1 day |
| **Demand (new)** | Google Trends India "gold price" index and its change; import-parity gap (MCX price over landed cost of imported gold) and its 5-day change | Google Trends; derived | Monthly / daily | Month used from 7 days after it ends |
| **Social (new)** | Daily mean RoBERTa sentiment of r/Gold posts and its 5-day mean | Reddit (Arctic Shift archive) | Daily | Before 23:30 IST on day *t* |

The implied domestic premium links the two markets. With MCX quoted in rupees per 10 grams and one troy ounce equal to 31.1035 grams,

*Premium*~t~ = [ *P*^MCX^~t~ × (31.1035 / 10) / *USDINR*~t~ ] / *P*^XAU^~t~ − 1          (1)

Its level mainly reflects import duty and local costs, so its day-to-day change is the signal of interest. The import-parity gap in the demand group divides the MCX price by the landed cost of imported gold, *P*^XAU^~t~ × *USDINR*~t~ × (1 + *duty*~t~), so that it is not distorted by duty changes such as the May 2026 increase from 6% to 15%.

## 3.2 Timing across markets

MCX gold trades until 23:30 IST, while COMEX gold, the Dollar Index, VIX, crude oil and FRED series settle after that time on the same calendar date. Using them on the same day, as is common, would leak several hours of future information into MCX forecasts. They are therefore lagged by one day. The LBMA PM fix (15:00 London) precedes the MCX close and is used the same day. The secondary XAUUSD target starts from the first print after the MCX close on day *t*.

## 3.3 Data actually used

The pre-registration (Section 5.4) required us to record, before the evaluation, which planned series could be obtained. Google Trends returned monthly rather than weekly values for multi-year windows; three overlapping windows (2013–2018, 2018–2023, 2022–2026) were stitched on their overlaps. Social data covers all r/Gold posts from January 2015 to November 2026. Indian subreddits were dropped because the archive timed out on keyword searches in most months, so the social group mostly reflects global, US-heavy retail sentiment. Quarterly World Gold Council demand, monthly import data and gold ETF flows were not used. These decisions were made and committed to the public repository before any evaluation that included the new data.

## 3.4 Targets

The primary target is the sign of the MCX log return over *h* ∈ {1, 3, 7} trading days, measured within one futures contract so that contract rolls do not create artificial jumps. The XAUUSD direction is a secondary target.

# 4. Models

## 4.1 GoldSent

Each feature group (MCX prices, XAUUSD prices, cross-market, macro, policy, seasonal, demand, positioning, news, social) has its own linear projection and LSTM encoder over a 20-day look-back window. Temporal attention summarises each encoder's sequence. A second attention layer scores the ten group summaries and gates each by its weight before a logistic output head that produces the probability of an up move. Group dropout (randomly hiding whole groups during training) and a small entropy penalty on the group weights discourage the model from relying on every group at once. The group weights are saved for every forecast day so that the sources the model relied on can be inspected.

The network is deliberately small (hidden size 8–32, group dimension 4–8, dropout 0.3–0.4) because an earlier, larger version fitted noise. Within each fold, three candidate settings are compared on the validation block and the one with the lowest validation Brier loss is used. Training uses Adam with weight decay, early stopping on validation loss (patience 6, at most 60 epochs), and an average of three networks trained from different seeds.

## 4.2 Benchmarks

Table 3 lists the benchmarks. Each removes a specific component so that differences can be attributed. The `_base` variants are used for the pre-registered test.

**Table 3.** Models.

| Model | Inputs | Architecture |
|---|---|---|
| naive_majority | Majority class in training window | None |
| naive_prev | Sign of previous return | None |
| price_only | MCX and XAUUSD prices | LSTM |
| price_macro (+news, +social, +COT) | Prices, macro, and one text or positioning group | LSTM |
| single_market (MCX or XAUUSD) | All inputs from one market only | LSTM with attention |
| full_no_attention | All inputs, concatenated | LSTM |
| full_tree | All inputs | Gradient boosting (depth 2–3, ≤300 rounds, chosen on validation) |
| goldsent | All inputs | Group LSTM with attention fusion |
| goldsent_base, full_tree_base | All inputs except demand and social | As above |

# 5. Evaluation Design

## 5.1 Walk-forward procedure

All models use an expanding-window walk-forward scheme. Each model is trained on all data up to a cut-off (at least four years), tuned on the following six months and tested on the next three months; the window then moves forward by three months. A gap of *h* trading days separates training and test data so that overlapping labels do not leak. Scaling and model selection are fitted on training and validation data only. The test blocks together cover 1,879 trading days.

## 5.2 Metrics

The probabilistic forecasts are scored with the Brier loss [30], (*p*~t~ − *y*~t~)², where *p*~t~ is the forecast probability of an up move and *y*~t~ ∈ {0, 1} the outcome, where an uninformative forecast of 0.5 scores 0.25. Direction forecasts are also summarised by balanced accuracy, the Matthews correlation coefficient and F1, since up and down days are not equally frequent.

## 5.3 Statistical tests and multiplicity

Directional skill is tested with the Pesaran–Timmermann test [27]. For 3- and 7-day horizons the daily labels overlap, so the test is run as a regression with Newey–West standard errors using *h*−1 lags [31], which avoids counting overlapping labels as independent. Forecast losses are compared with the Diebold–Mariano test [28] on daily Brier loss, with HAC variance and *h*−1 lags. Results are also reported for festival windows and high-volatility days (top quartile of 20-day realised volatility, with the threshold fitted on training data).

A development project runs many tests across targets, horizons, models and subsets, so some will be nominally significant by chance. All directional tests and all Diebold–Mariano tests against price_only in a run form one family, corrected with the Holm step-down procedure [29] at a family-wise level of 5%. Only claims that survive this correction are reported as findings; everything else is descriptive.

## 5.4 Pre-registration

An earlier strict run (November 2026) found no skill but had no data in the demand and social groups. Before adding that data, we wrote and committed a pre-registration document [32], whose public git history fixes what was decided in advance:

- **Comparisons:** goldsent vs goldsent_base and full_tree vs full_tree_base, for MCX direction at 1, 3 and 7 days (six tests).
- **Statistic:** one-sided Diebold–Mariano test on daily Brier loss over the walk-forward test days of the first run.
- **Correction:** Holm across the six tests at 5%.
- **Decision rule:** the new data "helps" only if at least one comparison survives correction *and* the model with the new data has the lower Brier score in at least two of three seeds.
- **No tuning after results.** The whole evaluation is repeated with three seeds; headline numbers come from the first run, so no seed can be chosen after seeing results.
- **Forward test:** after the run, all six models are trained on all available data and frozen. The confirmatory forward result is scored six months after the freeze date (about 120 trading days) with the same six comparisons and correction.

# 6. Results

## 6.1 Pre-registered test: does the new data help?

Table 4 reports the six pre-registered comparisons. A negative Brier difference means the new data lowered the loss.

**Table 4.** Pre-registered comparisons (MCX direction, n = 1,879 test days, one-sided DM on Brier loss, Holm across six tests).

| Horizon | Model | Baseline | Brier (model) | Brier (baseline) | Difference | DM stat | p (raw) | Seeds better | p (Holm) | Survives |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | goldsent | goldsent_base | 0.2494 | 0.2495 | −0.0000 | −0.033 | 0.487 | 1/3 | 1.000 | No |
| 1 | full_tree | full_tree_base | 0.2516 | 0.2501 | +0.0015 | 2.181 | 0.985 | 0/3 | 1.000 | No |
| 3 | goldsent | goldsent_base | 0.2503 | 0.2523 | −0.0021 | −1.551 | 0.061 | 1/3 | 0.303 | No |
| 3 | full_tree | full_tree_base | 0.2507 | 0.2525 | −0.0018 | −1.551 | 0.061 | 3/3 | 0.303 | No |
| 7 | goldsent | goldsent_base | 0.2459 | 0.2470 | −0.0010 | −0.348 | 0.364 | 1/3 | 1.000 | No |
| 7 | full_tree | full_tree_base | 0.2479 | 0.2546 | −0.0067 | −1.764 | 0.039 | 3/3 | 0.234 | No |

The answer to the pre-registered question is **no**. Four of six comparisons point in the direction of a small improvement, and the 7-day gradient-boosting comparison is nominally significant (raw p = 0.039) with lower loss in all three seeds. After Holm correction its p-value is 0.234, and no comparison meets the decision rule. At the 1-day horizon the new data made the tree model slightly worse (+0.0015) and left GoldSent unchanged.

## 6.2 Do any models have skill?

Across the full family of tests, **no claim survives correction**. No model's direction forecasts beat chance, and no model has a lower Brier loss than price_only. All Brier scores in Table 4 lie between 0.246 and 0.255, close to the 0.25 of a coin flip.

Three results were nominally significant but did not survive correction (Table 5). The most striking is a 1-day directional estimate of 0.651 for the tree model without the new data during festival windows (raw p = 0.004). Festival windows contain few days, the estimate comes from one subset among many, and after correction its p-value is 0.158. Two results show the naive majority-class forecast with slightly lower Brier loss than the price-only LSTM, which says more about the LSTM's small losses from fitting noise than about any skill in the naive forecast.

**Table 5.** Nominally significant results (raw p < 0.05) that do not survive Holm correction.

| Claim | Target | Horizon | Model | Subset | Estimate | p (raw) | p (Holm) |
|---|---|---|---|---|---|---|---|
| Beats chance (direction) | MCX | 1 | full_tree_base | Festival | 0.651 | 0.004 | 0.158 |
| Lower Brier than price_only | MCX | 1 | naive_majority | All | −0.001 | 0.030 | 0.443 |
| Lower Brier than price_only | MCX | 3 | naive_majority | All | −0.003 | 0.037 | 0.514 |

## 6.3 Answers to the research questions

- **RQ1 (cross-market features).** Models with XAUUSD and cross-market inputs did not produce corrected skill at any horizon, so there is no evidence that cross-market features improve directional forecasts of MCX gold.
- **RQ2 (sentiment and positioning).** Neither news sentiment and COT positioning (in the base models) nor the new demand and social groups produced a loss reduction that survives correction.
- **RQ3 (attention fusion).** GoldSent did not outperform the gradient-boosting model, the non-attention LSTM or price_only after correction.

# 7. Discussion

## 7.1 Why the result is negative

Several explanations are consistent with the result, and they are not mutually exclusive.

**Efficient pricing at short horizons.** MCX gold is tightly arbitraged against the international price through the rupee and import duty. Public information such as news tone, search interest and COT positions is likely to be priced within hours, well before a daily forecast can use it. This agrees with Aldemir et al., who found no flexible model significantly better than a random walk for gold returns [26].

**Weak versions of the new signals.** Google Trends was only available monthly for long windows, which removes most of its short-term variation, and the social data came from a single global subreddit rather than from Indian investors. A demand signal at daily frequency, such as dealer premiums in Indian bullion markets, would be a much sharper test but has no free source.

**Limited power.** With about 1,900 test days and overlapping labels, the Diebold–Mariano test can detect only fairly large differences in Brier loss. The observed differences (at most 0.007) are small relative to their variability. The negative result therefore rules out large improvements, not small ones.

## 7.2 Why multiplicity control matters

Without correction, this study could have reported a directional score of 0.65 for festival-season forecasts, or that India demand and social data improve 7-day forecasts with consistent gains across seeds. Both statements would have been technically true for a single test and are likely to be chance. Many published forecasting gains come from comparisons of this kind, made after many unreported attempts. Pre-registering the decisive comparison and correcting across the full family of tests costs some apparent results, but makes the remaining claims credible.

## 7.3 Limitations

The India festival, monetary policy and duty calendar was compiled from public sources and should be checked against official notices. The MCX series rolls on open interest, and data from some sources (LBMA, CFTC, GDELT, Reddit archive) depends on third-party services. The 2015–2026 history had been examined in earlier development runs, so it is not an untouched test set; this is the reason for the frozen forward test. Generative data augmentation [18], [19] and retrieval-augmented, attribution-based explanations [20], [21], discussed in earlier versions of this design, were not implemented.

## 7.4 Forward test

Immediately after the evaluation run on 4 December 2026, the six pre-registered models were trained on all available data and frozen. They will be scored on the trading days after the freeze, and the confirmatory result is due six months later, in June 2027 (about 120 trading days). With so few days, only a large effect could appear, so a null forward result will be reported as "not confirmed" rather than as proof of no effect. The forward result will be reported whatever its outcome.

# 8. Conclusion

We built GoldSent, an attention-based model that combines international and Indian gold prices, policy and festival calendars, institutional positioning, news and social sentiment, and India demand signals, with strict point-in-time data handling and walk-forward evaluation. In a pre-registered test, adding India demand and social-media data did not lower forecast loss, and across all models, horizons and subsets no forecast beat chance or a price-only benchmark after correcting for multiple tests. For practitioners, the result is a caution against relying on short-horizon sentiment-driven gold forecasts. For researchers, it shows that negative results can be reported precisely, and that pre-registration with multiplicity control is a practical safeguard in financial forecasting. Future work will report the frozen forward test and evaluate higher-frequency Indian demand data.

# Data and Code Availability

The complete code, configuration, pre-registration document and its time-stamped history are available at https://github.com/shahbaz-mir/GoldSent. Source data are public (MCX, LBMA, CFTC, FRED, Yahoo Finance, Google Trends, GDELT, Reddit via the Arctic Shift archive) and can be re-downloaded with the provided scripts.

# Author Contributions

Conceptualization, S.A. and I.A.; methodology, S.A.; software, S.A.; data curation, S.A.; formal analysis, S.A.; writing, original draft, S.A.; writing, review and editing, S.A. and I.A.; supervision, I.A.

# Funding

This research received no external funding.

# Conflicts of Interest

The authors declare no conflicts of interest.

# References

[1] D. G. Baur and B. M. Lucey, "Is Gold a Hedge or a Safe Haven? An Analysis of Stocks, Bonds and Gold," *The Financial Review*, vol. 45, no. 2, pp. 217–229, 2010.

[2] D. G. Baur and T. K. McDermott, "Is gold a safe haven? International evidence," *Journal of Banking & Finance*, vol. 34, no. 8, pp. 1886–1898, 2010.

[3] G. E. P. Box and G. M. Jenkins, *Time Series Analysis: Forecasting and Control*. San Francisco, CA, USA: Holden-Day, 1970.

[4] R. F. Engle, "Autoregressive Conditional Heteroscedasticity with Estimates of the Variance of United Kingdom Inflation," *Econometrica*, vol. 50, no. 4, pp. 987–1007, 1982.

[5] T. Bollerslev, "Generalized autoregressive conditional heteroskedasticity," *Journal of Econometrics*, vol. 31, no. 3, pp. 307–327, 1986.

[6] S. Hochreiter and J. Schmidhuber, "Long Short-Term Memory," *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997.

[7] T. Fischer and C. Krauss, "Deep learning with long short-term memory networks for financial market predictions," *European Journal of Operational Research*, vol. 270, no. 2, pp. 654–669, 2018.

[8] P. C. Tetlock, "Giving Content to Investor Sentiment: The Role of Media in the Stock Market," *The Journal of Finance*, vol. 62, no. 3, pp. 1139–1168, 2007.

[9] T. Loughran and B. McDonald, "When Is a Liability Not a Liability? Textual Analysis, Dictionaries, and 10-Ks," *The Journal of Finance*, vol. 66, no. 1, pp. 35–65, 2011.

[10] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding," in *Proceedings of NAACL-HLT*, pp. 4171–4186, 2019.

[11] D. Araci, "FinBERT: Financial Sentiment Analysis with Pre-trained Language Models," arXiv:1908.10063, 2019.

[12] J. Bollen, H. Mao, and X. Zeng, "Twitter mood predicts the stock market," *Journal of Computational Science*, vol. 2, no. 1, pp. 1–8, 2011.

[13] A. Vaswani et al., "Attention Is All You Need," in *Advances in Neural Information Processing Systems*, vol. 30, 2017.

[14] Y. Liu et al., "RoBERTa: A Robustly Optimized BERT Pretraining Approach," arXiv:1907.11692, 2019.

[15] B. Lim, S. Ö. Arık, N. Loeff, and T. Pfister, "Temporal Fusion Transformers for interpretable multi-horizon time series forecasting," *International Journal of Forecasting*, vol. 37, no. 4, pp. 1748–1764, 2021.

[16] D. R. Sanders, K. Boris, and M. Manfredo, "Hedgers, funds, and small speculators in the energy futures markets: an analysis of the CFTC's Commitments of Traders reports," *Energy Economics*, vol. 26, no. 3, pp. 425–445, 2004.

[17] World Gold Council, "Gold Demand Trends: Full Year 2024," World Gold Council, London, U.K., 2025.

[18] I. Goodfellow et al., "Generative Adversarial Nets," in *Advances in Neural Information Processing Systems*, vol. 27, pp. 2672–2680, 2014.

[19] J. Yoon, D. Jarrett, and M. van der Schaar, "Time-series Generative Adversarial Networks," in *Advances in Neural Information Processing Systems*, vol. 32, 2019.

[20] P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in *Advances in Neural Information Processing Systems*, vol. 33, pp. 9459–9474, 2020.

[21] S. M. Lundberg and S.-I. Lee, "A Unified Approach to Interpreting Model Predictions," in *Advances in Neural Information Processing Systems*, vol. 30, pp. 4765–4774, 2017.

[22] C. Coyle, F. Gogolin, and F. Kearney, "Modelling gold futures: should the level of speculation inform our choice of variables?," *The European Journal of Finance*, vol. 25, no. 10, pp. 966–977, 2019.

[23] L. Boongasame, P. Viriyaphol, K. Tassanavipas, and P. Temdee, "Gold-Price Forecasting Method Using Long Short-Term Memory and the Association Rule," *Journal of Mobile Multimedia*, vol. 19, no. 1, pp. 165–186, 2023.

[24] H. Aljohani, S. Alshamrani, N. Aljojo, A. Tashkandi, and T. Alsahfi, "Predicting monthly gold prices in Indian rupees using ARIMA, LSTM, GRU, and Simple Linear Regression models," *Romanian Journal of Information Technology and Automatic Control*, vol. 34, no. 2, pp. 35–47, 2024.

[25] Y. Ji, X. Lei, L. Zhang, J. Heng, and J. Fan, "Forecasting the Price of Gold with Integrated Media Sentiment—A Prediction Framework Based on Online News Sentiment Mining with CNN-QRLSTM," *Entropy*, vol. 28, no. 3, Art. no. 271, 2026.

[26] A. A. Aldemir, A. Korkmaz, and E. Akın, "Financial Resilience Under a Major Gold-Price Regime Shift: A Benchmark-Based Assessment of Machine Learning, Deep Learning, and Econometric Models," *Mathematics*, vol. 14, no. 20, Art. no. 3708, 2026.

[27] M. H. Pesaran and A. Timmermann, "A Simple Nonparametric Test of Predictive Performance," *Journal of Business & Economic Statistics*, vol. 10, no. 4, pp. 461–465, 1992.

[28] F. X. Diebold and R. S. Mariano, "Comparing Predictive Accuracy," *Journal of Business & Economic Statistics*, vol. 13, no. 3, pp. 253–263, 1995.

[29] S. Holm, "A Simple Sequentially Rejective Multiple Test Procedure," *Scandinavian Journal of Statistics*, vol. 6, no. 2, pp. 65–70, 1979.

[30] G. W. Brier, "Verification of Forecasts Expressed in Terms of Probability," *Monthly Weather Review*, vol. 78, no. 1, pp. 1–3, 1950.

[31] W. K. Newey and K. D. West, "A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix," *Econometrica*, vol. 55, no. 3, pp. 703–708, 1987.

[32] S. Akhtar, "Pre-registration: does social and India demand data help?," GoldSent repository, docs/preregistration.md, committed 3 December 2026. [Online]. Available: https://github.com/shahbaz-mir/GoldSent
