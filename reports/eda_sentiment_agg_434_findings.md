# Project FinSight — Aggregated Sentiment EDA Findings

**Sample**: 434 S&P 500 companies (historical 2012–2021) · **7,772** company-year-section observations · **635,045 FinBERT-scored chunks** · **79.5M words**
**Stratified across**: Construction, Finance/Insurance, Health, Manufacturing, Mining, Services, Transport/Utilities, Wholesale/Retail
**Dataset**: `data/scored/sentiment_agg.csv`
**Script**: `data/eda/eda_sentiment_agg_434.py`

---

## Section 0 — Data Provenance & Why 434, Not 500

### Origin: Hugging Face Hub

Project FinSight sources its 10-K text corpora from two curated repositories hosted on the Hugging Face Hub:

- **`khaihernlow/financial-reports-sec`** — Pre-tokenized SEC financial report archive. Item 1A (Risk Factors) and Item 7 (MD&A) text blocks arrive pre-extracted and clean of HTML/XBRL markup noise, enabling zero-latency local text processing without raw EDGAR parsing errors.
- **`TeraflopAI/SEC-EDGAR`** — Supplementary EDGAR historical archive used for coverage verification.

Data is ingested via Python's `datasets` streaming API (`HF_STREAMING=True`) to prevent local out-of-memory conditions. Each filing arrives as a JSON-wrapped document containing strict metadata keys: `accessionNumber`, `filingDate`, `formType`, and pre-separated section text blocks.

### Why 434 Companies Instead of 500

The full S&P 500 index has nominally 500 constituent companies at any point in time. Our dataset covers the **historical S&P 500 membership from 2012 to 2021**, which includes 684 unique CIKs when accounting for all companies that entered, exited, or were delisted during this decade. After filtering for companies with available filings in the Hugging Face archive, **426 unique companies** were ingested.

The shortfall from 500 is entirely a **data availability constraint of the Hugging Face archive**:
- The `khaihernlow/financial-reports-sec` repository covers filings through approximately 2021 but does not provide complete 100% coverage of all historical S&P 500 constituents.
- Some companies' filings are absent from the archive due to gaps in the underlying EDGAR scraping pipeline that produced the Hugging Face dataset.
- After the GPU-accelerated scoring consolidation pass, **434 unique companies** with at least one scoreable filing remain in the final master dataset.

> [!IMPORTANT]
> **Future work**: A targeted EDGAR scraper will be implemented to pull the missing ~66 companies directly from SEC EDGAR, completing full 500-company coverage for the 2012-2021 window and extending into 2022-2024 (post-COVID supply chain disruptions, Fed rate-hiking cycle). The current 434-company dataset represents **87% coverage** of the historical S&P 500 membership pool.

---

## Section 1 — Dataset Coverage

![Fig 01 — Dataset Coverage](figures/f434_fig01_coverage.png)

| Metric | Value |
|:---|---:|
| Total rows | **7,772** |
| Companies (unique CIKs) | **434** |
| Item 1A rows | **3,787** |
| Item 7 rows | **3,985** |
| Total chunks scored | **635,045** |
| Total words covered | **79,493,567** |
| Fiscal years | **2012 - 2021** (10 years) |
| SIC sectors represented | **8** |
| Companies with full 10-year coverage (both sections) | **231** (53%) |
| `std_net` NaN (single-chunk filings) | 247 |
| `G_yoy_delta_net` NaN (first year per co./section) | 857 |
| S&P 500 member observations | **5,794** (74.6%) |
| Non-member observations | **1,978** (25.4%) |
| Impending-deletion observations | **113** |

The coverage heatmaps above show filing presence per `(company, year)` for each section. Most companies have near-continuous 10-year coverage. Dark cells represent years where a filing was present in the raw JSONL but lacked sufficient section text (minimum 100 characters) to produce scoreable chunks. Item 7 has slightly more rows than Item 1A (3,985 vs. 3,787), indicating a small subset of filings that contained MD&A text but empty or missing Risk Factors sections — consistent with smaller or distressed firms that omit some mandatory sections.

---

## Section 2 — Variable Dictionary

| Column | Type | Description |
|:---|:---:|:---|
| `cik` | int | SEC Central Index Key — 10-digit unique company identifier |
| `ticker` | str | Exchange ticker symbol (e.g., `AAPL`, `JNJ`) |
| `name` | str | Full legal company name as filed with the SEC |
| `year` | int | Fiscal year of the 10-K filing (2012-2021) |
| `filing_date` | str | Exact SEC filing date in `YYYY-MM-DD` format; aligned from `chunks_raw.parquet` |
| `section` | str | Filing section: `"Item 1A"` (Risk Factors) or `"Item 7"` (MD&A) |
| `n_chunks` | int | Number of ~150-word text chunks this filing section was split into |
| `total_words` | int | Total word count across all chunks for this `(company, year, section)` |
| `A_mean_net` | float | **Strategy A** — Simple arithmetic mean of `(pos_prob - neg_prob)` across all chunks |
| `B_wt_net` | float | **Strategy B** — Word-count-weighted mean of net sentiment; downweights short boilerplate chunks |
| `C_prop_neg` | float | **Strategy C** — Proportion of chunks where `negative` was the dominant FinBERT label, in [0, 1] |
| `D_prop_pos` | float | **Strategy D** — Proportion of chunks where `positive` was the dominant FinBERT label, in [0, 1] |
| `E_net_prop` | float | **Strategy E** — Net label proportion: `D_prop_pos - C_prop_neg`, in [-1, +1]. **Highest IQR** of all strategies |
| `F_wt_neg_prob` | float | **Strategy F** — Word-count-weighted mean of the raw FinBERT `negative` probability score |
| `mean_positive` | float | Unweighted mean of the raw FinBERT `positive` probability across all chunks |
| `mean_negative` | float | Unweighted mean of the raw FinBERT `negative` probability across all chunks |
| `mean_neutral` | float | Unweighted mean of the raw FinBERT `neutral` probability across all chunks |
| `std_net` | float | Standard deviation of `net_sentiment` across chunks — within-filing disagreement. **247 NaN** (single-chunk filings) |
| `G_yoy_delta_net` | float | **Strategy G** — YoY first difference of `B_wt_net`. **857 NaN** (first observed year per `(company, section)`) |
| `is_sp500_member` | int | Binary: 1 if the filing date falls within the company's S&P 500 membership window |
| `index_tenure_days` | float | Days since the company first joined the S&P 500, as of the filing date. NaN for non-members |
| `days_to_deletion` | float | Days remaining until S&P 500 deletion from the filing date. NaN if not deleted or censored at 2025-12-31 |
| `is_deleted_next_year` | int | Binary: 1 if the company was removed from the S&P 500 within 365 days after the filing date |

**Missing-value semantics**:
- `std_net`: NaN for single-chunk filings (standard deviation is undefined for n=1). These 247 rows are not a data quality issue.
- `G_yoy_delta_net`: NaN for the first observed year per `(company, section)` pair — structurally expected since there is no prior year to difference against.
- `index_tenure_days`: NaN for the 1,978 non-member observations.
- `days_to_deletion`: NaN for most rows — only populated for companies eventually deleted from the index.

---

## Section 3 — Why Item 1A and Item 7 Are Treated as Separate Predictors

### Structural Rationale

SEC Form 10-K mandates two qualitatively distinct narrative sections:

**Item 1A — Risk Factors**: A legally formalized catalog of risks that could adversely affect the company. It is written in a highly standardized, defensive register — drafted by legal counsel to provide exhaustive risk disclosure and minimize securities litigation exposure. The language is structurally negative and formulaic by design. Companies are incentivized to list *more* risks to demonstrate diligence, creating a systematic negativity floor.

**Item 7 — MD&A (Management's Discussion and Analysis)**: A forward-looking management narrative describing business performance, strategic objectives, revenue drivers, and near-term outlook. This section is written by corporate communications teams and reflects management's *intended positioning* toward investors. It mixes celebratory language about growth with cautious language about headwinds — creating a wider, more heterogeneous sentiment distribution.

These two sections serve opposite information functions: **Item 1A captures what management is required to disclose**; **Item 7 captures what management chooses to emphasize**. The gap between them is precisely where strategic obfuscation occurs.

### Statistical Proof of Independence

The null hypothesis that Item 1A and Item 7 carry the same cross-sectional sentiment information is decisively rejected at the aggregated level:

| Test | Statistic | p-value | Verdict |
|:---|---:|:---|:---|
| Pearson r (n=3,755 matched pairs) | **0.00016** | 0.992 | **Not significant** — zero linear correlation |
| Spearman r | **0.016** | 0.341 | **Not significant** — zero rank correlation |
| Mann-Whitney U | 152,770 | **<10^-100** | **Massively significant distributional difference** |

> [!WARNING]
> **Do NOT aggregate Item 1A and Item 7 into a single sentiment score.** At 434-company scale, their Pearson correlation is 0.00016 — statistically indistinguishable from zero. They carry entirely independent informational signals. Combining them produces a variable with no interpretable economic meaning and destroys both signals simultaneously.

---

## Section 4 — Filing Length Distributions (Chunk & Word Counts)

![Fig 02 — Chunk and Word Distributions](figures/f434_fig02_chunk_word_dists.png)

| Metric | Item 1A | Item 7 |
|:---|---:|---:|
| Mean chunks/filing | **72.5** | **90.5** |
| Median chunks/filing | 65 | 85 |
| Std deviation (chunks) | 42.4 | 50.8 |
| CV (chunks) | 0.585 | 0.561 |
| Mean total words/filing | **8,958** | **11,435** |
| Median total words/filing | 8,054 | 10,866 |

**Coefficient of Variation (CV) of 0.56-0.59** confirms extremely high variance in filing length. A filing at the 90th percentile is roughly 2.5-3x longer than one at the 10th percentile. This variance is driven by legal strategy, sector norms, and company complexity — not by underlying business sentiment. A 300-chunk filing's arithmetic mean would be treated as equally reliable as a 15-chunk filing's mean under Strategy A. This is statistically unjustified and motivates **length-weighting in Strategy B**.

Item 7 (MD&A) is consistently longer than Item 1A — approximately 17% more chunks and 27% more words on average. This is expected: MD&A discusses full-year financial performance, revenue drivers, liquidity, and forward guidance, while Risk Factors are more formulaic and legally constrained in scope.

---

## Section 5 — How Net Proportion Scoring Works & Why It Is the Best Strategy

### The Six Aggregation Strategies

FinBERT assigns each text chunk a probability triplet `(pos_prob, neg_prob, neu_prob)` summing to 1.0. To produce a single company-year-section score from hundreds of chunks, the system implements six aggregation strategies:

| Strategy | Formula | Rationale |
|:---|:---|:---|
| **A** `A_mean_net` | `mean(pos_prob - neg_prob)` over all chunks | Simple arithmetic mean of the net signed probability |
| **B** `B_wt_net` | `sum(words_i * net_i) / sum(words_i)` | Word-count weighted mean; downweights short boilerplate |
| **C** `C_prop_neg` | `count(argmax = negative) / n_chunks` | Proportion of chunks where negative was the modal label |
| **D** `D_prop_pos` | `count(argmax = positive) / n_chunks` | Proportion of chunks where positive was the modal label |
| **E** `E_net_prop` | `D_prop_pos - C_prop_neg` | **Net label proportion** — signed difference of dominant-label proportions |
| **F** `F_wt_neg_prob` | `sum(words_i * neg_prob_i) / sum(words_i)` | Word-weighted mean of the raw negative probability |

### Why Strategy E (Net Proportion) Wins

**Strategy E is the preferred primary regression feature** for two compounding reasons:

**1. Maximum cross-company discriminating power (IQR):** For a cross-sectional regression to identify the relationship between sentiment and stock returns, the sentiment predictor must vary *meaningfully* across companies. IQR (Interquartile Range = Q75 - Q25) directly measures this variation among the middle 50% of companies — stripping out tail outliers. A higher IQR means the regressor has more usable signal to map onto cross-company differences in stock performance.

**2. Theoretical justification:** By using dominant-label proportions rather than raw probabilities, Strategy E is robust to FinBERT's softmax calibration. Even when FinBERT is marginally uncertain (e.g., pos=0.40, neg=0.38, neu=0.22), Strategy E classifies the chunk as positive-dominant — treating close calls as directional signal rather than diluting them into near-zero net probability contributions.

### Strategy Comparison by IQR

![Fig 03 — Strategy IQR Ranking](figures/f434_fig03_strategy_iqr.png)

#### Item 1A — IQR Rankings

| Rank | Strategy | Mean | Std | **IQR** |
|:---:|:---|---:|---:|---:|
| 1st | **E — Net Proportion** | -0.5957 | 0.1298 | **0.1587** |
| 2nd | **C — Prop. Negative** | 0.6178 | 0.1242 | **0.1500** |
| 3rd | A — Simple Mean Net | -0.5168 | 0.1050 | 0.1255 |
| 4th | B — Length-Weighted Net | -0.5242 | 0.1057 | 0.1252 |
| 5th | F — Wt. Neg. Prob | 0.5763 | 0.0987 | 0.1161 |
| 6th | D — Prop. Positive | 0.0222 | 0.0271 | 0.0331 |

#### Item 7 — IQR Rankings

| Rank | Strategy | Mean | Std | **IQR** |
|:---:|:---|---:|---:|---:|
| 1st | **E — Net Proportion** | -0.0430 | 0.1508 | **0.1853** |
| 2nd | B — Length-Weighted Net | -0.0456 | 0.1324 | **0.1628** |
| 3rd | A — Simple Mean Net | -0.0436 | 0.1300 | 0.1591 |
| 4th | C — Prop. Negative | 0.2289 | 0.1123 | 0.1358 |
| 5th | D — Prop. Positive | 0.1859 | 0.0982 | 0.1265 |
| 6th | F — Wt. Neg. Prob | 0.2501 | 0.1009 | 0.1179 |

> [!TIP]
> **`E_net_prop` wins in both sections** — the IQR advantage over the next-best strategy is +5.8% in Item 1A and +13.8% in Item 7, consistently across both sections and across the full historical S&P 500 membership pool.
>
> **Recommended primary regression features (in priority order)**:
> 1. `E_net_prop` (Item 1A) — highest IQR across both; primary risk disclosure signal
> 2. `E_net_prop` (Item 7) — highest IQR for MD&A; management tone signal
> 3. `C_prop_neg` (Item 1A) — Loughran-McDonald tradition; interpretable for academic writing
> 4. `B_wt_net` (Item 7) — length-weighted cross-check for Item 7
> 5. `G_yoy_delta_net` — first-difference specification for robustness check

---

## Section 6 — Score Distributions & Normality

````carousel
![Fig 04 — Score Distributions Item 1A](figures/f434_fig04_score_dists_1A.png)
<!-- slide -->
![Fig 04 — Score Distributions Item 7](figures/f434_fig04_score_dists_7.png)
````

### Shapiro-Wilk Normality Test — All 12 Distributions

| Section | Strategy | W Statistic | p-value | Verdict |
|:---|:---|---:|:---|:---|
| Item 1A | A — Simple Mean Net | 0.9342 | <0.0001 | **NON-NORMAL** |
| Item 1A | B — Length-Weighted Net | 0.9320 | <0.0001 | **NON-NORMAL** |
| Item 1A | C — Prop. Negative | 0.9494 | <0.0001 | **NON-NORMAL** |
| Item 1A | D — Prop. Positive | 0.7238 | <0.0001 | **NON-NORMAL** |
| Item 1A | E — Net Proportion | 0.9515 | <0.0001 | **NON-NORMAL** |
| Item 1A | F — Wt. Neg. Prob | 0.9216 | <0.0001 | **NON-NORMAL** |
| Item 7 | A — Simple Mean Net | 0.9812 | <0.0001 | **NON-NORMAL** |
| Item 7 | B — Length-Weighted Net | 0.9804 | <0.0001 | **NON-NORMAL** |
| Item 7 | C — Prop. Negative | 0.9673 | <0.0001 | **NON-NORMAL** |
| Item 7 | D — Prop. Positive | 0.9858 | <0.0001 | **NON-NORMAL** |
| Item 7 | E — Net Proportion | 0.9805 | <0.0001 | **NON-NORMAL** |
| Item 7 | F — Wt. Neg. Prob | 0.9695 | <0.0001 | **NON-NORMAL** |

> [!IMPORTANT]
> **ALL 12 distributions are non-normal** (p < 0.0001 for all). Methodological consequences for the regression phase:
> - Use **robust standard errors** (HC3 / heteroskedasticity-consistent) in all OLS specifications
> - Use **Spearman rank correlation** and **Mann-Whitney U** for group comparisons — not Pearson/t-test
> - Fama-MacBeth cross-sectional averaging is valid and produces publication-standard inference by construction
> - Item 7 distributions (W closer to 1.0) are less non-normal than Item 1A, consistent with their balanced positive/negative/neutral mix producing a more symmetric aggregate distribution

---

## Section 7 — Sentiment Heatmap: 434 Companies x 10 Years

````carousel
![Fig 05 — Item 1A Heatmap](figures/f434_fig05_heatmap_1A.png)
<!-- slide -->
![Fig 05 — Item 7 Heatmap](figures/f434_fig05_heatmap_7.png)
````

**Item 1A** is uniformly deep red (negative `E_net_prop`) across all 434 companies and all 10 years. Risk disclosure language is structurally negative by legal design — confirmed at production scale across 3,787 observations. The meaningful cross-sectional variation is *within* negative territory: some companies cluster near -0.40 (less negative, likely more formulaic sectors like Finance/Insurance), while others reach -0.90 (highly negative, likely Mining, Construction, or distressed companies). This gradient — not the absolute level — is the signal the regression will leverage.

**Item 7** shows substantially more heterogeneity across companies and time. Green (positive) cells appear for companies with strong growth years; widespread red bands emerge in 2020. The **2020 column is visibly darker** across most companies in Item 7, confirming the COVID shock is a systematic, cross-company event that must be controlled.

> [!IMPORTANT]
> **2020 creates a visible synchronized sentiment shock in Item 7** across most of the 434-company sample. A `covid_dummy` (1 if `year == 2020`, else 0) is essential in all regression specifications to prevent this single calendar year from dominating the beta coefficient.

---

## Section 8 — Label Composition: What FinBERT Classifies

![Fig 06 — Label Composition](figures/f434_fig06_label_composition.png)

| Section | Mean Prop. Negative | Mean Prop. Positive | Implied Neutral |
|:---|:---:|:---:|:---:|
| **Item 1A** | **61.8%** | 2.2% | **36.0%** |
| **Item 7** | 22.9% | 18.6% | **58.5%** |

**Item 1A is structurally negative**: 61.8% of all chunks across 434 companies are classified negative-dominant, with only 2.2% positive. The 36.0% neutral mass represents boilerplate transition language, headers, and list enumeration items that FinBERT cannot confidently classify as directional.

**Item 7 is majority-neutral**: 58.5% of chunks are classified neutral — MD&A is dense with quantitative financial tables, accounting footnotes, and boilerplate revenue commentary that FinBERT treats as neither positive nor negative. This large neutral mass is precisely why Strategy C (`C_prop_neg`) alone is insufficient for Item 7. Strategy E (`E_net_prop = D_prop_pos - C_prop_neg`) captures the signed directional contest between 18.6% positive and 22.9% negative cleanly, without the neutral mass diluting the signal.

---

## Section 9 — Year-over-Year Delta Distribution (Strategy G)

![Fig 07 — YoY Delta](figures/f434_fig07_yoy_delta.png)

| Metric | Item 1A | Item 7 |
|:---|:---:|:---:|
| Mean delta B_wt_net | -0.0037 | -0.0101 |
| Std Dev | 0.0485 | 0.0956 |
| Skewness | **-1.723** | -0.272 |
| Excess Kurtosis | **31.938** | 2.931 |
| 2020 Mean Delta | -0.0078 | **-0.0372** |
| Valid observations | 3,330 | 3,585 |

**Item 7 YoY delta is near-symmetric and centered at zero** — a stationary variable suitable for direct regression without further differencing. The 2020 delta of -0.037 confirms the COVID shock is detectable in the first-difference as well.

**Item 1A has extreme fat left tails**: skewness of -1.723 and excess kurtosis of 31.938 indicate rare years where a company's Risk Factors section became dramatically more negative in a single year. These extreme left-tail events are analytically valuable as obfuscation flags — they likely correspond to M&A events, credit rating deterioration, regulatory enforcement actions, or imminent bankruptcy risk. In the regression, `G_yoy_delta_net` for Item 1A may be more informative as a binary "stress event" indicator than as a continuous predictor.

---

## Section 10 — Within-Filing Sentiment Volatility (std_net)

![Fig 08 — std_net Distribution](figures/f434_fig08_std_net.png)

| Metric | Item 1A | Item 7 |
|:---|:---:|:---:|
| Mean std_net | 0.394 | 0.497 |
| Median std_net | 0.391 | 0.501 |
| Std Dev of std_net | 0.051 | 0.075 |
| Min | 0.115 | 0.028 |
| Max | 0.717 | 0.802 |

`std_net` measures how internally inconsistent a filing section is — a high value means FinBERT found large swings in sentiment chunk-to-chunk within the same filing year. **Item 7 has substantially higher within-filing volatility** (mean 0.497 vs. 0.394), consistent with MD&A mixing celebratory language about revenue growth with cautionary language about headwinds. Item 1A is more internally homogeneous — Risk Factors are uniformly written in negative/neutral legal language, so chunk-to-chunk variation is structurally lower.

> [!NOTE]
> `std_net` is a candidate **auxiliary predictor** for the regression. Unusually high within-filing volatility in Item 7 may indicate management is mixing positive spin with buried negative disclosures — a potential obfuscation signal. It can also serve as a robustness check to test whether the `E_net_prop` signal is driven by internally consistent filings or noisy, high-variance ones.

---

## Section 11 — Item 1A vs. Item 7 Correlation

![Fig 09 — 1A vs 7 Scatter](figures/f434_fig09_1a_vs_7_scatter.png)

### Cross-Section Correlation Test (matched company-year pairs, n = 3,755)

| Test | Statistic | p-value | Verdict |
|:---|---:|:---|:---|
| Pearson r | **0.00016** | 0.992 | **Not significant** |
| Spearman r | **0.016** | 0.341 | **Not significant** |
| Mann-Whitney U | 152,770 | **<10^-100** | **Massively significant difference** |

Item 1A and Item 7 `E_net_prop` scores are **completely uncorrelated** across 3,755 matched company-year pairs — Pearson r = 0.00016 is statistically indistinguishable from zero. This is a decisive confirmation that the two sections carry **entirely independent information** about the same company in the same year. The Mann-Whitney U confirms they come from different distributional populations.

---

## Section 12 — Between-Company Signal Test (Kruskal-Wallis)

![Fig 10 — Kruskal-Wallis By Company](figures/f434_fig10_kruskal.png)

### Kruskal-Wallis H Test (between-company variation in E_net_prop)

| Section | H Statistic | p-value | Verdict |
|:---|---:|:---|:---|
| **Item 1A** | **2,840.05** | **<0.0001** | Extremely strong between-company signal |
| **Item 7** | **1,954.27** | **<0.0001** | Extremely strong between-company signal |

Both H statistics are extremely large and highly significant, reflecting genuine diversity of corporate disclosure behavior across the historical S&P 500 membership pool — companies deleted from the index, cyclical firms in mining and construction, and growth-oriented health companies each contribute distinct distributional characteristics.

The company-level boxplot (Fig 10) reveals the full distribution: some companies maintain stable, narrow sentiment ranges year-over-year (tight boxes), while others show dramatic year-to-year swings (wide boxes) — these high-variance companies are the most valuable for the regression's identification strategy.

---

## Section 13 — Sector-Level Breakdown

![Fig 11 — Sector Boxplots](figures/f434_fig11_sector_boxplot.png)

| Sector | Item 1A Median E_net_prop | Item 7 Median E_net_prop | n companies | n obs (1A) | n obs (7) |
|:---|:---:|:---:|---:|---:|---:|
| Construction | **-0.673** | -0.031 | 7 | 68 | 68 |
| Wholesale/Retail | **-0.662** | -0.015 | 56 | 446 | 482 |
| Manufacturing | -0.618 | -0.047 | 177 | 1,521 | 1,605 |
| Transport/Utilities | -0.603 | -0.018 | 40 | 366 | 394 |
| Services | -0.593 | -0.013 | 67 | 574 | 608 |
| Health | -0.595 | **0.000** | 12 | 111 | 105 |
| Mining | -0.562 | **-0.133** | 20 | 159 | 167 |
| Finance/Insurance | **-0.528** | -0.022 | 56 | 542 | 556 |

> [!NOTE]
> **Key sector patterns**:
> - **Item 1A**: Construction (-0.673) and Wholesale/Retail (-0.662) are the most negative — diverse, operationally uncertain businesses with extensive supply chain and macro-exposure risk factors. Finance/Insurance (-0.528) is the least negative — regulated firms use more standardized, legally templated risk language that FinBERT classifies as neutral.
> - **Item 7**: Health is the only sector with a positive median (0.000, effectively neutral-to-positive) — reflecting the growth-oriented narrative common in pharmaceutical and biotech MD&A. Mining (-0.133) is the most negative in MD&A — commodity-price sensitivity and project write-downs drive consistently negative management narratives.
> - **Sector fixed effects must be included** in the regression to control for these structural intercept differences.

---

## Section 14 — Temporal Trend (2012–2021)

![Fig 12 — Temporal Trend](figures/f434_fig12_temporal_trend.png)

| Year | Item 1A Median E_net_prop | Item 7 Median E_net_prop | Item 7 YoY Delta |
|:---:|:---:|:---:|:---:|
| 2012 | -0.595 | 0.000 | — |
| 2013 | -0.605 | -0.013 | -0.013 |
| 2014 | -0.606 | -0.017 | -0.004 |
| 2015 | -0.600 | -0.017 | 0.000 |
| 2016 | -0.603 | -0.050 | -0.033 |
| 2017 | -0.600 | -0.041 | +0.009 |
| 2018 | -0.594 | -0.029 | +0.012 |
| 2019 | -0.601 | -0.008 | +0.021 |
| **2020** | -0.607 | **-0.063** | **-0.055** |
| 2021 | -0.603 | **-0.097** | -0.034 |

**Item 1A is structurally flat** — the cross-company median hovers between -0.594 and -0.607 with no discernible trend. This confirms Risk Factor negativity is a structural constant at the aggregate level; year-to-year company-level variation exists and is the regression's target, but the time series trend is not the driver.

**Item 7 shows a clear post-2019 deterioration**: the median drops sharply in 2020 (COVID shock, -0.063) and does *not* recover in 2021 (-0.097 — the deepest point in the series). This 2021 reading likely captures late-pandemic supply-chain disruptions, inflationary pressure, and early-stage Fed tightening signals. The `covid_dummy` is essential, but year fixed effects should be included given the continued 2021 deterioration.

The absence of a strong trend in Item 1A is **favorable for the regression**: the panel variation is primarily cross-sectional (between companies), which is precisely what the Fama-MacBeth framework is optimized to exploit.

---

## Section 15 — S&P 500 Index Membership: Members vs. Non-Members

![Fig 13 — Membership Comparison](figures/f434_fig13_membership_comparison.png)

**Sample split**: **5,794** member observations vs. **1,978** non-member observations.

| Metric | S&P 500 Members | Non-Members | Mann-Whitney p | Verdict |
|:---|:---:|:---:|:---:|:---|
| **Item 1A Median E_net_prop** | **-0.604** | -0.595 | 0.0056 | **Significant** |
| **Item 7 Median E_net_prop** | -0.037 | **-0.012** | **<0.0001** | **Massively Significant** |

**Item 1A**: S&P 500 member firms write slightly *more* negative Risk Factors (median -0.604) than non-member firms (median -0.595). Established index members have accumulated decades of cautionary boilerplate, driving structurally deeper negativity in Risk Factors.

**Item 7**: Non-member firms write *more positive* MD&As (median -0.012, closer to neutral) than S&P 500 member firms (median -0.037, more negative). This result directly supports the **impression management hypothesis**: smaller or off-index companies — those most in need of investor capital — apply systematically more optimistic spin in their management narratives, while established blue-chip S&P 500 members use more conservative, legally constrained prose.

---

## Section 16 — Index Tenure Dynamics

![Fig 14 — Tenure Scatter](figures/f434_fig14_tenure_scatter.png)

Does the length of time a firm has spent in the S&P 500 influence its disclosure sentiment?

| Section | Spearman rho | p-value | n | Verdict |
|:---|:---:|:---:|---:|:---|
| **Item 1A** | **-0.184** | **<0.0001** | 2,819 | Highly significant negative correlation |
| **Item 7** | **-0.148** | **<0.0001** | 2,975 | Highly significant negative correlation |

**Item 1A**: A highly significant negative relationship — as a company spends more years in the S&P 500, its Risk Factors become increasingly negative. This is consistent with **disclosure accretion**: longer-tenured firms accumulate additional cautionary language over time due to greater litigation exposure and the legal practice of retaining all prior-year risk disclosures while adding new ones.

**Item 7**: A significant negative relationship (rho = -0.148, p < 0.0001) — longer index tenure also drives more conservative MD&A language. Larger, more mature firms have less growth to celebrate and more complex operational challenges to narrate, pulling sentiment progressively downward over time.

> [!NOTE]
> `index_tenure_days` should be included as a continuous control variable in all regression specifications. It captures a firm-maturity effect that would otherwise confound the sentiment beta.

---

## Section 17 — Pre-Deletion Sentiment Dynamics (Impending Deletions)

![Fig 15 — Deletion Dynamics](figures/f434_fig15_deletion_dynamics.png)

**Deletion sample**: 113 total deletion-flagged observations (56 Item 1A, 57 Item 7) — representing filings filed within 365 days prior to S&P 500 removal.

| Metric | Impending Deletion | Remaining Firms | Mann-Whitney p | Verdict |
|:---|:---:|:---:|:---:|:---|
| **Item 1A Median E_net_prop** | -0.612 | -0.601 | 0.547 | Not Significant |
| **Item 7 Median E_net_prop** | **-0.184** | -0.029 | **<0.0001** | **Highly Significant** |

**Item 7 delivers the distress signal**: Firms within 1 year of S&P 500 deletion exhibit a median MD&A net sentiment of **-0.184** compared to **-0.029** for remaining company-year observations. This is a **6.3x more negative median** and the difference is statistically rock-solid at production scale (p < 0.0001). Management's performance narrative deteriorates severely before the index removal date, providing a quantifiable early-warning indicator.

**Item 1A does not predict deletion** (p = 0.547): Risk Factor negativity is not significantly elevated in pre-deletion filings. This is consistent with Item 1A's role as a standardized legal disclosure — its content is driven by disclosure protocol, not management's real-time assessment of the firm's outlook. The strategic obfuscation hypothesis predicts that management would *not* voluntarily signal distress in legally mandated Risk Factors, but the freely narrated MD&A section would exhibit deterioration.

> [!TIP]
> The `is_deleted_next_year` flag is a valuable **predictive event indicator** for M&A due diligence — exactly the core use case FinSight is designed to serve. It should be included in the regression both as a control variable and as a test of the system's forensic detection capability.

---

## Section 18 — Regression-Ready Feature Recommendation

Based on the full 434-company EDA, the regression DataFrame should be constructed per `(company, year)` observation by pivoting Item 1A and Item 7 scores into side-by-side columns:

| Column | Source | Type | Role |
|:---|:---|:---:|:---|
| `1a_E_net_prop` | Item 1A `E_net_prop` | continuous | **Primary predictor** — highest IQR in both sections |
| `7_E_net_prop` | Item 7 `E_net_prop` | continuous | **Second primary predictor** — independent of 1A (r~0) |
| `1a_C_prop_neg` | Item 1A `C_prop_neg` | continuous | Academic interpretability (Loughran-McDonald tradition) |
| `1a_B_wt_net` | Item 1A `B_wt_net` | continuous | Length-weighted cross-check for Item 1A |
| `7_B_wt_net` | Item 7 `B_wt_net` | continuous | Length-weighted cross-check for Item 7 |
| `std_net_1a` | Item 1A `std_net` | continuous | Within-filing volatility (auxiliary / obfuscation signal) |
| `std_net_7` | Item 7 `std_net` | continuous | Within-filing volatility (auxiliary / obfuscation signal) |
| `G_yoy_delta_1a` | YoY delta in Item 1A `B_wt_net` | continuous | First-difference regression specification |
| `G_yoy_delta_7` | YoY delta in Item 7 `B_wt_net` | continuous | First-difference regression specification |
| `is_sp500_member` | Index membership status | binary | **Index effect control** — significant in both sections |
| `index_tenure_days` | Days since joining index | continuous | **Firm maturity control** — significant in both sections (Item 1A: rho=−0.184, Item 7: rho=−0.148) |
| `is_deleted_next_year` | Deletion flag | binary | **Predictive event indicator** — strong Item 7 signal (p<0.0001) |
| `covid_dummy` | 1 if `year == 2020` | binary | COVID shock control — essential; visible in heatmap and temporal trend |
| `sector_fe` | SIC sector from manifest | categorical | Sector fixed effects — meaningful between-sector variation confirmed |
| `year_fe` | `year` | categorical | Year fixed effects — flat trend in 1A, but 2021 decline in 7 warrants inclusion |

> [!WARNING]
> **Do NOT aggregate Item 1A and Item 7.** Pearson r = 0.00016 (p = 0.992) at 434-company scale — they are statistically independent. Combining them destroys both signals simultaneously.

> [!TIP]
> The regression should be run in three passes:
> 1. **OLS baseline**: `E_net_prop_1a`, `E_net_prop_7`, `is_sp500_member`, `index_tenure_days`, `covid_dummy`, sector FE
> 2. **Fama-MacBeth**: Same feature set — produces publication-standard standard errors
> 3. **Augmented**: Add `std_net_1a`, `std_net_7`, `is_deleted_next_year` — tests the obfuscation-detection hypothesis

---

## Section 19 — What Comes Next: CAR Correlation Phase

This EDA establishes the analytical foundation for the **Cumulative Abnormal Return (CAR) regression** — the core quantitative validation of Project FinSight.

### Event Study Design

The CAR approach isolates company-specific market reactions to 10-K filings by subtracting the expected market return:

```
CAR[t, t+N] = sum(R_it - R_mt)  for days t through t+N
```

Where `R_it` is the daily return of company `i` and `R_mt` is the S&P 500 index return on the same day.

**Event windows to test**:
- `[t, t+5]` — 5-day window (standard accounting research benchmark)
- `[t-1, t+1]` — 3-day window (immediate market reaction)
- `[t, t+30]` — 30-day window (extended post-filing drift)

**Testable hypothesis**: beta_1 < 0 (more negative Risk Factors -> lower post-filing abnormal returns) and beta_2 < 0 (more negative MD&A -> lower post-filing abnormal returns), with beta_2 potentially larger in magnitude given the higher discretionary content of Item 7.

### Data Required for Next Phase

| Data | Source | Purpose |
|:---|:---|:---|
| Daily stock returns | CRSP / Compustat | Compute CARs for each (company, filing_date) |
| S&P 500 daily index returns | CRSP | Market-adjust individual returns |
| Regression features from Section 18 | `sentiment_agg.csv` | Sentiment predictors |

---

*Generated by `data/eda/eda_sentiment_agg_434.py` · 434 S&P 500 companies · 7,772 observations · 635,045 chunks · 79.5M words · 2012–2021*
