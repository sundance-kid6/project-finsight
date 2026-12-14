Project FinSight: Final Report
A Quantitative Forensic Analysis of 10-K Disclosure Sentiment and Cumulative Abnormal Returns

Max Young
Originally developed independently for MSA 8700 (Summer 2026), Georgia State University

---

# Domain I: Business Problem

In financial economics, corporate entities facing operational distress frequently exploit a phenomenon known as Strategic Obfuscation, or the Management Obfuscation Hypothesis. When a firm's internal performance or liquidity position deteriorates, executives rarely commit blatant financial forgery due to the severe regulatory penalties and criminal liabilities associated with securities fraud. Instead, they weaponize language to deliberately lower the readability of mandatory annual disclosures, banking on information overload and investor or analyst inattention to mask significant underlying risk factors. Because a standard corporate 10-K filing routinely exceeds 100,000 words of unstructured, highly dense legal text, human due diligence teams struggle to spot subtle changes in narrative reporting from one fiscal year to the next.

This information asymmetry becomes exceptionally critical during liquidity-driven corporate acquisitions. Target companies starving for immediate cash runway have a massive incentive to execute a window dressing strategy—using hyper-complex, ambiguous prose to portray a narrative of high-margin strategic expansion rather than an impending bankruptcy. If the acquiring firm's Mergers & Acquisitions (M&A) due diligence team fails to penetrate this linguistic camouflage, they risk overvaluing the asset, leading to severe post-integration corporate write-downs and stock price crashes.

The research question therefore is direct and consequential: **Can the sentiment of 10-K filings be systematically quantified to predict subsequent abnormal stock market returns, and if so, which sections of the filing carry the most information?**

---

# Domain II: Analytics Problem & Project Evolution

Project FinSight is a state-enforced, automated forensic financial analysis engine designed to evaluate qualitative corporate transparency. It acts as an automated forensic financial analyst. This system addresses the business challenge of tactical disclosure by converting the subjective evaluation of corporate reporting into a quantitative, automated text analytics solution.

## The Original Design: Graph-RAG Forensic Engine

The project's initial scope centered on a multi-agent Graph-RAG (Retrieval-Augmented Generation) architecture. The conceptual design called for a knowledge graph built on Neo4j, in which each company's 10-K filing sections were ingested as interconnected graph nodes, and LangGraph-orchestrated agents—a Sentiment Auditor, a Quantitative Extractor, and a Linguistic Critic—would cross-examine disclosures to algorithmically expose corporate double-speak.

By framing this as an automated graph-based information retrieval and multi-agent validation problem, the original system sought to eliminate human cognitive fatigue and establish an algorithmic baseline to verify if a target company is disclosing its actual risk parameters transparently.

## The Empirical Pivot

In practice, the project evolved along a more rigorous and academically grounded trajectory. Before activating the full GraphRAG multi-agent architecture, it became clear that a quantitative econometric baseline was not merely preparatory—it was the core analytical contribution. With the acquisition of Cumulative Abnormal Return (CAR) data merged by Dr. Ying Liang (Georgia State University, Department of Accounting), the research question became empirically tractable at scale.

The project therefore pivoted from building a forensic conversational agent to executing a formal event study: **testing whether FinBERT-derived sentiment scores from 10-K filings predict Cumulative Abnormal Returns (CAR) across multiple time horizons.** This is not a retreat from the original thesis—it is the foundation upon which the full forensic system can eventually be deployed.

---

# Domain III: Data

## Data Architecture & Sourcing

The text corpora for Project FinSight are sourced directly from standardized, pre-tokenized financial report data repositories hosted on the Hugging Face Hub, specifically utilizing the `khaihernlow/financial-reports-sec` historical archive. By leveraging these curated upstream data repositories, the solution eliminates the systemic instability, parsing errors, and scraping latencies associated with raw SEC EDGAR web requests.

For each target corporation, the data layer ingests immutable, multi-megabyte JSON-wrapped documents containing strict document metadata keys (`accessionNumber`, `filingDate`, `formType`). The data footprint isolates text streams explicitly corresponding to **Item 1A (Risk Factors)** and **Item 7 (Management's Discussion and Analysis / MD&A)**, tracking explicit text metadata attributes including document character lengths and vocabulary token distributions before any structural transformations are initiated by the downstream preprocessing layer.

## Why Item 1A and Item 7 Are Treated Separately

A 10-K filing contains many sections. Project FinSight focuses on two, and treats them as completely independent signals. This is not a simplification—it is a data-driven design decision confirmed by statistical testing.

**Item 1A — Risk Factors** is where management is legally required to disclose every material risk facing the business. By its very nature, this section is written in cautionary, forward-looking language. The language here is structurally negative, and any meaningful change in its negativity over time signals that management perceives growing operational or financial risk.

**Item 7 — Management's Discussion and Analysis (MD&A)** is management's narrative of the year's performance—revenues, margins, strategic progress, and outlook. This section tends to mix positive and neutral language, and its tone shifts more directly with business momentum.

A Mann-Whitney U test comparing their sentiment distributions produced a p-value below $10^{-300}$, making the two distributions statistically incomparable. Combining them into a single predictor variable would be analytically incoherent. They are treated as two entirely separate features in all downstream regression analysis.

## Comparative Portfolio Setup: Mitigating Survivorship Bias

To rigorously evaluate the system's performance, establish statistically significant relationships, and eliminate survivorship bias, the project portfolio was expanded from current index members to encompass the entire historical S&P 500 membership from 2012 to 2021. By sourcing index constituents from `data/sp500_hist_cik.csv`—including companies that entered, exited, or were delisted from the index during this decade—the dataset represents a realistic, unbiased economic cycle.

**Data Ingestion & Scoring Status:**
- **Historical Ingestion:** Successfully filtered the index history to **684 unique CIKs** overlapping the 2012–2021 window, resulting in the ingestion of **426 unique companies** and **3,988 total 10-K filings** from the Hugging Face SEC repository.
- **Advanced Preprocessing & Deduplication:** Text streams were processed through a three-stage cleaning pipeline—filtering section header articles, splitting list enumerations, enforcing a hard 150-word text-level chunk guard, and deduplicating at the `(filing_date, form)` level.
- **Sentiment Scoring:** Completed full-scale batch scoring. The final master dataset covers **434 unique companies** mapped across all 7 sentiment aggregation strategies (A–G).
- **CAR Data Integration:** Dr. Ying Liang merged the sentiment dataset with Cumulative Abnormal Return data from WRDS CRSP/Compustat, yielding **3,729 complete firm-year observations** after requiring non-missing values across all regression variables.
- **Trading Date Alignment:** Standard SEC EDGAR filing dates were programmatically shifted to the next active trading day to avoid look-ahead bias in the event windows.

![Figure 1: S&P 500 Company Coverage Map (434 Companies, 2012–2021)](figures/f434_fig01_coverage.png)

## Descriptive Statistics

Table 1 summarizes the key financial and sentiment metrics across the panel.

### Table 1: Descriptive Statistics ($N = 3,729$ Firm-Year Observations)

| Variable | Description | Mean | Std Dev | Min | Median | Max |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `1a_E_net_prop` | Item 1A Net Sentiment ($E\_net\_prop$) | -0.596 | 0.129 | -1.000 | -0.602 | +0.167 |
| `7_E_net_prop` | Item 7 Net Sentiment ($E\_net\_prop$) | -0.044 | 0.153 | -0.911 | -0.032 | +0.611 |
| `car1y` | 1-Year Value-Weighted CAR | +0.056 | 0.303 | -1.545 | +0.056 | +6.380 |
| `car1y_ew` | 1-Year Equal-Weighted CAR | +0.075 | 0.315 | -1.442 | +0.081 | +6.123 |
| `log_at` | Firm Size ($\ln(\text{Total Assets})$) | 9.406 | 1.281 | 4.663 | 9.386 | 13.438 |
| `leverage` | Financial Leverage ($\text{Debt}/\text{Assets}$) | 0.626 | 0.243 | 0.043 | 0.619 | 3.629 |
| `btm` | Book-to-Market Ratio | 0.389 | 0.516 | -0.785 | 0.283 | 8.660 |
| `roa` | Return on Assets ($\text{Net Income}/\text{Assets}$) | 0.063 | 0.085 | -0.603 | 0.060 | +0.533 |

*Key Takeaway: Item 1A sentiment is structurally negative (mean $-0.596$) due to legally mandated risk disclosures, whereas Item 7 is near-neutral (mean $-0.044$). Both exhibit substantial cross-sectional variation, which is a prerequisite for meaningful regression analysis.*

---

# Domain IV: Methodology

## Stage 1: Data Stream Ingestion, Preprocessing & Regex Property Triage

Rather than parsing unformatted layout documents, Project FinSight streams clean text elements sequentially from the pre-processed `khaihernlow/financial-reports-sec` Hugging Face repository layer. Since the text blocks for Item 1A and Item 7 arrive pre-extracted and clean of visual markup noise, the system maps the raw string lists directly into schema-compliant Python primitives. The ingestion module instantiates high-speed Regular Expressions (`re`) over the cleaned text arrays to perform targeted pattern matching, dynamically extracting precise regulatory identifiers and filing timelines before any transformer inference is initiated.

## Stage 2: Domain-Adapted Sentiment Classification via FinBERT

Text chunks are routed to a local FinBERT inference engine. FinBERT evaluates the specific context of corporate polysemy, ensuring that standard accounting nouns like "liability" or industry commodities like "crude" are classified as neutral structural elements rather than false negative emotional signals. The model outputs a three-class probability distribution $(p_{positive}, p_{negative}, p_{neutral})$ for each ~150-word chunk.

## Stage 3: Aggregation Strategy Selection

FinBERT produces chunk-level scores, which must be aggregated into a single annual company-level metric. Seven aggregation strategies (A through G) were evaluated via Exploratory Data Analysis (EDA). The selection criterion was **cross-sectional Interquartile Range (IQR)**—the aggregation strategy with the highest IQR provides the most discriminatory power for regression analysis.

![Figure 2: IQR Comparison of 7 Sentiment Aggregation Strategies](figures/f434_fig03_strategy_iqr.png)

**Strategy E — Net Label Proportion ($E\_net\_prop$)** was selected as the primary sentiment metric. It is defined as:

$$E\_net\_prop = \frac{N_{positive} - N_{negative}}{N_{positive} + N_{negative} + N_{neutral}}$$

This formulation avoids the neutral mass dilution problem endemic to weighted average approaches: in sections like Item 1A where hundreds of neutral boilerplate sentences accompany a smaller set of clearly negative risk sentences, a naive average collapses towards zero and loses discriminatory power. By measuring the *net proportion* across all labeled chunks, $E\_net\_prop$ preserves the cross-sectional signal.

![Figure 3: FinBERT Score Distributions — Item 1A (left) and Item 7 (right)](figures/f434_fig04_score_dists_1A.png)

The distributional divergence between the two sections is visually dramatic. Item 1A negative scores are heavily concentrated near 1.0 (FinBERT correctly identifies legally mandated risk language as financially negative), while Item 7 produces a more dispersed, bimodal distribution reflecting management's discretionary narrative tone.

## Stage 4: Control Variable Construction & Winsorization

The following firm-level control variables were constructed from Compustat accounting data (as of each fiscal year `t`):

| Variable | Definition |
| :--- | :--- |
| `log_at` | $\ln(\text{Total Assets})$ — firm size proxy |
| `leverage` | $\text{Long-term Liabilities} / \text{Total Assets}$ |
| `btm` | Book Equity / Market Capitalization |
| `roa` | $\text{Net Income} / \text{Total Assets}$ |
| `sales_growth` | $\text{Sales}_t / \text{Sales}_{t-1} - 1$ |
| `rd_at` | $\text{R\&D Expenditures} / \text{Total Assets}$ |
| `loss` | Indicator: 1 if Net Income $< 0$ |

All continuous control variables were **winsorized at the 1st and 99th percentiles** prior to regression. This caps extreme outlier values (e.g., firms with deeply negative book equity or catastrophically negative ROA) without deleting observations. Failure to winsorize in financial panel regressions routinely biases coefficient estimates, as a single outlier observation can dominate the cross-section.

---

# Domain V: Empirical Results — Sentiment, Markets & the Slow Burn of Risk

## 5.1 The Central Narrative

When a company files its annual 10-K report, millions of words are released into the market. Data scientists and quantitative analysts often assume that efficient markets immediately process and price this information. Our regression results reveal a more nuanced market narrative—one driven by how long it takes human market participants to digest complex, qualitative information. Crucially, the speed at which this information is priced depends entirely on the *type* of disclosure:

```
                       [10-K Filing Date]
                                │
         ┌──────────────────────┴──────────────────────┐
         ▼                                             ▼
 [Item 1A: Risk Factors]                       [Item 7: MD&A]
         │                                             │
         ├─► Short-Term (3d/30d CAR)                   ├─► Short-Term (3d/30d CAR)
         │   Market Indifference (p > 0.10)            │   Market Indifference (p > 0.10)
         │                                             │
         └─► Long-Term (1-Year CAR)                    └─► Long-Term (1-Year CAR)
             Persistent Alpha Signal (p < 0.01)            No Alpha Signal (p > 0.30)
             "Real risks slowly materialize"               "PR boilerplate/already priced"
```

## 5.2 Econometric Methodology

Before presenting results, the methodology warrants explicit justification. A naive, pooled OLS regression of sentiment scores on stock returns would be statistically invalid in this setting for two reasons:

1. **Unobserved Firm Heterogeneity:** Intrinsically well-managed companies likely write both cleaner 10-Ks *and* generate higher returns. A pooled model would attribute this to the sentiment score itself, producing a spurious positive relationship.
2. **Macro-Level Time Shocks:** Bull markets systematically boost all firm-year returns simultaneously. Without year fixed effects, any annual variation in average sentiment would contaminate the coefficient estimate.

The following two estimators were employed to address these issues:

**Fama-MacBeth Regressions:** A standard asset-pricing methodology that runs separate cross-sectional OLS regressions for each year $t$, and then averages the annual coefficients. Newey-West standard errors are applied to the time series of annual coefficients to correct for temporal autocorrelation.

**PanelOLS with Entity and Time Fixed Effects:** Directly absorbs firm-level and year-level unobservables via indicator variables. By controlling for each firm's average disclosure tone and each year's market conditions, the estimator isolates the *within-firm, within-year variation* in sentiment as the source of identification. The F-test for poolability—which tests whether firm and year fixed effects are jointly significant—is highly significant across all specifications ($p = 0.0000$), confirming that the fixed effects structure is not only appropriate but strictly necessary.

The regression specification is as follows:

$$CAR_{i,t} = \alpha + \beta_1 \cdot E\_net\_prop_{i,t,s} + \gamma' X_{i,t} + \mu_i + \lambda_t + \varepsilon_{i,t}$$

Where $s \in \{\text{Item 1A}, \text{Item 7}\}$, $X_{i,t}$ is the vector of winsorized controls, $\mu_i$ denotes entity fixed effects, and $\lambda_t$ denotes time fixed effects.

## 5.3 The Item 1A Alpha Signal: A 1-Year Slow Burn

The real story unfolds over the subsequent 12 months. When we regress the 1-year Cumulative Abnormal Return (`car1y`) on the sentiment of **Item 1A (Risk Factors)**, a clean and statistically significant relationship emerges:

- Under the PanelOLS model with Entity and Time Fixed Effects, the coefficient for Item 1A sentiment is **$\beta = 0.1463$** with a **p-value of 0.0144** — significant at the 5% level.
- When we benchmark against equal-weighted market returns (`car1y_ew`) to test whether mega-cap stocks drive the result, the coefficient strengthens to **$\beta = 0.1706$** with a **p-value of 0.0081** — significant at the 1% level.

**What this means:** Companies that write less negative/more positive Risk Factors (higher $E\_net\_prop$) outperform their risk-adjusted market benchmark by **14.6% to 17.1%** over the following year. Because Risk Factors detail the actual structural vulnerabilities of a firm, it takes a full year of operations for these disclosed realities to materialize in earnings and stock returns. This is a classic **alpha signal**—a persistent predictive relationship that a systematic trading strategy could exploit by selecting stocks based on unstructured text.

Crucially, this is *not* simply showing that good companies write clean 10-Ks. Because entity fixed effects absorb each firm's long-run average disclosure tone, the coefficient identifies the effect of a *firm improving its risk disclosure relative to its own history.* When a specific company writes an unusually clean Item 1A in a given year, the market underreacts, and the stock drifts upward over the following 12 months as the improved risk fundamentals materialize.

**Figure 4** visualizes this relationship by plotting mean 1-Year CAR for firms sorted into quintiles based on their *residualized* Item 1A sentiment—controlling for size, leverage, and fixed effects to isolate the pure text-based signal:

![Figure 4: 1-Year Cumulative Abnormal Return by Residualized Item 1A Sentiment Quintile](figures/residualized_car_1y.png)

The monotonic upward gradient across quintiles—lowest CAR for firms with the most negative unexplained Item 1A tone, highest CAR for firms with the most positive unexplained tone—provides a direct visualization of the alpha gradient embedded in Risk Factor disclosures.

## 5.4 The Short-Term Indifference: Semi-Strong Market Efficiency

For 3-day and 30-day CAR windows, neither Item 1A nor Item 7 sentiment exhibits any statistically significant relationship with abnormal returns. All p-values exceed 0.10 across both Fama-MacBeth and PanelOLS specifications.

Far from invalidating the study, **these non-results are economically meaningful.** They confirm that the market is semi-strong form efficient in the short run with respect to this class of qualitative text. 10-Ks are too long, too legalistic, and too structurally complex to be fully parsed and priced by automated trading algorithms within a three-day filing window. The absence of short-term significance also confirms that the study is not capturing look-ahead bias or data mining artifacts: if the model had found significance everywhere, that would be the warning sign.

## 5.5 MD&A: Management's Cheap Talk

In stark contrast to Risk Factors, the sentiment in **Item 7 (MD&A)** exhibits no statistically significant relationship with long-term abnormal returns across any model specification. In the 1-year regressions, the coefficient for Item 7 ranges from $0.0229$ to $0.0493$, with p-values ranging from $0.31$ to $0.64$.

**The Accounting Interpretation:** Item 7 is highly curated by corporate communications and legal teams. It contains forward-looking statements that management has already communicated to the market via quarterly earnings calls and press releases filed weeks before the 10-K. By the time the annual report is filed, MD&A sentiment is largely pre-priced by the market. Furthermore, the legally binding constraints of Item 1A—which expose management to securities fraud liability for material omissions—force a degree of factual disclosure that the discretionary MD&A does not require. The market correctly discounts the MD&A as a managed, public-relations-optimized narrative.

This structural independence between the two sections is confirmed visually in **Figure 5**, which demonstrates near-zero correlation ($r = 0.00016$) between a firm's Item 1A and Item 7 sentiment in a given year:

![Figure 5: Item 1A vs. Item 7 Sentiment — Near-Zero Correlation (r = 0.00016)](figures/f434_fig09_1a_vs_7_scatter.png)

The absence of correlation underscores that management's MD&A narrative routinely diverges from the firm's disclosed legal risk profile. Companies that are legally required to acknowledge significant risks in Item 1A often simultaneously present an optimistic strategic narrative in Item 7. This divergence itself represents a potential forensic signal—one that the next phase of the project will exploit.

## 5.6 Multi-Horizon Econometric Summary

Table 2 presents the complete multi-horizon PanelOLS regression results across all six CAR windows, separately for Item 1A and Item 7. All models include Entity and Time Fixed Effects alongside the full control vector. Standard errors are reported in parentheses.

### Table 2: Multi-Horizon PanelOLS Regression Results ($N = 3,729$)
*All models include Entity Fixed Effects, Time Fixed Effects, and controls: `log_at`, `leverage`, `btm`, `roa`, `loss`, `sales_growth`, `rd_at`.*

| Target Variable | Horizon | Item 1A $\hat{\beta}$ | Item 1A $p$-Value | Item 7 $\hat{\beta}$ | Item 7 $p$-Value |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`car3d`** | 3-Day (VW) | -0.0003 *(0.0081)* | 0.9663 | +0.0081 *(0.0061)* | 0.1840 |
| **`car3d_ew`** | 3-Day (EW) | -0.0005 *(0.0082)* | 0.9464 | +0.0080 *(0.0061)* | 0.1850 |
| **`car30d`** | 30-Day (VW) | +0.0195 *(0.0212)* | 0.3559 | +0.0237 *(0.0151)* | 0.1147 |
| **`car30d_ew`** | 30-Day (EW) | +0.0268 *(0.0218)* | 0.2185 | +0.0258 *(0.0150)* | 0.1200 |
| **`car1y`** | **1-Year (VW)** | **+0.1463\*** *(0.0598)* | **0.0144** | +0.0229 *(0.0498)* | 0.6450 |
| **`car1y_ew`** | **1-Year (EW)** | **+0.1706\*\*** *(0.0643)* | **0.0081** | +0.0493 *(0.0486)* | 0.3106 |

*Robust standard errors in parentheses. \* Significant at 5% level ($p < 0.05$); \*\* Significant at 1% level ($p < 0.01$).*

## 5.7 Structural Control Variable Behavior

All control variables behaved in strict accordance with established corporate finance theory, constituting a strong internal validity check:

- **Firm Size (`log_at`):** Consistently negative and highly significant ($p = 0.0000$) in the 1-year specifications, capturing the well-documented size premium—smaller firms generate higher risk-adjusted returns.
- **Leverage:** Strongly positive and significant ($p = 0.0000$), representing the distress/risk premium demanded by equity holders of highly levered firms.
- **Profitability (`roa`):** Negative in the fixed-effects specification (consistent with the profitability anomaly after controlling for firm-level averages).
- **Book-to-Market (`btm`):** Positive and significant in the 1-year horizon, consistent with the value premium.

The correct sign and magnitude of all theoretical controls substantially increases confidence that the Item 1A coefficient is not a statistical artifact.

---

# Domain VI: Technical Architecture & Deployment

## Core Technology Stack

**Development Environment:** Python 3.11+ running within Visual Studio Code, with version control managed via Git.

**Containerized Execution:** All pipeline commands are executed through Docker Compose to maintain a unified execution state and enforce resource constraints. The stack consists of:
- `finsight-pipeline`: The Python application container, installing all dependencies from `requirements.txt`.
- `finsight-neo4j`: A Neo4j Community Server container configured with hard memory execution caps (`dbms.memory.heap.max_size=2g`, `pagecache_size=1g`).

**Regression Stack:** The production regression script (`analysis/run_regressions.py`) executes inside the `finsight-pipeline` container and uses `linearmodels`, `statsmodels`, and `scipy` for econometric inference.

**Natural Language Processing:** FinBERT serves as the core NLP model, fine-tuned specifically on corporate financial phrase banks.

## Knowledge Graph Schema

The underlying data structure is modeled as a hierarchical Knowledge Graph (KG) built inside Neo4j. The conceptual schema dictates that a base `(:COMPANY)` node contains structural attributes (Ticker, CIK, Industry Sector) and connects via directed relationships to annual `(:FILING)` nodes. These filing nodes branch into specific `(:SECTION)` nodes representing Item 1A and Item 7. Consecutive fiscal years are linked sequentially using directional time-series edges that encode semantic drift:

```
(:Section {item: "1A", year: 2023}) -[:EVOLVED_TO {cosine_distance: Δ}]-> (:Section {item: "1A", year: 2024})
```

This graph configuration allows the engine to trace semantic trajectories over a continuous corporate timeline—forming the computational backbone for future forensic double-speak detection.

## Multi-Agent Orchestration (Planned)

The full Graph-RAG architecture implements LangGraph as the core stateful orchestration engine. Three specialized agents operate concurrently over the shared knowledge graph:

- **Sentiment Auditor Agent:** Reads FinBERT sentiment logs from the Neo4j graph to establish the tone profile of a target company's disclosures over time.
- **Quantitative Extractor Agent:** Writes direct Cypher queries to pull raw, audited balance sheet metrics (debt-to-equity ratio, liquidity runway) from the graph.
- **Linguistic Critic Agent:** Calculates year-over-year semantic cosine distance between identical section nodes to detect prose restructuring—the primary quantitative signature of corporate double-speak.

A Critic-Reconciler node evaluates contradictions across the three agents' outputs and routes execution back into the loop until all anomalies are reconciled.

---

# Domain VII: Evaluation, Lifecycle Management & Future Research

## 7.1 Completed Work: Empirical Validation

The core empirical contribution of this project is now complete. The production regression pipeline has been validated across 3,729 firm-year observations, executing 24 distinct model specifications (2 sections × 6 CAR horizons × 2 estimators). The results are documented in full in `reports/regression_results.txt` and summarized in `reports/regression-report.md`.

## 7.2 Next Phase: Portfolio Backtesting & Sharpe Ratio Calculation

Now that a statistically significant 1-year alpha signal in Item 1A has been confirmed, the next phase constructs a **long-short portfolio trading strategy**: buying the top decile of firms ranked by annual Item 1A sentiment and shorting the bottom decile. The Sharpe Ratio will be calculated to assess whether the gross alpha survives realistic market frictions:

$$\text{Sharpe Ratio} = \frac{\text{Strategy Return} - \text{Risk-Free Rate}}{\text{Portfolio Volatility}}$$

Three market frictions warrant explicit modeling before declaring the strategy production-ready:
- **Filing Season Clustering:** ~75% of 10-Ks are filed in Q1 (late February–March), concentrating portfolio rebalancing into a narrow annual window. Annual turnover is estimated at 20–30%.
- **Short-Side Borrow Costs:** Shorting the bottom decile (most negative risk disclosures) requires monitoring stock borrow fees, particularly for micro-cap constituents with limited float.
- **Transaction Costs:** Because annual rebalancing exhibits low turnover, transaction costs are estimated at $<15$ bps per year, preserving virtually all of the $+3.1\%$ to $+17.1\%$ gross alpha spread.

## 7.3 Next Phase: Unlocking Hidden Sentiment in Item 7

The Item 7 result—that management's MD&A text contains no statistically significant long-term signal—represents the original unresolved thesis of Project FinSight. A superficially neutral or positive MD&A score may still contain hidden distress information buried under layers of legal boilerplate. Three advanced NLP techniques are scoped to extract this sub-surface signal:

**Technique A — Year-over-Year (YoY) Textual Similarity:** Measuring the Jaccard or Cosine similarity of a company's Item 7 text compared to its previous year's filing. Because most healthy companies copy-paste a high proportion of their MD&A from year to year (~90%+ similarity), a sudden drop in similarity—even if the new text appears superficially positive—signals that management was *forced to rewrite*, typically to explain away emerging problems. Academic research confirms that YoY MD&A similarity changes are among the most robust predictors of future earnings surprises.

**Technique B — Sentiment Divergence Analysis:** Contrasting the computed MD&A sentiment score against actual trailing financial metrics (ROA growth, sales growth). High positive sentiment in the face of declining fundamentals produces a **sentiment divergence score** that quantifies the degree of cheap talk. A firm with a positive $E\_net\_prop$ in Item 7 and simultaneously falling ROA has a high divergence score—a candidate for forensic audit.

**Technique C — Topic Modeling & Specific Risk Disclosures:** Implementing LDA (Latent Dirichlet Allocation) or BERTopic to extract key latent themes from the MD&A. Tracking the emergence of specific negative thematic clusters—vocabulary concentrated around "inventory write-down," "liquidity constraints," "covenant compliance," or "goodwill impairment"—can expose risk that management embeds in low-frequency, contextually buried sentences, even when the aggregate sentiment score appears benign.

## 7.4 System Evaluation Framework

The full GraphRAG system, when deployed, will be evaluated through two diagnostic layers:

**Layer 1 — RAGAS Framework (Retrieval Quality):** The final forensic report outputs are scored across three parameters:
- *Faithfulness:* Whether the generated compliance report is strictly derived from the Neo4j graph context.
- *Answer Relevance:* Whether the multi-agent routing layer successfully addressed the core constraints of the user's risk query.
- *Context Recall:* Whether all required historical document chunks were surfaced from the graph to support the analysis.

**Layer 2 — Behavioral Funnel Analytics (Workflow Efficiency):** Agent nodes and tool handoffs are modeled as a conversion funnel:

```
User Query (Visit) → State Routing (Browse) → Graph Traversals (Cart Add) → Report Synthesis (Purchase)
```

System logs are transformed into state transition matrices to compute Task Completion Rate (TCR) and Mean Steps-to-Completion (MSC), pinpointing fragile routing loops or tool exceptions before production deployment.

---

# Conclusion

Project FinSight demonstrates that the unstructured text of SEC 10-K filings—specifically the legally mandated Risk Factors section (Item 1A)—contains a statistically significant, persistent alpha signal that predicts long-term cumulative abnormal stock returns. The market does not price this information immediately; it takes a full year for the economic realities encoded in risk disclosures to materialize in firm performance and stock prices.

The project evolved from its original conception as a Graph-RAG forensic engine into a rigorous empirical event study. This evolution is not a compromise—it is the necessary first step in building a credible forensic system. The quantitative baseline established here confirms that the information content of 10-K text is real, measurable, and persistent. The architectural components for the full forensic pipeline—the knowledge graph, the multi-agent orchestration layer, and the semantic drift detection engine—remain on the forward roadmap, now anchored by an empirically validated foundation.

The market underreads risk. Project FinSight is built to read it.

---

*Full regression output: `reports/regression_results.txt`*  
*Full interim regression report: `reports/regression-report.md`*
