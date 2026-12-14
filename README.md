# Project FinSight: Reading Between the Risk Factors

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Project FinSight** is an automated NLP, Knowledge Graph, and econometric analysis pipeline designed to quantify qualitative corporate transparency in SEC Form 10-K filings (Item 1A Risk Factors and Item 7 MD&A) and test whether disclosure sentiment predicts subsequent Cumulative Abnormal Returns (CAR).

> **Author & Academic Context**  
> Created by **Max Young**. Originally developed for **MSA 8700 (Summer 2026)** at **Georgia State University**. All system architecture, data pipeline engineering, NLP scoring, econometric modeling, visualizations, and written reports in this repository are wholly the independent work of Max Young.

---

## Key Empirical Findings (2012–2021, 434 S&P 500 Constituents)

Production regressions across **3,729 firm-year observations** using **Fama-MacBeth** (Newey-West SEs) and **PanelOLS** (Entity & Time Fixed Effects) uncover a sharp divergence between legal risk disclosures and management narrative:

| Independent Variable | Dep. Var: Value-Weighted CAR (`car1y`) | Dep. Var: Equal-Weighted CAR (`car1y_ew`) |
| :--- | :---: | :---: |
| **Item 1A Sentiment** (`1a_E_net_prop`) | **+0.1463\*** *(0.0598, p = 0.0144)* | **+0.1706\*\*** *(0.0643, p = 0.0081)* |
| **Item 7 Sentiment** (`7_E_net_prop`) | +0.0229 *(0.0498, p = 0.6450)* | +0.0493 *(0.0486, p = 0.3106)* |
| *Entity & Time Fixed Effects* | *Yes* | *Yes* |

*\* Significant at 5% level; \*\* Significant at 1% level.*

- **Short-Term Indifference:** Neither Item 1A nor Item 7 sentiment predicts 3-day or 30-day CAR ($p > 0.10$), consistent with semi-strong form efficiency for dense regulatory text.
- **1-Year Item 1A Slow-Burn Alpha:** Firms with unexpectedly cleaner Item 1A Risk Factors outperform their market benchmark over the subsequent 12 months ($p < 0.01$ equal-weighted).
- **Item 7 ("Cheap Talk"):** MD&A sentiment shows zero correlation with Item 1A ($r = 0.00016$) and no statistically significant long-term return predictability ($p > 0.30$).

See the full write-ups in [`reports/final_report.md`](reports/final_report.md), [`reports/regression-report.md`](reports/regression-report.md), and [`reports/eda_sentiment_agg_434_findings.md`](reports/eda_sentiment_agg_434_findings.md).

---

## Repository Structure

```text
project-finsight/
├── src/                        # Core ingestion, preprocessing, FinBERT scoring, Neo4j & LLM clients
│   ├── ingest.py
│   ├── preprocess_ingested_filings.py
│   ├── deduplicate_filings.py
│   ├── score_sp500.py
│   ├── consolidate_scores.py
│   ├── neo4j_client.py
│   ├── load_graph.py
│   ├── llm_client.py
│   └── validate_schema.py
├── analysis/                   # EDA, date/membership alignment, PanelOLS/Fama-MacBeth, plotting
│   ├── eda_sentiment.py
│   ├── eda_sentiment_agg_434.py
│   ├── add_membership_features.py
│   ├── add_trading_dates.py
│   ├── run_regressions.py
│   ├── generate_car_plots.py
│   ├── generate_fig1_combined_dist.py
│   ├── generate_residualized_car_plots.py
│   ├── pipeline_sankey.py
│   └── gen_pipeline_diagram.py
├── reports/                    # Final reports, regression logs, and publication figures
│   ├── final_report.md
│   ├── regression-report.md
│   ├── executive_manager_report.md
│   ├── eda_sentiment_agg_434_findings.md
│   ├── regression_results.txt
│   └── figures/
├── docs/                       # Formal system scope and architecture specification
│   └── PROJECT_DEFINITION.md
├── tests/                      # Unit tests for text preprocessing filters
│   └── test_preprocessing_filters.py
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── requirements_gpu.txt
├── .env.example
└── LICENSE
```

---

## Pipeline Overview

```text
[Hugging Face Hub / SEC 10-K Archive]
           │
           ▼
   src/ingest.py                        ← streams & filters 10-K JSONL (Item 1A + Item 7)
           │
           ▼
   src/preprocess_ingested_filings.py   ← sentence-boundary chunking (~150 words/chunk)
   src/deduplicate_filings.py           ← (filing_date, form) deduplication
           │
           ▼
   src/score_sp500.py                   ← FinBERT batch scoring (checkpoint/resume, CPU or DirectML GPU)
   src/consolidate_scores.py            ← merges scoring runs into master dataset
           │
           ▼
   analysis/eda_sentiment_agg_434.py    ← 434-company EDA & figure generation
   analysis/run_regressions.py          ← Fama-MacBeth & PanelOLS (Entity & Time FE)
           │
           ▼
   src/load_graph.py + src/neo4j_client.py  ← Neo4j knowledge graph & telemetry
```

---

## Data Sourcing & Reproducibility

Raw and intermediate datasets (`data/`) are intentionally excluded from version control via `.gitignore`:

1. **SEC 10-K Text Corpora (Public):** Streamed directly from Hugging Face (`khaihernlow/financial-reports-sec`) using `src/ingest.py`. Coverage spans approximately through 2021.
2. **Market Returns & Accounting Controls (Licensed):** Cumulative Abnormal Returns (`car3d`, `car30d`, `car1y`, value-weighted and equal-weighted) and Compustat firm controls (`log_at`, `leverage`, `btm`, `roa`, `loss`, `sales_growth`, `rd_at`) require institutional **WRDS (CRSP / Compustat)** access and are not redistributed in this public repository.

---

## Setup & Usage

### Prerequisites
- **Python 3.11+**
- **Docker Desktop** (recommended for Neo4j + containerized execution; minimum 8 GB RAM allocated)

### 1. Configure Environment Variables
Copy `.env.example` to `.env` and fill in your local Neo4j and Ollama endpoint settings:
```bash
cp .env.example .env
```

### 2. Build & Start Containers
```bash
docker compose build
docker compose up -d
docker compose ps
```
Neo4j Browser is available at `http://localhost:7474` once healthy.

### 3. Run Pipeline Stages
```bash
# Single-filing ingestion test
docker compose exec app python src/ingest.py --test

# FinBERT sentiment scoring (checkpoint-safe)
docker compose exec app python src/score_sp500.py

# Consolidate multi-run checkpoints & compute membership features
docker compose exec app python src/consolidate_scores.py

# Run 434-company EDA and regenerate figures into reports/figures/
docker compose exec app python analysis/eda_sentiment_agg_434.py

# Run production Fama-MacBeth & PanelOLS regressions (requires merged WRDS panel)
docker compose exec app python analysis/run_regressions.py
```

### 4. Optional: Native Windows AMD GPU Scoring (DirectML)
```powershell
python -m venv finsight-env
.\finsight-env\Scripts\Activate.ps1
pip install -r requirements_gpu.txt
python src/score_sp500.py --sample-pct 1.0 --batch-size 8
```

### 5. Run Tests
```bash
python tests/test_preprocessing_filters.py
```

---

## License

This project is licensed under the **MIT License** — see [`LICENSE`](LICENSE) for details.
