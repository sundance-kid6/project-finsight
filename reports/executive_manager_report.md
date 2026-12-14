# Executive Presentation: Ingestion Pipeline & Exploratory Data Analysis
**Project FinSight — Phase 1 Accomplishments & Forensic Audit**  
**Author**: Data Science & NLP Engineering Team  
**Audience**: Stakeholders & Mergers & Acquisitions (M&A) Leadership  

---

## 🚀 Phase 1 Overview: What We Built (In Simple Terms)

For our first phase, **High-Throughput Stream Ingestion & Property Triage**, we successfully built the "front door" and "sorting room" of our automated risk-analysis engine. 

Before we can identify hidden corporate risk or "double-speak" (where companies use overly dense language to mask financial distress), we need a fast, stable way to get filings from regulators and clean them. Our new pipeline does exactly this:
1. **Lazy Loading (Streaming)**: Instead of downloading gigabytes of financial files onto our local machines—which would crash our systems or exhaust memory—we stream the documents sentence-by-sentence over the web. This is like watching a movie via Netflix streaming rather than downloading the entire 4K file first.
2. **Deterministic Filter**: As documents flow in, our pipeline automatically identifies and matches them to our target portfolio companies (e.g., Apple, Costco, Spirit Airlines, Carvana) using their 10-digit Central Index Keys (CIK).
3. **Sub-Millisecond Property Triage**: The pipeline isolates two critical sections of the annual reports: **Item 1A (Risk Factors)** and **Item 7 (Management's Discussion & Analysis / MD&A)**. It instantly sweeps these sections with pre-compiled search patterns (Regular Expressions) to pull key metadata and tag currency values and financial thresholds.

**Figure 1 — Ingestion Architecture: How a 10-K Filing Travels from the SEC to Our Database**

![FinSight Ingestion Pipeline Flow](figures/pipeline_flow.png)

---

## 📊 Ingestion & Triage Performance Metrics

We validated our ingestion script ([ingest.py](file:///C:/Users/maxyo/Georgia%20State%20University/project-finsight/ingest.py)) against the large historical dataset split:
*   **Total Filings Successfully Ingested**: **57 filings** representing:
    *   **Apple Inc. (AAPL)**: 25 filings
    *   **Costco Wholesale Corp (COST)**: 22 filings
    *   **Spirit Airlines, Inc. (SAVE)**: 10 filings
*   **Operational Efficiency**:
    *   **Triage Speed**: Averaged **5.3 milliseconds** per document section (MD&A and Risk Factors combined).
    *   **Peak Memory Footprint**: **726 MB** RSS memory usage, which is well below the container's **4 GB allocation ceiling** and the host's 16 GB ceiling.
    *   **Interim Output**: Consolidated into a compact 5.4 MB `.jsonl` file at [ingested_filings.jsonl](file:///C:/Users/maxyo/Georgia%20State%20University/project-finsight/data/interim/ingested_filings.jsonl).

---

## 🔍 Key Findings from the Exploratory Data Analysis (EDA)

Following ingestion, we ran our EDA tool ([eda_filings.py](file:///C:/Users/maxyo/Georgia%20State%20University/project-finsight/eda_filings.py)) to analyze the text structures of a 3-year baseline (2018–2020) for 4 key target companies (Apple, Costco, Spirit Airlines, and U.S. Steel), analyzing **11,491 sentences**.

### 1. Document Readability & Narrative Density
Our analysis reveals a major structural difference between the two filing sections:
*   **Item 1A (Risk Factors)**: Sentence length is notably longer and denser, averaging **29.82 words** per sentence, with a median of 26.0 words. This reflects heavy legal formatting.
*   **Item 7 (MD&A)**: Sentence length is slightly shorter, averaging **25.68 words** per sentence, with a median of 24.0 words.

### 2. ⚠️ The "Too-Short Trap" (Empty Nodes)
*   **Audit Result**: **250 sentences (2.18% of the dataset)** contain fewer than 5 words.
*   **The Issue**: These are visual artifacts like section headers (`"Item 7."`), navigation guidelines (`"See 'Item 7.'"`), or table labels.
*   **Downstream Impact**: In Week 3, if we load these short headers as nodes into our Knowledge Graph, they will create low-value, empty nodes that pollute our RAG embeddings. We will filter these out.

### 3. 🌫️ The "Too-Long Fog" (Obfuscation Detection)
*   **Audit Result**: **113 sentences (0.98%)** exceed 80 words; **49 sentences (0.43%)** exceed 100 words.
*   **The Issue**: This is where corporate "obfuscation" lives. Executives frequently merge multiple risk concepts or complex debt arrangements into single colossal sentences to make them harder for readers or algorithms to digest.
*   **Forensic Examples**:
    *   **Spirit Airlines (SAVE, 2020)**: Wrote a **258-word sentence** in Risk Factors, merging 6 distinct high-impact operational threats (lease obligations, pre-delivery deposits, financing issues, debt default risk, competitive disadvantages, and asset forfeitures) into a single block.
    *   **Costco Wholesale (COST, 2018)**: Wrote a **200-word sentence** in MD&A, blending warehouse count, sales percentages, membership fee increases, gross margin reductions, SG&A drops, and tax impacts into one sequence.
    *   **Apple Inc. (AAPL, 2020)**: Wrote a **127-word sentence** detailing 9 distinct gross margin volatility triggers.
*   **Downstream Impact**: These long sentences dilute vector embeddings because too many concepts are averaged together. In Week 3, we will split these sentences on bullet points (e.g. `•` or `(1)`) to preserve clean semantic chunks.

### 4. 🚨 Timeline Data Gap Discovered
*   **Spirit Airlines (SAVE) 2019 Filing**: Our audit flagged that this filing has a **missing Item 1A (Risk Factors) section** (character length: 0).
*   **Downstream Impact**: Our database loaders must handle this exception gracefully so that the ingestion process does not crash when linking chronological nodes.

---

## 📈 Visual Dashboard Design

We designed a unified data science dashboard to visualize these findings for presentation to the executive board. 

### Recommended Visualization Concepts:
1. **Histogram of Sentence Lengths**: Compares the distribution of word counts between Item 1A (Risk Factors) and Item 7 (MD&A), clearly marking the shaded regions for the **Too-Short Trap** (<5 words) and the **Too-Long Fog** (>80 words) to justify our preprocessing strategy.
2. **Data Coverage Heatmap**: Displays a grid of companies across years, with a bright warning badge highlighting the missing 2019 Item 1A section for Spirit Airlines (`SAVE`).

**Figure 2 — EDA Dashboard: Sentence Length Distribution & Filing Coverage Heatmap**

![FinSight EDA Dashboard](figures/finsight_eda_charts.jpg)

---

## 🛠️ Summary Action Items for M&A Stakeholders

1. **Adopt Splitting Rules**: Approve the preprocessing rule to split run-on sentences containing bullet points. This will shorten sentences and isolate distinct corporate risks.
2. **Filter Headers**: Approve the deletion of sub-5-word sentences that match header patterns to maintain a clean Knowledge Graph.
3. **Approve Timeline Alignment**: Standardize target portfolio reporting on the newer **2023–2025** data split (representing CVNA instead of U.S. Steel) to reflect the operational parameters of our Neo4j setup.
