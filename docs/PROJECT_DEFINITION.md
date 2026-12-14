Project FinSight: Formal System Scope and Project Definition  

Max Young  

Academic Term: Summer 2026 (June 8 – August 4)  

Domain I: Business Problem   

In financial economics, corporate entities facing operational distress frequently exploit a phenomenon known as Strategic Obfuscation, or the Management Obfuscation Hypothesis. When a firm’s internal performance or liquidity position deteriorates, executives rarely commit blatant financial forgery due to the severe regulatory penalties and criminal liabilities associated with securities fraud. Instead, they weaponize language to deliberately lower the readability of mandatory annual disclosures, banking on information overload and investor or analyst inattention to mask significant underlying risk factors. Because a standard corporate 10-K filing routinely exceeds 100,000 words of unstructured, highly dense legal text, human due diligence teams struggle to spot subtle changes in narrative reporting from one fiscal year to the next. This information asymmetry becomes exceptionally critical during liquidity-driven corporate acquisitions. Target companies starving for immediate cash runway have a massive incentive to execute a "window dressing" strategy —using hyper-complex, ambiguous prose to portray a narrative of high-margin strategic expansion rather than an impending bankruptcy. If the acquiring firm’s Mergers & Acquisitions (M&A) due diligence team fails to penetrate this linguistic camouflage, they risk overvaluing the asset, leading to severe post-integration corporate write-downs and stock price crashes.  

Domain II: Analytics Problem   

Project FinSight is a state-enforced, automated, Graph-RAG forensic analysis engine designed to evaluate qualitative corporate transparency. It acts as an automated forensic financial analyst. This system addresses the business challenge of tactical disclosure by converting the subjective evaluation of corporate reporting into a quantitative, automated text analytics solution. The primary user personas for this system are M&A Due Diligence Teams and Corporate Compliance Officers who must evaluate the structural integrity and risk profile of target companies before deploying capital. The key use cases of FinSight include:  

Subjective Extraction: Isolating highly subjective narrative sections of financial filings and extracting core entity relationships.  

Sentiment Quantification: Computing the exact mathematical drift in executive sentiment over a time-series horizon.  

Obfuscation Detection: Flagging statistically significant drops in structural document readability that indicate intentional risk hoarding.  

Hybrid Retrieval Optimization: Implementing a multi-layered, hybrid lexical and semantic search pipeline to ensure high-fidelity context retrieval. By utilizing Reciprocal Rank Fusion (RRF) to blend exact string matching—such as precise regulatory code numbers or compliance identifiers via BM25—with high-dimensional dense vector embeddings that capture deep conceptual meanings, the framework significantly minimizes context fragmentation. This hybrid retrieval capability serves as the foundational data dispenser for the primary Retrieval-Augmented Generation (RAG) architecture, guaranteeing that the automated downstream agents receive mathematically optimized ground truth text chunks.   

By framing this as an automated graph-based information retrieval and multi-agent validation problem, the system eliminates human cognitive fatigue and establishes an algorithmic baseline to verify if a target company is disclosing its actual risk parameters transparently.   

Domain III: Data  

The data architecture for Project FinSight is designed around a bounded, high-impact case-study portfolio to ensure deep analytical validation without data engineering bloat. The primary core datasets consist of mandatory annual 10-K disclosures, supplemented by quarterly 10-Q reports and unstructured corporate earnings call transcripts.   

Data Sourcing  

The text corpora for Project FinSight are sourced directly from standardized, pre-tokenized financial report data repositories hosted on the Hugging Face Hub, specifically utilizing the khaihernlow/financial-reports-sec and TeraflopAI/SEC-EDGAR historical archives. By leveraging these curated upstream data repositories, the solution eliminates the systemic instability, parsing errors, and scraping latencies associated with raw SEC EDGAR web requests. For each target corporation, the data layer ingests immutable, multi-megabyte JSON-wrapped documents containing strict document metadata keys (accessionNumber, filingDate, formType). The data footprint isolates text streams explicitly corresponding to Item 1A (Risk Factors) and Item 7 (Management’s Discussion and Analysis / MD&A), tracking explicit text metadata attributes including document character lengths and vocabulary token distributions before any structural transformations are initiated by the downstream preprocessing layer.   

Comparative Portfolio Setup (Mitigating Survivorship Bias)  

To rigorously evaluate the system's performance, establish statistically significant relationships, and eliminate survivorship bias, the project portfolio has been expanded from current index members to encompass the entire historical S&P 500 membership from 2012 to 2021. By sourcing index constituents from `data/sp500_hist_cik.csv` (including companies that entered, exited, or were delisted from the index during this decade), the dataset represents a realistic, unbiased economic cycle.

Current Data Ingestion & Scoring Status:
- **Historical Ingestion**: Successfully filtered the index history to **684 unique CIKs** overlapping the 2012–2021 window, resulting in the ingestion of **426 unique companies** and **3,988 total 10-K filings** directly from the Hugging Face SEC repository.
- **Advanced Preprocessing & Deduplication**: Text streams were processed through a three-stage cleaning pipeline—filtering section header articles, splitting list enumerations (including semicolon-delimited colon lists), enforcing a hard 150-word text-level chunk guard, and deduplicating at the `(filing_date, form)` level. This produced `data/interim/sp500_filings_2012_2021_include_dropouts.jsonl`.
- **Expansion of Sentiment Scoring**: Completed full-scale batch scoring utilizing AMD Radeon Pro W6400 GPU acceleration via `torch-directml` for all eligible candidate firms. This merged the 93 base pilot companies and 341 additional companies (including dropouts) into a unified master dataset of **434 unique companies** mapped across all 7 sentiment aggregation strategies (A–G) and standard token/chunk metrics.
- **Filing Date Alignment for Regressions**: Standard SEC EDGAR filing dates (in `YYYY-MM-DD` format) were mapped using report dates and appended directly after the `year` column. This guarantees 100% data coverage for event windows (e.g. $[t-1, t+1]$) in the downstream Cumulative Abnormal Returns (CAR) regression model.
- **Ontology & Graph Verification**: Schema validation tests and test graph loading (via `load_graph.py` with `--auto-select-dropout` on `HESS CORP / HES`) verify that chunk-level node properties and chronological section-evolution edges load correctly under Neo4j memory limits.

Conceptual Graph Schema  

The underlying data structure is modeled as a hierarchical Knowledge Graph (KG) built inside a graph database. The conceptual schema dictates that a base (:COMPANY) node contains structural attributes (Ticker, CIK, Industry Sector) and connects via a directed relationship to annual (:FILING) nodes. These filing nodes branch into specific (:SECTION) nodes representing Item 1A and Item 7. Textual data within these sections is broken down into semantic chunk nodes, which are explicitly connected to extracted (:ENTITY) nodes (e.g., specific subsidiaries, financial liabilities, or external regulatory challenges) and assigned specialized (:SENTIMENT) property logs. Consecutive fiscal years are linked sequentially using directional time-series edges:  

(:Section {item: "7", year: 2024}) -[:EVOLVED_TO {cosine_distance: Δ}]-> (:Section {item: "7", year: 2025})   

This graph configuration allows the engine to trace semantic trajectories over a continuous corporate timeline.  

Domain IV: Methodology (Approach)   

To execute Project FinSight within the local hardware constraints of a 16 GB RAM local machine, the system decouples heavy algorithmic inference from local memory storage.  

The Core Technology Stack  

Development Environment: Python 3.11+ running within Visual Studio Code (VSCode), with version control managed via Git.  

Database Infrastructure: A local instance of Neo4j Community Server deployed inside a Docker container on localhost. The database is configured with hard memory execution caps (dbms.memory.heap.max_size=2g, pagecache_size=1g) to guarantee that graph processing never starves local data parsing operations.  

Compute & Model Inference: Local CPU bottlenecks are completely bypassed by offloading language tasks to the Institute for Insight GPU cluster server. All heavy embeddings, linguistic reasoning, and prompt synthesis are performed via secure, remote asynchronous API calls to the cluster’s hosted Ollama model ecosystem.  

Natural Language Processing (NLP): Natural language parsing, tokenization, and initial Named Entity Recognition (NER) are managed via the open-source spaCy library. High-fidelity financial sentiment scoring utilizes FinBERT (a bidirectional transformer architecture fine-tuned specifically on corporate news and financial phrase banks) served directly via the remote cluster.  

Agentic Orchestration: LangGraph is implemented as the core stateful orchestration engine to manage asynchronous, multi-agent cooperative routing loops.  

Domain V: Analytics/Model Development  

The technical pipeline of Project FinSight progresses through four distinct analytical stages:  

[Raw SEC Data] ──> [FinBERT Sentiment Logging] ──> [Graph Embeddings & Cosine Distance] ──> [LangGraph Agentic Reconciler]  

  

1. Data Stream Ingestion, Schema Normalization, and Regex Property Triage  

Rather than parsing unformatted layout documents, Project FinSight streams clean text elements sequentially from the pre-processed khaihernlow/financial-reports-sec Hugging Face repository layer. Since the text blocks for Item 1A and Item 7 arrive pre-extracted and clean of visual markup noise, the system maps the raw string lists directly into schema-compliant Python primitives. The ingestion module instantiates high-speed Regular Expressions (re) over the cleaned text arrays to perform targeted pattern matching. This loop dynamically extracts precise regulatory identifiers such as central index keys (CIK metrics) and filing timelines:  

CIK Pattern Extraction: \b[0-9]{10}\b

Simultaneously, specific token regex boundaries are compiled to pull key financial metrics—such as contractual dollar amounts and currency values—populating the node attributes inside the data layer. This approach ensures that 100% of your preprocessing tier executes local, sub-millisecond string mapping at zero API cost, ensuring clean entity arrays before graph indexing or transformer model transformations are initiated.  

2. Domain-Adapted Sentiment Classification  

Text chunks are routed to the GPU cluster's FinBERT instance. FinBERT evaluates the specific context of corporate polysemy, ensuring that standard accounting nouns like "liability" or industry commodities like "crude" are classified as neutral structural elements rather than false negative emotional signals. The resulting probabilistic sentiment weights are logged directly into the graph nodes.  

### Quantitative Baseline: Sentiment-to-Stock Price Linear Regression

To validate the predictive power of FinBERT sentiment scores against actual market reactions, we established a quantitative econometric baseline using a sample of 3,729 complete entity-year observations from S&P 500 constituents (2012–2021). 

#### 1. Econometric Methodology
Rather than naive OLS models, the baseline implements two standard asset-pricing frameworks:
*   **Fama-MacBeth Regressions:** Runs cross-sectional regressions for each year and averages the coefficients, using Newey-West standard errors to adjust for temporal autocorrelation.
*   **PanelOLS (Entity & Time Fixed Effects):** Controls for unobserved time-invariant firm characteristics (Entity FE) and macroeconomic shocks (Time FE). The F-test for poolability strongly rejects the null ($p = 0.0000$), indicating that fixed effects are strictly necessary.

#### 2. Temporal Alignment & Regression Results
The dependent variables are Cumulative Abnormal Returns (CAR) benchmarked against value-weighted and equal-weighted S&P 500 market returns over specific post-filing horizons: short-term (`car3d`, `car30d`) and long-term (`car1y`). The independent variable of interest is the Net Label Proportion ($E\_net\_prop$) calculated separately for Item 1A and Item 7.

The production regressions yielded the following results (standard errors in parentheses):

| Independent Variable | Dep. Var: Value-Weighted CAR (`car1y`) | Dep. Var: Equal-Weighted CAR (`car1y_ew`) |
| :--- | :---: | :---: |
| **Item 1A Sentiment** ($1a\_E\_net\_prop$) | **0.1463\*** <br> *(0.0598)* | **0.1706\*\*** <br> *(0.0643)* |
| **Item 7 Sentiment** ($7\_E\_net\_prop$) | 0.0229 <br> *(0.0498)* | 0.0493 <br> *(0.0486)* |
| *Entity & Time Fixed Effects* | *Yes* | *Yes* |
| *Observations (N)* | *3,729* | *3,729* |

*\* Significant at 5% level ($p < 0.05$); \*\* Significant at 1% level ($p < 0.01$).*

#### 3. Key Findings & Economic Interpretation
*   **Short-Term Indifference (Market Efficiency):** Across all models, neither Item 1A nor Item 7 sentiment has a statistically significant relationship with 3-day or 30-day CAR (all p-values $> 0.10$). This is consistent with semi-strong form market efficiency: complex 10-K text is too dense for immediate pricing by the market.
*   **Long-Term Item 1A Alpha Signal (The Slow Burn):** Item 1A (Risk Factors) sentiment has a statistically significant, positive effect on 1-year abnormal returns ($p = 0.0144$ for value-weighted, $p = 0.0081$ for equal-weighted). A cleaner risk disclosure profile (higher $E\_net\_prop$) predicts a **14.6% to 17.1%** abnormal return outperformance over the subsequent year. Real risks take a full year of operations to materialize, causing a long-term post-filing price drift.
*   **Item 7 Cheap Talk:** Item 7 (MD&A) sentiment has no significant predictive power over 1-year returns ($p > 0.30$). MD&A disclosures are highly curated, PR-driven, and often duplicate pre-filing earnings call disclosures, making them "cheap talk" that is either pre-priced or discounted by the market.
*   **Asset Pricing Controls:** The controls behave in line with established financial theory: Firm Size (`log_at`) is strongly negative ($p = 0.0000$, capturing the size premium), and Leverage is strongly positive ($p = 0.0000$, capturing the distress/leverage risk premium).

3. Named Entity Recognition, Graph Indexing, and Semantic Drift Quantification   

Once the raw text fields are isolated and normalized via the frontline preprocessing layer, they are passed to a local, CPU-friendly spaCy Named Entity Recognition (NER) pipeline to extract foundational nodes for the time-series knowledge graph. The deterministic spaCy model scans paragraph blocks sequentially, explicitly isolating and tagging entities into concrete categories: identifying corporations as Organizations (ORG) and filing periods or fiscal quarters as Dates (DATE). These extracted entities are immediately mapped into the local Neo4j Docker container as unique vertices, forming a structured semantic memory layer that functions as an invariant hallucination lie detector for the system by cross-referencing multi-agent outputs against verifiable entity logs.   

Simultaneously, to programmatically expose tactical corporate obfuscation, these parsed text blocks are vectorized into high-dimensional coordinate points to mathematically calculate the year-over-year textual drift of identical disclosure items across consecutive filings. Given vector A (the baseline filing year section) and B (the subsequent year comparison section), the automation layer calculates the exact linguistic divergence utilizing spatial coordinate equations:   

Cosine Similarity = A * B / (||A|| * ||B||)  

Semantic Dissimilarity (Cosine Distance) = 1 - Cosine Similarity  

A statistically significant spike in the Semantic Dissimilarity score indicates that management has altered its prose structure to introduce corporate double-speak, dynamically flagging the specific filing node for a stateful multi-agent forensic audit.   

4. Stateful Multi-Agent Orchestration & "Double-Speak" Detection Loops  

The user's analytical query is processed by a deterministic LangGraph network utilizing a centralized, thread-safe State memory object. The system initiates a specialized Linguistic Critic Agent tasked explicitly with exposing executive "Double-Speak". Corporate "double-speak"—the practice of using highly sanitised, ambiguous, and long-winded prose to portray a narrative of operational expansion while deliberately masking an impending liquidity crisis—is flagged by analyzing structural variances. The agent calculates year-over-year text density shifts and context mismatches between the sanitized annual disclosures and public investor communication channel layers, such as unscripted corporate earnings call transcripts.   

The Sentiment Auditor Agent measures qualitative narrative tone via FinBERT logs.  

The Quantitative Extractor Agent writes direct Cypher queries to pull raw, audited balance sheet metrics (such as the debt-to-equity leverage ratio and current liquidity runway) from Neo4j.  

4.1 Multi-Agent State Orchestration Engine Topology  

To handle the non-linear, cross-examination loops required to expose hidden corporate risk, the processing workflow is structured as a stateful computational graph:  

┌───────────────────────────────────────────────────────────────────────────┐
│                          LANGGRAPH STATE OBJECT                           │
│  { company_ticker: "CVNA", sentiment_scores: [], cypher_results: {} }     │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      │
            ┌─────────────────────────┼─────────────────────────┐
            ▼                         ▼                         ▼
 ┌────────────────────┐    ┌────────────────────┐    ┌────────────────────┐
 │ Sentiment Auditor  │    │  Quant Extractor   │    │  Linguistic Critic │
 │ (FinBERT Tone Logs)│    │ (Neo4j Cypher Data)│    │ ("Double-Speak" MD)│
 └──────────┬─────────┘    └──────────┬─────────┘    └──────────┬─────────┘
            │                         │                         │
            └─────────────────────────┼─────────────────────────┘
                                      │ Append Findings
                                      ▼
┌───────────────────────────────────────────────────────────────────────────┐
│                         CRITIC-RECONCILER NODE                            │
│           Evaluates context for logical contradictions...               │
└─────────────────────────────────────┬─────────────────────────────────────┘
                                      │
                  [Contradiction Detected? Loop Back]
                                      ▼
                        (Conditional Routing Edge)


4.2 Framework Selection Rationale  

To realize this advanced computational layout, selecting the appropriate orchestration framework is a critical structural decision, as alternative platforms like traditional linear chains (LangChain/LCEL), conversation-centric multi-agent systems (Microsoft AutoGen), and role-play execution suites (CrewAI) exhibit severe limitations when handling non-deterministic financial forensic tasks. Project FinSight strictly implements LangGraph due to three core architectural parameters that enforce production-grade determinism over open-ended automation. First, LangGraph relies on explicit state preservation via a centralized, schema-enforced dictionary memory object rather than AutoGen’s unformatted conversational threads, which eliminates token accumulation overhead and context fragmentation on the Institute for Insight GPU cluster. Second, the system establishes deterministic graph topologies over CrewAI’s black-box autonomy; by hardcoding explicit nodes and conditional routing edges, the automation layer guarantees reproducible execution paths where the final synthesis layer is mathematically barred from rendering unless the quantitative extractor has updated the shared state. Finally, while standard linear pipelines are structurally constrained by static Directed Acyclic Graph (DAG) constraints, LangGraph provides native support for multi-agent cyclic loops, enabling a continuous Critic-Reconciler loop that forces parallel nodes to iteratively re-query and cross-examine text anomalies until executive "double-speak" is systematically exposed and scripturally reconciled.   

5. Agentic Telemetry & Trace Logging Backend  

To enable robust behavioral tracking and conversion funnel analysis, the LangGraph multi-agent orchestration layer is instrumented with an automated execution tracing engine.  

Every user prompt initiates an execution trace that captures a timestamped, structured sequence of state events, tool executions, and state transformations. These logs are modeled as business event data:   

Agent Trigger --> Reasoning Step --> Graph/Tool Call --> Memory Access --> State Mutator   

Rather than discarding runtime telemetry or dumping it into unparsed flat files, these execution paths are captured natively in JSON format to be structured directly into transition matrices for downstream bottleneck analysis.  

  

Domain VI: Deployment  

To maintain professional software design standards, Project FinSight enforces a strict "Backbone-First" decoupled architecture. All text-processing logic, graph database drivers, and agent routing state loops are written as standard, pure Python functions completely isolated from any user interface dependencies. No framework-specific commands are hardcoded into the data pipeline.  

For the initial system demonstration, the interface layer is deployed using Streamlit. Streamlit’s continuous top-to-bottom runtime loop reads input queries, taps the core Python backend, updates the UI components over a secure WebSocket connection, and tracks multi-agent handoffs using a persistent global session state.  

However, because the core backend code is entirely modular and yields standardized JSON payloads, this deployment strategy preserves complete architectural flexibility. If the core validation phases are completed ahead of schedule, the system can seamlessly transition to a production-grade enterprise stack by wrapping the Python functions into asynchronous FastAPI endpoints and serving them to a completely custom, pixel-perfect dashboard built in React.  

Domain VII: Analytics Solution Lifecycle Management  

A critical differentiator of this graduate-level research project is its rigorous, dual-layer system evaluation suite designed to completely avoid subjective validation. Because an agentic system involves multi-step sequential loops, parallel routing paths, and autonomous tool usage, evaluating the platform requires checking both text generation quality and state-machine behavioral efficiency. FinSight implements an empirical benchmarking engine categorized into two diagnostic evaluation layers.  

Layer 1: Information Retrieval & Generation Quality (RAGAS Framework)  

To mathematically score the accuracy of our GraphRAG execution pipeline and eliminate model hallucinations, the final text outputs are programmatically audited using the industry-standard RAGAS (Retrieval Augmented Generation Assessment) evaluation framework. The system's performance is benchmarked across three core algebraic parameters:  

Faithfulness: Measuring if the final generated compliance report is strictly derived from the extracted Neo4j graph context, preventing the synthesis model from inventing extra-legal assumptions or introducing out-of-context background data.  

Answer Relevance: Evaluating if the multi-agent routing layer successfully addressed the core constraints and underlying intent of the user's initial risk query without delivering shallow or generic boilerplate responses.  

Context Recall: Verifying if the Quantitative Extractor and Sentiment Auditor sub-agents successfully scraped and surfaced all historical document chunks from the graph database required to expose a target firm's obfuscated text patterns.  

Layer 2: Workflow Optimization via Behavioral Funnel Analytics  

Moving past localized text-matching layers, the platform applies classical e-commerce clickstream analytics to the internal trace telemetry captured from the LangGraph orchestration engine. By modeling sub-agent nodes and tool handoffs as a progression sequence, the architecture is evaluated as an operational Conversion Funnel:  

User Query (Visit) --> State Routing (Browse) --> Graph Traversals (Cart Add) --> Report Synthesis (Purchase)  

System logs are transformed into state transition matrices to perform two advanced diagnostic routines:  

Conversion Funnel Analysis: Tracking the step-by-step drop-out rates across parallel routing channels to monitor the automated Task Completion Rate (TCR). This exposes fragile loops or tool exceptions where queries prematurely fail before generating an output.  

Task Path Analysis: Compiling runtime execution traces into visual Sankey Diagrams to audit agent behavior. This analysis calculates the Mean Steps-to-Completion (MSC) and path diversity index, pinpointing exactly where the multi-agent orchestration layer suffers from redundant hops, logical backtracking, or infinite execution deadlocks.  

All system latency metrics, query drop-out frequencies, RAGAS matrix scores, and funnel bottleneck reports will be compiled into a structured, reproducible Benchmarking Report to mathematically demonstrate the industrial stability and engineering reliability of the finalized architecture.  

 