"""
Project FinSight — Sentiment EDA Pipeline
==========================================
Expert-level exploratory data analysis of FinBERT sentiment scores across
15-20 S&P 500 companies' 10-K filings (Item 1A & Item 7), designed to inform
the optimal aggregation strategy for the downstream linear regression analysis
linking sentiment to stock Cumulative Abnormal Returns (CAR).

WHAT THIS SCRIPT ANSWERS:
  1. How many chunks does each filing section produce? Is there variance?
  2. Are sentiment score distributions unimodal, bimodal, or skewed?
  3. Does simple mean-averaging collapse meaningful signal?
  4. Which aggregation metric carries the most discriminating power?
  5. Is Item 1A informationally different from Item 7?
  6. Does sentiment vary meaningfully across years (time series structure)?

USAGE (run inside Docker where transformers/FinBERT are available):
  docker compose exec -T app python eda_sentiment.py [--n-companies 20] [--output-dir data/eda]

OUTPUTS:
  data/eda/sentiment_chunks_raw.parquet   — full chunk-level scored records
  data/eda/sentiment_agg.parquet         — company/year/section aggregations
  data/eda/eda_report.json              — machine-readable summary statistics
  data/eda/figures/                      — all publication-quality charts
"""

import os
import re
import json
import random
import logging
import argparse
import warnings
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend safe for Docker
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats
from scipy.stats import shapiro, kruskal, mannwhitneyu

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("finsight.eda")

# ── Visual Style ──────────────────────────────────────────────────────────────
PALETTE = {
    "item_1a":     "#E63946",   # Red  — risk/danger signal
    "item_7":      "#457B9D",   # Blue — management narrative
    "positive":    "#2DC653",   # Green
    "negative":    "#E63946",   # Red
    "neutral":     "#A8DADC",   # Teal
    "background":  "#1D1E2C",   # Dark background
    "grid":        "#2E2F45",
    "text":        "#EAEAEA",
}

sns.set_theme(
    style="darkgrid",
    rc={
        "figure.facecolor":  PALETTE["background"],
        "axes.facecolor":    PALETTE["background"],
        "axes.edgecolor":    PALETTE["grid"],
        "axes.labelcolor":   PALETTE["text"],
        "xtick.color":       PALETTE["text"],
        "ytick.color":       PALETTE["text"],
        "grid.color":        PALETTE["grid"],
        "text.color":        PALETTE["text"],
        "legend.facecolor":  "#2E2F45",
        "legend.edgecolor":  PALETTE["grid"],
        "font.family":       "DejaVu Sans",
    }
)

# ── Chunking Constants (mirrors preprocess_ingested_filings.py) ───────────────
MAX_CHUNK_WORDS: int = 150
MIN_CHUNK_WORDS: int = 8    # drop near-empty fragments
SENTENCE_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z\(\"])')
HEADER_PATTERNS = [
    re.compile(r'^ITEM\s+\d+[A-Z]?\.?$', re.IGNORECASE),
    re.compile(r'^See\s+[""]?Item\s+\d+[A-Z]?\.?[""]?$', re.IGNORECASE),
    re.compile(r'^(ITEM\s+\d+[A-Z]?\.\s*[A-Z][A-Za-z\s]+|See\s+Item\s+\d+[A-Z]?\.?\s*$)', re.IGNORECASE),
]

# ── Data Config ───────────────────────────────────────────────────────────────
JSONL_PATH = Path("data/interim/sp500_filings_2012_2021_deduped.jsonl")
FALLBACK_PATH = Path("data/interim/sp500_filings_deduped.jsonl")
OUTPUT_DIR = Path("data/eda")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Chunking Engine
# ══════════════════════════════════════════════════════════════════════════════

def _is_header(sentence: str) -> bool:
    """True if the sentence matches a known section-header pattern."""
    s = sentence.strip()
    return any(p.match(s) for p in HEADER_PATTERNS)


def _split_into_chunks(text: str) -> List[str]:
    """
    Deterministic sentence-boundary chunker matching preprocess_ingested_filings.py logic.
    Steps:
      1. Split on sentence boundaries (period + space + capital)
      2. Drop known header sentences
      3. Greedily pack sentences into chunks ≤ MAX_CHUNK_WORDS words
      4. Drop trivially short output chunks (< MIN_CHUNK_WORDS)
    """
    sentences = SENTENCE_BOUNDARY.split(text)
    # Drop headers
    sentences = [s.strip() for s in sentences if s.strip() and not _is_header(s.strip())]

    chunks: List[str] = []
    current: List[str] = []
    current_words = 0

    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue

        # If a single sentence already exceeds the ceiling, hard-split it
        if len(words) > MAX_CHUNK_WORDS:
            if current:
                chunks.append(" ".join(current))
                current, current_words = [], 0
            for i in range(0, len(words), MAX_CHUNK_WORDS):
                sub = " ".join(words[i: i + MAX_CHUNK_WORDS])
                if len(sub.split()) >= MIN_CHUNK_WORDS:
                    chunks.append(sub)
            continue

        if current_words + len(words) > MAX_CHUNK_WORDS:
            if current:
                chunks.append(" ".join(current))
            current = words
            current_words = len(words)
        else:
            current.extend(words)
            current_words += len(words)

    if current and current_words >= MIN_CHUNK_WORDS:
        chunks.append(" ".join(current))

    return [c for c in chunks if len(c.split()) >= MIN_CHUNK_WORDS]


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — FinBERT Scoring Engine
# ══════════════════════════════════════════════════════════════════════════════

def load_finbert():
    """Load FinBERT pipeline with truncation enabled for chunks > 512 tokens."""
    try:
        from transformers import pipeline as hf_pipeline, AutoTokenizer, AutoModelForSequenceClassification
        import torch
        log.info("Loading FinBERT model (ProsusAI/finbert)...")
        tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
        model     = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
        device    = 0 if torch.cuda.is_available() else -1
        device_name = "GPU" if device == 0 else "CPU"
        log.info(f"FinBERT running on {device_name}")
        scorer = hf_pipeline(
            "text-classification",
            model=model,
            tokenizer=tokenizer,
            device=device,
            truncation=True,
            max_length=512,
            top_k=None,        # return all three class probabilities
        )
        return scorer
    except ImportError:
        log.error("transformers not installed. Run inside Docker: docker compose exec -T app python eda_sentiment.py")
        raise


def score_chunks(scorer, chunks: List[str], batch_size: int = 32) -> List[Dict]:
    """
    Score a list of text chunks with FinBERT.
    Returns a list of dicts: {text, word_count, positive, negative, neutral, net_sentiment}
    """
    results = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i: i + batch_size]
        raw = scorer(batch)
        for chunk_text, preds in zip(batch, raw):
            scores = {p["label"].lower(): p["score"] for p in preds}
            word_count = len(chunk_text.split())
            results.append({
                "text":          chunk_text,
                "word_count":    word_count,
                "positive":      scores.get("positive", 0.0),
                "negative":      scores.get("negative", 0.0),
                "neutral":       scores.get("neutral",  0.0),
                "dominant_label": max(scores, key=scores.get),
                # Signed net sentiment: positive signal minus negative signal
                "net_sentiment": scores.get("positive", 0.0) - scores.get("negative", 0.0),
            })
    return results


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Data Loading & Sampling
# ══════════════════════════════════════════════════════════════════════════════

def load_sample_companies(n: int = 20, seed: int = 42) -> List[Dict]:
    """
    Load n companies from the JSONL with stratified sector sampling to ensure
    the EDA sample represents the S&P 500's industry diversity, not just the
    first N alphabetically.
    """
    data_path = JSONL_PATH if JSONL_PATH.exists() else FALLBACK_PATH
    log.info(f"Scanning {data_path} for company selection...")

    # --- Pass 1: collect a lightweight company manifest (no text) ---
    manifest = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            # Only include companies with at least 3 filings (sufficient time series)
            n_filings = len(rec.get("filings", []))
            if n_filings < 3:
                continue
            manifest.append({
                "cik":      rec["cik"],
                "name":     rec["name"],
                "tickers":  rec.get("tickers", []),
                "sic":      rec.get("sic", "0000"),
                "n_filings": n_filings,
                "line_idx": len(manifest),
            })

    log.info(f"  {len(manifest)} eligible companies found (≥3 filings)")

    # --- Stratified sampling by SIC sector prefix ---
    # SIC 2-digit prefix groups companies into ~11 broad sectors
    def sic_sector(sic: str) -> str:
        try:
            code = int(sic[:2])
        except (ValueError, TypeError):
            return "Unknown"
        if   code < 10:  return "Agriculture"
        elif code < 15:  return "Mining"
        elif code < 18:  return "Construction"
        elif code < 40:  return "Manufacturing"
        elif code < 50:  return "Transport/Utilities"
        elif code < 60:  return "Wholesale/Retail"
        elif code < 70:  return "Finance/Insurance"
        elif code < 80:  return "Services"
        elif code < 90:  return "Health"
        else:            return "Public Admin"

    df = pd.DataFrame(manifest)
    df["sector"] = df["sic"].apply(sic_sector)

    random.seed(seed)
    np.random.seed(seed)

    # Sample proportionally across sectors
    selected = []
    sector_counts = df["sector"].value_counts()
    for sector, count in sector_counts.items():
        frac    = count / len(df)
        n_from  = max(1, round(frac * n))
        rows    = df[df["sector"] == sector].sample(min(n_from, count), random_state=seed)
        selected.append(rows)

    selected_df = pd.concat(selected).sample(frac=1, random_state=seed).head(n)
    selected_ciks = set(selected_df["cik"].tolist())
    log.info(f"  Selected {len(selected_ciks)} companies across {selected_df['sector'].nunique()} sectors")
    for sector in selected_df["sector"].unique():
        names = selected_df[selected_df["sector"] == sector]["name"].tolist()
        log.info(f"    {sector}: {', '.join(names)}")

    # --- Pass 2: load full records for selected CIKs ---
    records = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["cik"] in selected_ciks:
                records.append(rec)
                if len(records) == len(selected_ciks):
                    break

    log.info(f"  Loaded {len(records)} full company records")
    return records


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — Build Chunk-Level DataFrame
# ══════════════════════════════════════════════════════════════════════════════

def build_chunk_records(records: List[Dict], scorer) -> pd.DataFrame:
    """
    For each company × filing × section (1A, 7):
      1. Run the chunking engine on the raw text
      2. Score all chunks with FinBERT
      3. Return a flat DataFrame of all scored chunks
    """
    rows = []
    total_filings = sum(len(r["filings"]) for r in records)
    processed = 0

    for rec in records:
        cik    = rec["cik"]
        name   = rec["name"]
        ticker = rec["tickers"][0] if rec["tickers"] else "N/A"
        sic    = rec.get("sic", "0000")

        for filing in rec["filings"]:
            filing_date = filing.get("filing_date", "")
            report_date = filing.get("report_date", "")
            try:
                year = int(filing_date[:4])
            except (ValueError, TypeError):
                year = None

            for section_key, section_label in [("item_1a", "Item 1A"), ("item_7", "Item 7")]:
                section = filing.get(section_key, {})
                if not section:
                    continue
                text = section.get("text", "")
                if not text or len(text.strip()) < 100:
                    continue

                # Chunking
                chunks = _split_into_chunks(text)
                if not chunks:
                    continue

                # Scoring
                scored = score_chunks(scorer, chunks)

                # Build rows
                for chunk_idx, chunk_data in enumerate(scored):
                    rows.append({
                        "cik":           cik,
                        "ticker":        ticker,
                        "name":          name,
                        "sic":           sic,
                        "filing_date":   filing_date,
                        "report_date":   report_date,
                        "year":          year,
                        "section":       section_label,
                        "chunk_idx":     chunk_idx,
                        "chunk_total":   len(chunks),
                        "word_count":    chunk_data["word_count"],
                        "positive":      chunk_data["positive"],
                        "negative":      chunk_data["negative"],
                        "neutral":       chunk_data["neutral"],
                        "net_sentiment": chunk_data["net_sentiment"],
                        "dominant_label": chunk_data["dominant_label"],
                        "token_count":   section.get("token_count", 0),
                    })

            processed += 1
            if processed % 5 == 0:
                log.info(f"  Scored {processed}/{total_filings} filings...")

    df = pd.DataFrame(rows)
    log.info(f"Chunk DataFrame: {len(df):,} rows across {df['cik'].nunique()} companies")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Aggregation Engine (all strategies)
# ══════════════════════════════════════════════════════════════════════════════

def build_aggregations(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all candidate aggregation strategies per (company, year, section):

    Strategy A — Simple mean of net_sentiment
    Strategy B — Length-weighted mean of net_sentiment (weights by word count)
    Strategy C — Proportion of negative-dominant chunks
    Strategy D — Proportion of positive-dominant chunks
    Strategy E — Net proportion (D - C) — signed scalar
    Strategy F — Negative probability mass: sum(negative * word_count) / sum(word_count)
                 (weighted negative score)

    These will be compared in the EDA to find which carries the most
    cross-company discriminating power (highest IQR, lowest within-company CV).
    """
    results = []

    for (cik, year, section), grp in df.groupby(["cik", "year", "section"]):
        if len(grp) == 0:
            continue

        weights = grp["word_count"].values
        total_words = weights.sum()

        # Strategy A — Simple mean
        mean_net = grp["net_sentiment"].mean()

        # Strategy B — Length-weighted mean net sentiment
        wt_net = (grp["net_sentiment"] * weights).sum() / total_words if total_words > 0 else np.nan

        # Strategy C — Proportion negative chunks
        prop_neg = (grp["dominant_label"] == "negative").mean()

        # Strategy D — Proportion positive chunks
        prop_pos = (grp["dominant_label"] == "positive").mean()

        # Strategy E — Net proportion
        net_prop = prop_pos - prop_neg

        # Strategy F — Weighted negative probability mass
        wt_neg_prob = (grp["negative"] * weights).sum() / total_words if total_words > 0 else np.nan

        # Strategy G — YoY delta (computed later after pivot)
        results.append({
            "cik":        cik,
            "ticker":     grp["ticker"].iloc[0],
            "name":       grp["name"].iloc[0],
            "year":       year,
            "section":    section,
            "n_chunks":   len(grp),
            "total_words": int(total_words),
            # Aggregation strategies
            "A_mean_net":       mean_net,
            "B_wt_net":         wt_net,
            "C_prop_neg":       prop_neg,
            "D_prop_pos":       prop_pos,
            "E_net_prop":       net_prop,
            "F_wt_neg_prob":    wt_neg_prob,
            # Raw score means for reference
            "mean_positive":    grp["positive"].mean(),
            "mean_negative":    grp["negative"].mean(),
            "mean_neutral":     grp["neutral"].mean(),
            "std_net":          grp["net_sentiment"].std(),
            "skew_net":         float(stats.skew(grp["net_sentiment"].values)),
            "kurt_net":         float(stats.kurtosis(grp["net_sentiment"].values)),
        })

    agg = pd.DataFrame(results)

    # Strategy G — Year-over-year delta in weighted net sentiment
    agg = agg.sort_values(["cik", "section", "year"])
    agg["G_yoy_delta_net"] = agg.groupby(["cik", "section"])["B_wt_net"].diff()

    return agg


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Statistical Tests
# ══════════════════════════════════════════════════════════════════════════════

def run_statistical_tests(df: pd.DataFrame, agg: pd.DataFrame) -> Dict:
    """
    Run rigorous statistical tests to quantify the EDA findings:

    Test 1 — Shapiro-Wilk normality test on chunk-level net_sentiment
              (determines if parametric tests are valid)
    Test 2 — Mann-Whitney U: Item 1A net_sentiment vs Item 7 net_sentiment
              (is risk section meaningfully different from MD&A?)
    Test 3 — Kruskal-Wallis across companies on prop_neg in Item 1A
              (is there real between-company signal in negative proportion?)
    Test 4 — Spearman correlation between n_chunks and aggregation variance
              (does filing length bias the simple mean?)
    Test 5 — Coefficient of Variation comparison across aggregation strategies
              (which strategy has the best signal-to-noise?)
    """
    report = {}

    # Test 1 — Normality of chunk-level net_sentiment
    sample = df["net_sentiment"].dropna().sample(min(5000, len(df)), random_state=42)
    stat, p = shapiro(sample[:5000])   # Shapiro only valid up to 5000
    report["normality_shapiro"] = {
        "statistic": round(float(stat), 4),
        "p_value":   round(float(p), 6),
        "normal":    bool(p > 0.05),
        "interpretation": (
            "Scores are approximately normal — parametric tests valid."
            if p > 0.05 else
            "Scores are NON-NORMAL — use rank-based / non-parametric tests (Spearman, Mann-Whitney)."
        )
    }
    log.info(f"  Shapiro-Wilk (normality): p={p:.4f} → {'Normal' if p > 0.05 else 'NON-NORMAL'}")

    # Test 2 — Item 1A vs Item 7 net sentiment (Mann-Whitney U)
    s1a  = df[df["section"] == "Item 1A"]["net_sentiment"].dropna()
    s7   = df[df["section"] == "Item 7"]["net_sentiment"].dropna()
    if len(s1a) > 0 and len(s7) > 0:
        stat, p = mannwhitneyu(s1a, s7, alternative="two-sided")
        # Compute effect size r = Z / sqrt(N)
        n = len(s1a) + len(s7)
        z = stats.norm.ppf(p / 2)
        r = abs(z) / np.sqrt(n)
        report["1a_vs_7_mannwhitney"] = {
            "statistic":     round(float(stat), 2),
            "p_value":       round(float(p), 8),
            "effect_size_r": round(float(r), 4),
            "interpretation": (
                f"Item 1A and Item 7 have SIGNIFICANTLY different sentiment distributions "
                f"(effect size r={r:.3f}). Treat as SEPARATE features in regression."
                if p < 0.05 else
                "Item 1A and Item 7 are not significantly different. May combine."
            )
        }
        log.info(f"  Mann-Whitney 1A vs 7: p={p:.4e}, effect r={r:.3f}")

    # Test 3 — Kruskal-Wallis: between-company signal in Item 1A prop_neg
    agg_1a = agg[agg["section"] == "Item 1A"]
    company_groups = [grp["C_prop_neg"].dropna().values
                      for _, grp in agg_1a.groupby("cik")
                      if len(grp["C_prop_neg"].dropna()) >= 2]
    if len(company_groups) >= 3:
        stat, p = kruskal(*company_groups)
        report["between_company_kruskal"] = {
            "statistic":  round(float(stat), 4),
            "p_value":    round(float(p), 6),
            "significant": bool(p < 0.05),
            "interpretation": (
                "Significant between-company variation in Item 1A negative proportion. "
                "STRONG SIGNAL: prop_neg discriminates companies from each other."
                if p < 0.05 else
                "No significant between-company variation. prop_neg may not discriminate well."
            )
        }
        log.info(f"  Kruskal-Wallis (company variation): p={p:.4f}")

    # Test 4 — Spearman: n_chunks vs std_net (does length bias variance?)
    # Align on index to handle NaN in std_net (single-chunk filings have std=NaN)
    spearman_df = agg[["n_chunks", "std_net"]].dropna()
    corr, p = stats.spearmanr(spearman_df["n_chunks"], spearman_df["std_net"])
    report["chunk_count_vs_variance"] = {
        "spearman_r": round(float(corr), 4),
        "p_value":    round(float(p), 4),
        "interpretation": (
            f"Chunk count correlates {'significantly' if p < 0.05 else 'weakly'} with intra-filing variance "
            f"(ρ={corr:.3f}). {'LENGTH-WEIGHTED aggregation is critical.' if abs(corr) > 0.3 and p < 0.05 else 'Simple averaging may be acceptable.'}"
        )
    }
    log.info(f"  Spearman (chunks vs std): ρ={corr:.3f}, p={p:.4f}")

    # Test 5 — Coefficient of Variation across aggregation strategies (cross-company signal)
    strat_cols = ["A_mean_net", "B_wt_net", "C_prop_neg", "D_prop_pos", "E_net_prop", "F_wt_neg_prob"]
    cv_results = {}
    for col in strat_cols:
        s = agg[col].dropna()
        if len(s) == 0:
            continue
        cv = s.std() / abs(s.mean()) if s.mean() != 0 else np.inf
        iqr = s.quantile(0.75) - s.quantile(0.25)
        cv_results[col] = {
            "mean":   round(float(s.mean()), 4),
            "std":    round(float(s.std()), 4),
            "iqr":    round(float(iqr), 4),
            "cv":     round(float(cv), 4),
        }
    # Rank by IQR descending (higher IQR = more discriminating power)
    ranked = sorted(cv_results.items(), key=lambda x: x[1]["iqr"], reverse=True)
    report["aggregation_strategy_comparison"] = {
        "ranked_by_iqr": [{"strategy": k, **v} for k, v in ranked],
        "recommendation": ranked[0][0] if ranked else "N/A",
    }
    log.info(f"  Top aggregation strategy by IQR: {ranked[0][0] if ranked else 'N/A'}")

    return report


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — Figures
# ══════════════════════════════════════════════════════════════════════════════

def save_fig(fig: plt.Figure, path: Path, dpi: int = 150):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=PALETTE["background"])
    plt.close(fig)
    log.info(f"  Saved: {path}")


def fig1_chunk_count_distributions(df: pd.DataFrame, out_dir: Path):
    """
    Figure 1 — Chunk count per filing × section.
    Answers: How many chunks does each filing produce? Is there variance?
    A violin + strip plot shows the full distribution, not just mean.
    """
    chunk_counts = (
        df.groupby(["cik", "ticker", "year", "section"])["chunk_idx"]
        .count()
        .reset_index()
        .rename(columns={"chunk_idx": "n_chunks"})
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Figure 1 — Chunk Count Distribution by Section", fontsize=14, color=PALETTE["text"], fontweight="bold")

    colors = [PALETTE["item_1a"], PALETTE["item_7"]]
    for ax, (section, col) in zip(axes, [("Item 1A", PALETTE["item_1a"]), ("Item 7", PALETTE["item_7"])]):
        data = chunk_counts[chunk_counts["section"] == section]["n_chunks"]
        ax.hist(data, bins=25, color=col, alpha=0.85, edgecolor="white", linewidth=0.5)
        ax.axvline(data.mean(), color="white", linestyle="--", linewidth=1.5, label=f"Mean={data.mean():.1f}")
        ax.axvline(data.median(), color="#FFD700", linestyle=":", linewidth=1.5, label=f"Median={data.median():.1f}")
        ax.set_title(section, color=PALETTE["text"], fontsize=12)
        ax.set_xlabel("Chunks per Filing", color=PALETTE["text"])
        ax.set_ylabel("Frequency", color=PALETTE["text"])
        ax.legend(framealpha=0.4)

        # Annotate stats
        stats_txt = (
            f"N={len(data)}\n"
            f"Min={data.min()}\n"
            f"Max={data.max()}\n"
            f"Std={data.std():.1f}\n"
            f"CV={data.std()/data.mean():.2f}"
        )
        ax.text(0.97, 0.97, stats_txt, transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color=PALETTE["text"],
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#2E2F45", alpha=0.8))

    plt.tight_layout()
    save_fig(fig, out_dir / "fig1_chunk_counts.png")


def fig2_score_distributions(df: pd.DataFrame, out_dir: Path):
    """
    Figure 2 — FinBERT score distributions (pos, neg, neu) by section.
    Answers: Are distributions unimodal or bimodal? Skewed? 
    A KDE plot reveals the shape clearly.
    """
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    fig.suptitle("Figure 2 — FinBERT Score Distributions by Section & Class", 
                 fontsize=14, color=PALETTE["text"], fontweight="bold")

    score_cols = ["positive", "negative", "neutral"]
    score_colors = [PALETTE["positive"], PALETTE["negative"], PALETTE["neutral"]]
    sections = ["Item 1A", "Item 7"]
    section_colors = [PALETTE["item_1a"], PALETTE["item_7"]]

    for row_i, (section, sec_col) in enumerate(zip(sections, section_colors)):
        sub = df[df["section"] == section]
        for col_j, (score, score_col) in enumerate(zip(score_cols, score_colors)):
            ax = axes[row_i][col_j]
            vals = sub[score].dropna()

            # KDE
            kde_x = np.linspace(0, 1, 300)
            kde = stats.gaussian_kde(vals, bw_method="silverman")
            ax.fill_between(kde_x, kde(kde_x), alpha=0.35, color=score_col)
            ax.plot(kde_x, kde(kde_x), color=score_col, linewidth=2)

            # Histogram overlay
            ax.hist(vals, bins=40, density=True, alpha=0.3, color=score_col, edgecolor="none")

            ax.set_title(f"{section} — {score.capitalize()} Score", color=PALETTE["text"], fontsize=10)
            ax.set_xlabel("Score", color=PALETTE["text"])
            ax.set_ylabel("Density", color=PALETTE["text"])
            ax.set_xlim(0, 1)

            # Moments annotation
            ax.text(0.03, 0.97,
                    f"μ={vals.mean():.3f}\nσ={vals.std():.3f}\nskew={stats.skew(vals):.2f}\nkurt={stats.kurtosis(vals):.2f}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=8, color=PALETTE["text"],
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="#2E2F45", alpha=0.8))

    plt.tight_layout()
    save_fig(fig, out_dir / "fig2_score_distributions.png")


def fig3_net_sentiment_by_company(agg: pd.DataFrame, out_dir: Path):
    """
    Figure 3 — Length-weighted net sentiment (Strategy B) per company per year.
    Shows the time-series structure of sentiment for each company.
    A heatmap is the most compact and readable format for this.
    """
    for section in ["Item 1A", "Item 7"]:
        sub = agg[agg["section"] == section]
        pivot = sub.pivot_table(index="ticker", columns="year", values="B_wt_net", aggfunc="mean")
        pivot = pivot.reindex(sorted(pivot.index))  # alphabetical

        fig, ax = plt.subplots(figsize=(max(10, len(pivot.columns) * 1.1), max(6, len(pivot) * 0.45)))
        fig.suptitle(f"Figure 3 — Length-Weighted Net Sentiment Over Time\n({section})",
                     fontsize=13, color=PALETTE["text"], fontweight="bold")

        cmap = sns.diverging_palette(10, 220, sep=10, as_cmap=True)
        sns.heatmap(
            pivot, ax=ax, cmap=cmap, center=0,
            annot=True, fmt=".2f", annot_kws={"size": 7},
            linewidths=0.4, linecolor=PALETTE["grid"],
            cbar_kws={"shrink": 0.7, "label": "Net Sentiment"},
            vmin=-1, vmax=1
        )
        ax.set_xlabel("Fiscal Year", color=PALETTE["text"])
        ax.set_ylabel("Ticker", color=PALETTE["text"])
        ax.tick_params(colors=PALETTE["text"])

        label = section.replace(" ", "_")
        save_fig(fig, out_dir / f"fig3_heatmap_{label}.png")


def fig4_bimodality_analysis(df: pd.DataFrame, out_dir: Path):
    """
    Figure 4 — Dominant label composition per filing.
    Are filings predominantly neutral, or genuinely mixed positive/negative?
    Stacked bar by company. Critical for deciding between mean vs proportion.
    """
    comp = (
        df.groupby(["ticker", "section", "dominant_label"])
        .size()
        .reset_index(name="count")
    )
    comp_total = comp.groupby(["ticker", "section"])["count"].transform("sum")
    comp["proportion"] = comp["count"] / comp_total

    for section in ["Item 1A", "Item 7"]:
        sub = comp[comp["section"] == section].pivot_table(
            index="ticker", columns="dominant_label", values="proportion", fill_value=0
        )
        # Ensure all three labels exist
        for col in ["negative", "neutral", "positive"]:
            if col not in sub.columns:
                sub[col] = 0.0
        sub = sub[["negative", "neutral", "positive"]].sort_values("negative", ascending=False)

        fig, ax = plt.subplots(figsize=(12, 6))
        fig.suptitle(f"Figure 4 — Dominant Label Composition per Company\n({section})",
                     fontsize=13, color=PALETTE["text"], fontweight="bold")

        bar_colors = [PALETTE["negative"], PALETTE["neutral"], PALETTE["positive"]]
        bottom = np.zeros(len(sub))
        for label, color in zip(["negative", "neutral", "positive"], bar_colors):
            ax.bar(sub.index, sub[label], bottom=bottom, label=label.capitalize(), color=color, alpha=0.88)
            bottom += sub[label].values

        ax.set_xlabel("Ticker", color=PALETTE["text"])
        ax.set_ylabel("Proportion of Chunks", color=PALETTE["text"])
        ax.set_ylim(0, 1)
        ax.legend(loc="upper right", framealpha=0.6)
        plt.xticks(rotation=45, ha="right")

        label = section.replace(" ", "_")
        save_fig(fig, out_dir / f"fig4_composition_{label}.png")


def fig5_aggregation_strategy_comparison(agg: pd.DataFrame, out_dir: Path):
    """
    Figure 5 — Box plots comparing IQR across aggregation strategies.
    The strategy with the highest IQR has the most cross-company discriminating
    power. This directly informs which metric to use as the regression feature.
    """
    strat_map = {
        "A_mean_net":    "A: Mean Net",
        "B_wt_net":      "B: Wt. Net",
        "C_prop_neg":    "C: Prop Neg",
        "D_prop_pos":    "D: Prop Pos",
        "E_net_prop":    "E: Net Prop",
        "F_wt_neg_prob": "F: Wt. Neg Prob",
    }

    for section in ["Item 1A", "Item 7"]:
        sub = agg[agg["section"] == section]
        data_by_strat = []
        for col, label in strat_map.items():
            vals = sub[col].dropna()
            for v in vals:
                data_by_strat.append({"Strategy": label, "Value": v})

        plot_df = pd.DataFrame(data_by_strat)

        fig, ax = plt.subplots(figsize=(13, 6))
        fig.suptitle(
            f"Figure 5 — Aggregation Strategy Discriminating Power\n({section})\n"
            f"Higher IQR = better cross-company signal for regression",
            fontsize=12, color=PALETTE["text"], fontweight="bold"
        )

        col = PALETTE["item_1a"] if section == "Item 1A" else PALETTE["item_7"]
        sns.boxplot(
            data=plot_df, x="Strategy", y="Value", ax=ax,
            color=col, width=0.5, flierprops={"marker": ".", "alpha": 0.4},
            linewidth=1.2
        )
        ax.axhline(0, color="white", linestyle="--", linewidth=0.8, alpha=0.5)
        ax.set_xlabel("Aggregation Strategy", color=PALETTE["text"])
        ax.set_ylabel("Score Value", color=PALETTE["text"])

        # Annotate IQR on each box
        for i, col_key in enumerate(strat_map.keys()):
            vals = sub[col_key].dropna()
            if len(vals) == 0:
                continue
            iqr = vals.quantile(0.75) - vals.quantile(0.25)
            ax.text(i, vals.max() + 0.01, f"IQR={iqr:.3f}", ha="center", va="bottom",
                    fontsize=8, color=PALETTE["text"])

        label = section.replace(" ", "_")
        save_fig(fig, out_dir / f"fig5_strategies_{label}.png")


def fig6_yoy_delta_distribution(agg: pd.DataFrame, out_dir: Path):
    """
    Figure 6 — Year-over-year delta in net sentiment (Strategy G).
    Shows the distribution of annual sentiment changes — critical for the
    regression, where ΔSentiment may be more predictive than the level.
    """
    sub = agg.dropna(subset=["G_yoy_delta_net"])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Figure 6 — YoY Delta in Length-Weighted Net Sentiment",
                 fontsize=13, color=PALETTE["text"], fontweight="bold")

    for ax, section in zip(axes, ["Item 1A", "Item 7"]):
        col = PALETTE["item_1a"] if section == "Item 1A" else PALETTE["item_7"]
        data = sub[sub["section"] == section]["G_yoy_delta_net"].dropna()
        if len(data) == 0:
            continue

        ax.hist(data, bins=30, color=col, alpha=0.8, edgecolor="white", linewidth=0.5, density=True)
        kde_x = np.linspace(data.min(), data.max(), 300)
        kde = stats.gaussian_kde(data, bw_method="silverman")
        ax.plot(kde_x, kde(kde_x), color="white", linewidth=2)
        ax.axvline(0, color="#FFD700", linestyle="--", linewidth=1.5, label="Δ=0")

        ax.set_title(section, color=PALETTE["text"], fontsize=11)
        ax.set_xlabel("ΔNet Sentiment (year t minus t-1)", color=PALETTE["text"])
        ax.set_ylabel("Density", color=PALETTE["text"])
        ax.legend(framealpha=0.4)
        ax.text(0.97, 0.97,
                f"μΔ={data.mean():.3f}\nσΔ={data.std():.3f}\nskew={stats.skew(data):.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9, color=PALETTE["text"],
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#2E2F45", alpha=0.8))

    plt.tight_layout()
    save_fig(fig, out_dir / "fig6_yoy_delta.png")


def fig7_section_divergence(df: pd.DataFrame, agg: pd.DataFrame, out_dir: Path):
    """
    Figure 7 — Item 1A vs Item 7 net sentiment correlation per company/year.
    Do companies that are negative in 1A also trend negative in 7?
    A scatter plot reveals whether these are redundant or complementary features.
    """
    pivot_sections = agg.pivot_table(
        index=["ticker", "year"], columns="section", values="B_wt_net"
    ).reset_index()

    if "Item 1A" not in pivot_sections.columns or "Item 7" not in pivot_sections.columns:
        log.warning("Cannot produce fig7 — missing section columns in pivot")
        return

    pivot_sections = pivot_sections.dropna(subset=["Item 1A", "Item 7"])

    fig, ax = plt.subplots(figsize=(9, 8))
    fig.suptitle("Figure 7 — Item 1A vs Item 7 Net Sentiment\n(per company × year)",
                 fontsize=13, color=PALETTE["text"], fontweight="bold")

    scatter = ax.scatter(
        pivot_sections["Item 1A"], pivot_sections["Item 7"],
        c=pivot_sections["year"], cmap="plasma", alpha=0.7, s=60, edgecolors="white", linewidths=0.3
    )
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Year", color=PALETTE["text"])
    cbar.ax.yaxis.set_tick_params(color=PALETTE["text"])

    # Regression line
    x = pivot_sections["Item 1A"].values
    y = pivot_sections["Item 7"].values
    slope, intercept, r, p, _ = stats.linregress(x, y)
    x_line = np.linspace(x.min(), x.max(), 100)
    ax.plot(x_line, slope * x_line + intercept, color="#FFD700", linewidth=2, linestyle="--",
            label=f"r={r:.2f}, p={p:.3f}")

    ax.axhline(0, color="white", linewidth=0.6, alpha=0.4)
    ax.axvline(0, color="white", linewidth=0.6, alpha=0.4)
    ax.set_xlabel("Item 1A — Wt. Net Sentiment", color=PALETTE["text"])
    ax.set_ylabel("Item 7 — Wt. Net Sentiment", color=PALETTE["text"])
    ax.legend(framealpha=0.6)

    save_fig(fig, out_dir / "fig7_1a_vs_7_scatter.png")


def fig8_neutral_dominance_check(df: pd.DataFrame, out_dir: Path):
    """
    Figure 8 — Neutral chunk proportion check.
    FinBERT is known to produce a high neutral rate on boilerplate legal text.
    This figure quantifies that bias and justifies excluding neutral-dominant
    chunks from the aggregation (or applying a confidence threshold).
    """
    comp = (
        df.groupby(["ticker", "section", "dominant_label"])
        .size()
        .reset_index(name="count")
    )
    totals = comp.groupby(["ticker", "section"])["count"].transform("sum")
    comp["proportion"] = comp["count"] / totals
    neutral_df = comp[comp["dominant_label"] == "neutral"]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle("Figure 8 — Neutral Chunk Dominance Rate\n(FinBERT's tendency to classify financial boilerplate as neutral)",
                 fontsize=12, color=PALETTE["text"], fontweight="bold")

    sns.boxplot(
        data=neutral_df, x="section", y="proportion",
        palette={"Item 1A": PALETTE["item_1a"], "Item 7": PALETTE["item_7"]},
        width=0.45, ax=ax
    )
    ax.axhline(0.5, color="#FFD700", linestyle="--", linewidth=1.2, label="50% threshold")
    ax.set_ylabel("Proportion of Neutral-Dominant Chunks", color=PALETTE["text"])
    ax.set_xlabel("Section", color=PALETTE["text"])
    ax.set_ylim(0, 1)
    ax.legend(framealpha=0.5)

    # Annotate median
    for i, section in enumerate(["Item 1A", "Item 7"]):
        med = neutral_df[neutral_df["section"] == section]["proportion"].median()
        ax.text(i, med + 0.03, f"Median={med:.2f}", ha="center", fontsize=10, color=PALETTE["text"])

    save_fig(fig, out_dir / "fig8_neutral_dominance.png")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — Main Orchestrator
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="FinSight Sentiment EDA Pipeline")
    parser.add_argument("--n-companies", type=int, default=20,
                        help="Number of companies to sample (default: 20)")
    parser.add_argument("--output-dir", type=str, default="data/eda",
                        help="Output directory for results (default: data/eda)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="FinBERT inference batch size")
    parser.add_argument("--skip-scoring", action="store_true",
                        help="Skip FinBERT scoring (use cached parquet if exists)")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    chunk_cache = out_dir / "sentiment_chunks_raw.parquet"

    log.info("=" * 60)
    log.info("  PROJECT FINSIGHT — SENTIMENT EDA PIPELINE")
    log.info("=" * 60)

    # ── Step 1: Load or generate chunk-level scored data ──────────────────────
    if args.skip_scoring and chunk_cache.exists():
        log.info(f"Loading cached chunk data from {chunk_cache}")
        df = pd.read_parquet(chunk_cache)
    else:
        log.info(f"Step 1: Sampling {args.n_companies} companies...")
        records = load_sample_companies(n=args.n_companies, seed=args.seed)

        log.info("Step 2: Loading FinBERT scorer...")
        scorer = load_finbert()

        log.info("Step 3: Chunking and scoring all filings...")
        df = build_chunk_records(records, scorer)

        log.info(f"Step 4: Saving chunk data → {chunk_cache}")
        df.to_parquet(chunk_cache, index=False)
        df.to_csv(out_dir / "sentiment_chunks_raw.csv", index=False)

    log.info(f"\nChunk-level dataset: {len(df):,} rows")
    log.info(f"  Companies: {df['cik'].nunique()}")
    log.info(f"  Years:     {sorted(df['year'].dropna().unique().astype(int).tolist())}")
    log.info(f"  Sections:  {df['section'].unique().tolist()}")

    # ── Step 5: Build aggregations ────────────────────────────────────────────
    log.info("\nStep 5: Computing aggregation strategies...")
    agg = build_aggregations(df)
    agg.to_parquet(out_dir / "sentiment_agg.parquet", index=False)
    agg.to_csv(out_dir / "sentiment_agg.csv", index=False)
    log.info(f"  Aggregation DataFrame: {len(agg):,} rows")

    # ── Step 6: Statistical tests ─────────────────────────────────────────────
    log.info("\nStep 6: Running statistical tests...")
    stat_report = run_statistical_tests(df, agg)

    # ── Step 7: Generate figures ──────────────────────────────────────────────
    log.info("\nStep 7: Generating figures...")
    fig1_chunk_count_distributions(df, fig_dir)
    fig2_score_distributions(df, fig_dir)
    fig3_net_sentiment_by_company(agg, fig_dir)
    fig4_bimodality_analysis(df, fig_dir)
    fig5_aggregation_strategy_comparison(agg, fig_dir)
    fig6_yoy_delta_distribution(agg, fig_dir)
    fig7_section_divergence(df, agg, fig_dir)
    fig8_neutral_dominance_check(df, fig_dir)

    # ── Step 8: Compile full EDA report ──────────────────────────────────────
    log.info("\nStep 8: Writing EDA report...")

    # Descriptive stats by section
    desc_stats = {}
    for section in df["section"].unique():
        sub = df[df["section"] == section]
        desc_stats[section] = {
            "n_chunks":       len(sub),
            "n_companies":    sub["cik"].nunique(),
            "n_filings":      sub.groupby(["cik", "year"]).ngroups,
            "chunks_per_filing_mean":   round(sub.groupby(["cik", "year"]).size().mean(), 1),
            "chunks_per_filing_median": round(sub.groupby(["cik", "year"]).size().median(), 1),
            "chunks_per_filing_std":    round(sub.groupby(["cik", "year"]).size().std(), 1),
            "word_count_mean":    round(sub["word_count"].mean(), 1),
            "word_count_median":  round(sub["word_count"].median(), 1),
            "net_sentiment_mean": round(sub["net_sentiment"].mean(), 4),
            "net_sentiment_std":  round(sub["net_sentiment"].std(), 4),
            "prop_negative":      round((sub["dominant_label"] == "negative").mean(), 4),
            "prop_positive":      round((sub["dominant_label"] == "positive").mean(), 4),
            "prop_neutral":       round((sub["dominant_label"] == "neutral").mean(), 4),
        }

    report = {
        "meta": {
            "n_companies":  df["cik"].nunique(),
            "n_filings":    df.groupby(["cik", "year"]).ngroups,
            "year_range":   [int(df["year"].min()), int(df["year"].max())],
            "total_chunks": len(df),
            "seed":         args.seed,
            "data_source":  str(JSONL_PATH if JSONL_PATH.exists() else FALLBACK_PATH),
        },
        "descriptive_statistics": desc_stats,
        "statistical_tests": stat_report,
        "figures_produced": [str(p.name) for p in sorted(fig_dir.glob("*.png"))],
    }

    with open(out_dir / "eda_report.json", "w") as f:
        json.dump(report, f, indent=2)

    # ── Step 9: Print conclusions ─────────────────────────────────────────────
    log.info("\n" + "=" * 60)
    log.info("  EDA COMPLETE — KEY FINDINGS")
    log.info("=" * 60)

    top_strat = stat_report.get("aggregation_strategy_comparison", {}).get("recommendation", "B_wt_net")
    log.info(f"\n  ► Recommended aggregation strategy: {top_strat}")

    norm = stat_report.get("normality_shapiro", {})
    log.info(f"\n  ► Normality: {norm.get('interpretation', 'N/A')}")

    mw = stat_report.get("1a_vs_7_mannwhitney", {})
    log.info(f"\n  ► Item 1A vs Item 7: {mw.get('interpretation', 'N/A')}")

    kw = stat_report.get("between_company_kruskal", {})
    log.info(f"\n  ► Between-company signal: {kw.get('interpretation', 'N/A')}")

    sp = stat_report.get("chunk_count_vs_variance", {})
    log.info(f"\n  ► Chunk length bias: {sp.get('interpretation', 'N/A')}")

    log.info(f"\n  Outputs written to: {out_dir.resolve()}")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
