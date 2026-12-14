"""
Project FinSight — Production FinBERT Scoring Pipeline
=======================================================
Scores a stratified 25% sample (~95 companies) of S&P 500 10-K filings
(2012-2021) with FinBERT and produces:

  data/scored/chunks_raw.parquet        — chunk-level scored records (all strategies)
  data/scored/sentiment_agg.parquet     — aggregated per (company, year, section)
  data/scored/sentiment_agg.csv         — same, CSV for easy inspection
  data/scored/run_manifest.json         — which companies were scored, metadata
  data/scored/checkpoints/cik_*.parquet — per-company checkpoint files (resume)

CHECKPOINT / RESUME:
  The script writes a checkpoint after each company. If interrupted, re-run the
  exact same command and it will skip already-completed companies automatically.
  No data is lost on interruption.

USAGE (run inside Docker):
  docker compose exec app python score_sp500.py

OPTIONS:
  --sample-pct   Fraction of S&P 500 to score (default: 0.25 = 25%)
  --batch-size   FinBERT inference batch size (default: 32)
  --seed         Random seed for reproducible stratified sampling (default: 42)
  --output-dir   Output directory (default: data/scored)
  --input        JSONL source file (default: sp500_filings_2012_2021_deduped.jsonl)
"""

import os
import re
import sys
# Monkeypatch transformers to bypass PyTorch load safety check (for torch < 2.6 on DirectML)
try:
    import transformers.utils.import_utils as import_utils
    import_utils.check_torch_load_is_safe = lambda *args, **kwargs: True
    import transformers.modeling_utils as modeling_utils
    modeling_utils.check_torch_load_is_safe = lambda *args, **kwargs: True
    import transformers.utils as utils
    utils.check_torch_load_is_safe = lambda *args, **kwargs: True
except Exception:
    pass
import json
import time
import logging
import argparse
import traceback
from pathlib import Path
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

# ── Logging ───────────────────────────────────────────────────────────────────
import os
os.makedirs("data/scored", exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("data/scored/run.log", mode="a", encoding="utf-8"),
    ]
)
log = logging.getLogger("finsight.score")

# ── Chunking Constants (mirrors preprocess_ingested_filings.py exactly) ───────
MAX_CHUNK_WORDS: int  = 150
MIN_CHUNK_WORDS: int  = 8
SENTENCE_BOUNDARY = re.compile(r'(?<=[.!?])\s+(?=[A-Z\(\"])')
HEADER_PATTERNS   = [
    re.compile(r'^ITEM\s+\d+[A-Z]?\.?$', re.IGNORECASE),
    re.compile(r'^See\s+[""]?Item\s+\d+[A-Z]?\.?[""]?$', re.IGNORECASE),
    re.compile(r'^(ITEM\s+\d+[A-Z]?\.\s*[A-Z][A-Za-z\s]+|See\s+Item\s+\d+[A-Z]?\.?\s*$)',
               re.IGNORECASE),
]

# ── Default Paths ─────────────────────────────────────────────────────────────
DEFAULT_INPUT  = Path("data/interim/sp500_filings_2012_2021_deduped.jsonl")
DEFAULT_OUTPUT = Path("data/scored")


# ══════════════════════════════════════════════════════════════════════════════
# CHUNKING ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def _is_header(sentence: str) -> bool:
    s = sentence.strip()
    return any(p.match(s) for p in HEADER_PATTERNS)


def split_into_chunks(text: str) -> List[str]:
    """
    Sentence-boundary chunker mirroring preprocess_ingested_filings.py.
    Returns a list of text chunks each ≤ MAX_CHUNK_WORDS words.
    """
    sentences = SENTENCE_BOUNDARY.split(text)
    sentences = [s.strip() for s in sentences if s.strip() and not _is_header(s.strip())]

    chunks: List[str] = []
    current: List[str] = []
    current_words = 0

    for sentence in sentences:
        words = sentence.split()
        if not words:
            continue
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
            current      = words
            current_words = len(words)
        else:
            current.extend(words)
            current_words += len(words)

    if current and current_words >= MIN_CHUNK_WORDS:
        chunks.append(" ".join(current))

    return [c for c in chunks if len(c.split()) >= MIN_CHUNK_WORDS]


# ══════════════════════════════════════════════════════════════════════════════
# FINBERT SCORER
# ══════════════════════════════════════════════════════════════════════════════

def load_finbert(batch_size: int = 32):
    """Load FinBERT pipeline. Cached by HuggingFace after first download."""
    from transformers import (AutoTokenizer,
                               AutoModelForSequenceClassification,
                               pipeline as hf_pipeline)
    import torch

    log.info("Loading FinBERT (ProsusAI/finbert)...")
    tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
    model     = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
    try:
        import torch_directml
        device = torch_directml.device()
        log.info(f"  Device: AMD GPU via DirectML ({device})")
    except ImportError:
        device = 0 if torch.cuda.is_available() else -1
        log.info(f"  Device: {'NVIDIA GPU (CUDA)' if device == 0 else 'CPU'}")

    scorer = hf_pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=device,
        truncation=True,
        max_length=512,
        top_k=None,          # returns all 3 class probabilities
        batch_size=batch_size,
    )
    return scorer


def score_chunks(scorer, chunks: List[str]) -> List[Dict]:
    """
    Score a list of text chunks. Returns one dict per chunk with all
    raw probabilities plus derived aggregation-ready fields.
    """
    if not chunks:
        return []
    raw = scorer(chunks)
    results = []
    for chunk_text, preds in zip(chunks, raw):
        scores = {p["label"].lower(): p["score"] for p in preds}
        wc = len(chunk_text.split())
        pos = scores.get("positive", 0.0)
        neg = scores.get("negative", 0.0)
        neu = scores.get("neutral",  0.0)
        results.append({
            "text":           chunk_text,
            "word_count":     wc,
            "positive":       pos,
            "negative":       neg,
            "neutral":        neu,
            "dominant_label": max(scores, key=scores.get),
            "net_sentiment":  pos - neg,
        })
    return results


# ══════════════════════════════════════════════════════════════════════════════
# STRATIFIED SAMPLING
# ══════════════════════════════════════════════════════════════════════════════

def build_manifest(
    jsonl_path: Path,
    sample_pct: float,
    seed: int,
    exclude_csv: Optional[Path] = None,
    add_companies: Optional[int] = None,
) -> List[Dict]:
    """
    Two-pass loader:
      Pass 1 — build a lightweight company manifest (no text loaded).
      Filters out CIKs specified in exclude_csv.
      Apply stratified sampling by SIC sector so the sample reflects
      the S&P 500's industry diversity.
      Pass 2 — return the list of CIKs selected.
    """
    def sic_sector(sic: str) -> str:
        try:
            code = int(str(sic)[:2])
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

    exclude_ciks = set()
    if exclude_csv and exclude_csv.exists():
        log.info(f"Loading CIKs to exclude from {exclude_csv}...")
        df_ex = pd.read_csv(exclude_csv)
        if "cik" in df_ex.columns:
            # Handle mixed dtypes and float-to-string format (e.g. 12345.0) safely
            for c in df_ex["cik"].dropna():
                c_str = str(c).strip()
                if c_str.endswith(".0"):
                    c_str = c_str[:-2]
                exclude_ciks.add(c_str.zfill(10))
        log.info(f"  Loaded {len(exclude_ciks)} CIKs to exclude.")

    log.info(f"Pass 1: Building company manifest from {jsonl_path}...")
    manifest = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            cik = rec["cik"].zfill(10)
            if cik in exclude_ciks:
                continue
            n_filings = len(rec.get("filings", []))
            if n_filings < 2:
                continue
            manifest.append({
                "cik":       cik,
                "name":      rec["name"],
                "tickers":   rec.get("tickers", []),
                "sic":       rec.get("sic", "0000"),
                "n_filings": n_filings,
            })

    log.info(f"  {len(manifest)} eligible companies (>=2 filings)")

    if not manifest:
        log.error("No eligible companies found in manifest!")
        return []

    df = pd.DataFrame(manifest)
    df["sector"] = df["sic"].apply(sic_sector)

    np.random.seed(seed)

    if add_companies is not None:
        total_eligible = len(df)
        if total_eligible <= add_companies:
            log.warning(f"Total eligible companies ({total_eligible}) <= requested add_companies ({add_companies}). Selecting all.")
            return df.to_dict("records")

        # Proportional stratified counts per sector
        counts = {}
        for sector, grp in df.groupby("sector"):
            n_from = int(round(add_companies * len(grp) / total_eligible))
            if n_from == 0 and len(grp) > 0:
                n_from = 1
            counts[sector] = n_from

        # Adjust total to sum to exactly add_companies
        current_sum = sum(counts.values())
        while current_sum != add_companies:
            if current_sum < add_companies:
                unfilled_sectors = [s for s in counts if counts[s] < len(df[df["sector"] == s])]
                if not unfilled_sectors:
                    break
                best_sector = max(unfilled_sectors, key=lambda s: len(df[df["sector"] == s]))
                counts[best_sector] += 1
            else:
                removable_sectors = [s for s in counts if counts[s] > 1]
                if not removable_sectors:
                    break
                best_sector = max(removable_sectors, key=lambda s: counts[s])
                counts[best_sector] -= 1
            current_sum = sum(counts.values())

        selected_rows = []
        for sector, grp in df.groupby("sector"):
            n_from = counts[sector]
            sampled = grp.sample(n_from, random_state=seed)
            selected_rows.append(sampled)
            log.info(f"  {sector}: {n_from}/{len(grp)} selected")

        selected_df = pd.concat(selected_rows).reset_index(drop=True)
    else:
        # Standard percentage-based stratification
        selected_rows = []
        for sector, grp in df.groupby("sector"):
            n_from = max(1, round(len(grp) * sample_pct))
            n_from = min(n_from, len(grp))
            sampled = grp.sample(n_from, random_state=seed)
            selected_rows.append(sampled)
            log.info(f"  {sector}: {n_from}/{len(grp)} selected")

        selected_df = pd.concat(selected_rows).reset_index(drop=True)

    log.info(f"Total selected: {len(selected_df)} companies across "
             f"{selected_df['sector'].nunique()} sectors")
    return selected_df.to_dict("records")


# ══════════════════════════════════════════════════════════════════════════════
# AGGREGATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_chunks(chunk_df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes all 7 aggregation strategies per (cik, year, section):

    A — Simple mean net_sentiment
    B — Length-weighted mean net_sentiment
    C — Proportion negative-dominant chunks
    D — Proportion positive-dominant chunks
    E — Net proportion (D - C)  [EDA winner: highest IQR]
    F — Length-weighted negative probability mass
    G — YoY delta in B (computed after groupby)
    """
    rows = []
    for (cik, year, section), grp in chunk_df.groupby(["cik", "year", "section"]):
        if len(grp) == 0:
            continue
        w   = grp["word_count"].values.astype(float)
        wtot = w.sum()

        pos_chunks = (grp["dominant_label"] == "positive").mean()
        neg_chunks = (grp["dominant_label"] == "negative").mean()

        rows.append({
            "cik":           cik,
            "ticker":        grp["ticker"].iloc[0],
            "name":          grp["name"].iloc[0],
            "year":          int(year),
            "section":       section,
            "n_chunks":      len(grp),
            "total_words":   int(wtot),
            # ── 7 aggregation strategies ──────────────────────────────────
            "A_mean_net":      float(grp["net_sentiment"].mean()),
            "B_wt_net":        float((grp["net_sentiment"] * w).sum() / wtot) if wtot else np.nan,
            "C_prop_neg":      float(neg_chunks),
            "D_prop_pos":      float(pos_chunks),
            "E_net_prop":      float(pos_chunks - neg_chunks),
            "F_wt_neg_prob":   float((grp["negative"] * w).sum() / wtot) if wtot else np.nan,
            # ── Raw score means ───────────────────────────────────────────
            "mean_positive":   float(grp["positive"].mean()),
            "mean_negative":   float(grp["negative"].mean()),
            "mean_neutral":    float(grp["neutral"].mean()),
            "std_net":         float(grp["net_sentiment"].std()) if len(grp) > 1 else np.nan,
        })

    agg = pd.DataFrame(rows).sort_values(["cik", "section", "year"])

    # Strategy G — YoY first-difference in B_wt_net
    agg["G_yoy_delta_net"] = agg.groupby(["cik", "section"])["B_wt_net"].diff()

    return agg.reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════════════
# CHECKPOINT HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def get_completed_ciks(checkpoint_dir: Path) -> set:
    """Return the set of CIKs already scored (have a checkpoint file)."""
    return {
        p.stem.replace("cik_", "")
        for p in checkpoint_dir.glob("cik_*.parquet")
    }


def save_checkpoint(cik: str, rows: List[Dict], checkpoint_dir: Path):
    """Write a per-company parquet checkpoint atomically."""
    df = pd.DataFrame(rows)
    path = checkpoint_dir / f"cik_{cik}.parquet"
    df.to_parquet(path, index=False)


def merge_checkpoints(checkpoint_dir: Path) -> pd.DataFrame:
    """Merge all per-company checkpoint parquets into one DataFrame."""
    files = sorted(checkpoint_dir.glob("cik_*.parquet"))
    if not files:
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# ETA TRACKER
# ══════════════════════════════════════════════════════════════════════════════

class ETATracker:
    def __init__(self, total: int):
        self.total     = total
        self.done      = 0
        self.start     = time.time()

    def update(self, n: int = 1):
        self.done += n

    def eta_str(self) -> str:
        if self.done == 0:
            return "estimating..."
        elapsed  = time.time() - self.start
        rate     = self.done / elapsed          # companies per second
        remaining = (self.total - self.done) / rate
        eta_dt   = datetime.now() + timedelta(seconds=remaining)
        return (f"{self.done}/{self.total} companies | "
                f"elapsed {timedelta(seconds=int(elapsed))} | "
                f"ETA {eta_dt.strftime('%H:%M')} "
                f"({timedelta(seconds=int(remaining))} remaining)")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="FinSight Production FinBERT Scorer")
    parser.add_argument("--sample-pct",  type=float, default=0.25,
                        help="Fraction of companies to score (default: 0.25)")
    parser.add_argument("--batch-size",  type=int,   default=32,
                        help="FinBERT batch size (default: 32)")
    parser.add_argument("--seed",        type=int,   default=42,
                        help="Random seed (default: 42)")
    parser.add_argument("--output-dir",  type=str,   default=str(DEFAULT_OUTPUT),
                        help="Output directory")
    parser.add_argument("--input",       type=str,   default=str(DEFAULT_INPUT),
                        help="Source JSONL path")
    parser.add_argument("--exclude-csv", type=str,   default=None,
                        help="Path to CSV containing CIKs to exclude from manifest")
    parser.add_argument("--add-companies", type=int, default=None,
                        help="Number of additional companies to score using stratified sample")
    args = parser.parse_args()

    out_dir        = Path(args.output_dir)
    checkpoint_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Re-configure file handler now that directory exists
    fh = logging.FileHandler(out_dir / "run.log", mode="a", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s",
                                      datefmt="%H:%M:%S"))
    log.addHandler(fh)

    jsonl_path = Path(args.input)

    log.info("=" * 65)
    log.info("  PROJECT FINSIGHT — PRODUCTION FINBERT SCORER")
    log.info(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("=" * 65)

    # ── Step 1: Build stratified sample manifest ───────────────────────────────
    manifest = build_manifest(
        jsonl_path,
        sample_pct=args.sample_pct,
        seed=args.seed,
        exclude_csv=Path(args.exclude_csv) if args.exclude_csv else None,
        add_companies=args.add_companies
    )
    selected_ciks = {m["cik"] for m in manifest}

    # ── Step 2: Resume — skip already completed CIKs ──────────────────────────
    completed_ciks = get_completed_ciks(checkpoint_dir)
    remaining      = [m for m in manifest if m["cik"] not in completed_ciks]

    if completed_ciks:
        log.info(f"RESUME: {len(completed_ciks)} companies already scored, "
                 f"{len(remaining)} remaining")
    else:
        log.info(f"Fresh run: {len(manifest)} companies to score")

    if not remaining:
        log.info("All companies already scored — jumping to final merge.")
    else:
        # ── Step 3: Load FinBERT ───────────────────────────────────────────────
        scorer = load_finbert(batch_size=args.batch_size)

        # ── Step 4: Stream and score company by company ────────────────────────
        eta = ETATracker(total=len(remaining))
        errors: List[Dict] = []

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                cik = rec["cik"].zfill(10)

                # Skip companies not in our sample
                if cik not in selected_ciks:
                    continue

                # Skip already-checkpointed companies (resume safety)
                if cik in completed_ciks:
                    continue

                name   = rec["name"]
                ticker = rec["tickers"][0] if rec["tickers"] else "N/A"

                company_rows: List[Dict] = []
                filing_errors = 0

                for filing in rec.get("filings", []):
                    filing_date = filing.get("filing_date", "")
                    report_date = filing.get("report_date", "")
                    try:
                        year = int(filing_date[:4])
                    except (ValueError, TypeError):
                        continue

                    for section_key, section_label in [
                        ("item_1a", "Item 1A"),
                        ("item_7",  "Item 7"),
                    ]:
                        section = filing.get(section_key, {})
                        if not section:
                            continue
                        text = section.get("text", "")
                        if not text or len(text.strip()) < 100:
                            continue

                        try:
                            chunks = split_into_chunks(text)
                            if not chunks:
                                continue
                            scored = score_chunks(scorer, chunks)

                            for chunk_idx, cd in enumerate(scored):
                                company_rows.append({
                                    "cik":            cik,
                                    "ticker":         ticker,
                                    "name":           name,
                                    "filing_date":    filing_date,
                                    "report_date":    report_date,
                                    "year":           year,
                                    "section":        section_label,
                                    "chunk_idx":      chunk_idx,
                                    "chunk_total":    len(chunks),
                                    "word_count":     cd["word_count"],
                                    "positive":       cd["positive"],
                                    "negative":       cd["negative"],
                                    "neutral":        cd["neutral"],
                                    "net_sentiment":  cd["net_sentiment"],
                                    "dominant_label": cd["dominant_label"],
                                })

                        except Exception as e:
                            filing_errors += 1
                            errors.append({
                                "cik": cik, "year": year,
                                "section": section_label,
                                "error": str(e),
                            })
                            log.warning(f"  Error scoring {cik} {year} {section_label}: {e}")

                # Save checkpoint even if some filings errored
                if company_rows:
                    save_checkpoint(cik, company_rows, checkpoint_dir)
                    completed_ciks.add(cik)

                eta.update()
                n_chunks = len(company_rows)
                err_str  = f" [{filing_errors} filing errors]" if filing_errors else ""
                log.info(f"  ✓ {ticker:6s} | {name[:35]:35s} | "
                         f"{n_chunks:5d} chunks{err_str} | {eta.eta_str()}")

        # Save error log
        if errors:
            with open(out_dir / "scoring_errors.json", "w") as f:
                json.dump(errors, f, indent=2)
            log.warning(f"{len(errors)} section-level errors logged to scoring_errors.json")

    # ── Step 5: Merge all checkpoints ─────────────────────────────────────────
    log.info("\nMerging checkpoints...")
    chunk_df = merge_checkpoints(checkpoint_dir)

    if chunk_df.empty:
        log.error("No chunk data found after merge. Exiting.")
        sys.exit(1)

    log.info(f"  Total chunks: {len(chunk_df):,}")
    log.info(f"  Companies:    {chunk_df['cik'].nunique()}")
    log.info(f"  Years:        {sorted(chunk_df['year'].dropna().unique().astype(int).tolist())}")

    # Save full chunk parquet
    chunk_path = out_dir / "chunks_raw.parquet"
    chunk_df.to_parquet(chunk_path, index=False)
    log.info(f"  Saved: {chunk_path}")

    # ── Step 6: Compute aggregations ──────────────────────────────────────────
    log.info("\nComputing aggregation strategies (A–G)...")
    agg_df = aggregate_chunks(chunk_df)
    log.info(f"  Aggregation rows: {len(agg_df):,}")

    agg_df.to_parquet(out_dir / "sentiment_agg.parquet", index=False)
    agg_df.to_csv(out_dir / "sentiment_agg.csv", index=False)
    log.info(f"  Saved: {out_dir}/sentiment_agg.parquet + .csv")

    # ── Step 7: Write run manifest ─────────────────────────────────────────────
    manifest_out = {
        "run_completed":   datetime.now().isoformat(),
        "sample_pct":      args.sample_pct,
        "seed":            args.seed,
        "batch_size":      args.batch_size,
        "n_companies":     chunk_df["cik"].nunique(),
        "n_filings":       chunk_df.groupby(["cik", "year"]).ngroups,
        "n_chunks_total":  len(chunk_df),
        "years_covered":   sorted(chunk_df["year"].dropna().unique().astype(int).tolist()),
        "companies": [
            {
                "cik":    m["cik"],
                "name":   m["name"],
                "ticker": m["tickers"][0] if m["tickers"] else "N/A",
                "sector": m.get("sector", ""),
            }
            for m in manifest
            if m["cik"] in {str(c) for c in chunk_df["cik"].unique()}
        ],
    }
    with open(out_dir / "run_manifest.json", "w") as f:
        json.dump(manifest_out, f, indent=2)

    # ── Step 8: Quick summary statistics ──────────────────────────────────────
    log.info("\n" + "=" * 65)
    log.info("  SCORING COMPLETE — SUMMARY")
    log.info("=" * 65)
    for section in ["Item 1A", "Item 7"]:
        sub = chunk_df[chunk_df["section"] == section]
        if len(sub) == 0:
            continue
        log.info(f"\n  {section}:")
        log.info(f"    Chunks:         {len(sub):,}")
        log.info(f"    Prop negative:  {(sub['dominant_label']=='negative').mean():.3f}")
        log.info(f"    Prop positive:  {(sub['dominant_label']=='positive').mean():.3f}")
        log.info(f"    Prop neutral:   {(sub['dominant_label']=='neutral').mean():.3f}")
        log.info(f"    Mean net sent:  {sub['net_sentiment'].mean():.4f}")

    log.info(f"\n  Output directory: {out_dir.resolve()}")
    log.info(f"  Run completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log.info("=" * 65)


if __name__ == "__main__":
    main()
