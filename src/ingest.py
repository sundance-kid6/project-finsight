"""
Data Ingestion Pipeline for Project FinSight (Week 2 / Week 3 Preprocessing).
Streams, filters, and pre-processes financial filings from Hugging Face Hub.

Week 3 additions — three deterministic EDA-recommended preprocessing filters
applied to every sentence list before text assembly:
  1. Header Filtering  — drops sub-5-word section-header artefacts.
  2. Bullet Splitting  — splits run-on bulleted sentences into semantic blocks.
  3. Chunk Guard       — hard-caps every block at MAX_CHUNK_WORDS (150) words.

Author: Antigravity Pair Programmer
Date: June 15, 2026 (updated June 25, 2026)
"""

import os
import re
import json
import time
import argparse
import logging
import csv
from typing import Generator, Dict, Any, List, Optional
from datasets import load_dataset
from tqdm import tqdm

# Configure logging (defaults to WARNING to suppress verbose INFO logs)
logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("finsight.ingest")

# Define target portfolio
TARGET_PORTFOLIO = {
    "AAPL": "0000320193",
    "COST": "0000909832",
    "CVNA": "0001696480",
    "SAVE": "0001498710"
}
TARGET_CIKS = set(TARGET_PORTFOLIO.values())
TARGET_TICKERS = set(TARGET_PORTFOLIO.keys())

# Compiled Regular Expressions for sub-millisecond pattern matching
CIK_PATTERN = re.compile(r'^\d{10}$')
DATE_PATTERN = re.compile(r'^\d{4}-\d{2}-\d{2}$')

# Matches dollar values, ranges, and negative expressions in parentheses
# e.g., $10,000, $4.5 million, $500 billion, -$15,000, ($40.2 million), $5M, $10B
FINANCIAL_VALUE_PATTERN = re.compile(
    r'(?:[-\u2013\u2014(]?\s*\$\s*\d{1,3}(?:,\d{3})*(?:\.\d+)?\s*(?:million|billion|M|B)?\b\s*\)?)|(?:\b\d+(?:\.\d+)?\s*(?:million|billion)\s*dollars\b)',
    re.IGNORECASE
)

# ── Week 3: Deterministic Preprocessing Filter Constants ─────────────────────

# Filter 1 — Header Filtering
# Matches bare section-header strings that carry no semantic content.
# Patterns drawn directly from EDA audit findings (eda_report.md §Audit 3).
HEADER_PATTERNS: List[re.Pattern] = [
    re.compile(r'^ITEM\s+\d+[A-Z]?\.?$', re.IGNORECASE),           # e.g. "Item 7." / "ITEM 1A"
    re.compile(r'^See\s+["\u201c]?Item\s+\d+[A-Z]?\.?["\u201d]?$', re.IGNORECASE),  # e.g. 'See "Item 7."'
    re.compile(r'^Item\s+\d+[A-Z]?\s*[-\u2014]\s*\S+.*$', re.IGNORECASE),  # e.g. "Item 1B. Unresolved ..."
]

# Filter 2 — Bullet Splitting
# Matches bullet point delimiters found in corporate filings.
# Covers Unicode bullets, ASCII bullets, and numbered list markers: (1), (2) ...
BULLET_PATTERN = re.compile(
    r'(?:\s*[\u2022\u25cf\u25e6\u2023\u2043\u2219]\s*)'  # Unicode bullets: ●•◦‣⁃∙
    r'|(?:\s*\u25cf\s*)'                                   # ● heavy bullet
    r'|(?:\s*;\s*(?=\(\d+\)))'                            # semicolon before numbered item
    r'|(?:\s+\(\d{1,2}\)\s*)(?=\S)',                      # numbered: (1) (2) ... not at sentence start
    re.UNICODE
)

# Filter 3 — Chunk Guard
MAX_CHUNK_WORDS: int = 150  # Hard ceiling per semantic block (per EDA recommendation)


def _is_header(sentence: str) -> bool:
    """Returns True if the sentence is a low-value section header artefact."""
    return any(pat.match(sentence.strip()) for pat in HEADER_PATTERNS)


def _split_on_bullets(sentence: str) -> List[str]:
    """
    Splits a run-on bulleted sentence into individual semantic sub-blocks.
    Returns a list with at least one element (the original sentence if no
    bullet delimiters are found).
    """
    # Only attempt split on genuinely long sentences to avoid false positives
    if len(sentence.split()) < 40:
        return [sentence]
    parts = BULLET_PATTERN.split(sentence)
    # Strip whitespace and drop empty fragments produced by the split
    cleaned = [p.strip() for p in parts if p and p.strip()]
    return cleaned if cleaned else [sentence]


def _chunk_guard(block: str, max_words: int = MAX_CHUNK_WORDS) -> List[str]:
    """
    Enforces a hard word-count ceiling per block.
    Splits oversized blocks into consecutive sub-chunks of exactly max_words
    words each, preserving word boundaries (no mid-word truncation).
    """
    words = block.split()
    if len(words) <= max_words:
        return [block]
    return [
        " ".join(words[i:i + max_words])
        for i in range(0, len(words), max_words)
        if words[i:i + max_words]  # guard against trailing empty slice
    ]


def clean_sentences(
    sentences: List[str],
) -> tuple[List[str], dict]:
    """
    Applies the three-stage EDA-recommended preprocessing pipeline to a raw
    sentence list extracted from a filing section.

    Stages (executed in order):
      1. Header Filtering  — drop sentences < 5 words that match header regex.
      2. Bullet Splitting  — split long bulleted sentences into semantic blocks.
      3. Chunk Guard       — hard-cap each block at MAX_CHUNK_WORDS words.

    Returns:
      cleaned_blocks (List[str]) : final ordered list of clean text blocks.
      stats          (dict)      : filter audit counters for downstream logging.
    """
    stats = {
        "input_sentences": len(sentences),
        "headers_dropped": 0,
        "bullet_splits": 0,
        "chunks_generated": 0,
        "output_blocks": 0,
    }

    stage1: List[str] = []
    for sent in sentences:
        word_count = len(sent.split())
        # Stage 1: Header Filter
        if word_count < 5 and _is_header(sent):
            stats["headers_dropped"] += 1
            continue
        stage1.append(sent)

    stage2: List[str] = []
    for sent in stage1:
        # Stage 2: Bullet Splitting (only worthwhile on long sentences)
        parts = _split_on_bullets(sent)
        if len(parts) > 1:
            stats["bullet_splits"] += 1
        stage2.extend(parts)

    stage3: List[str] = []
    for block in stage2:
        # Stage 3: Chunk Guard
        sub_chunks = _chunk_guard(block)
        stats["chunks_generated"] += len(sub_chunks)
        stage3.extend(sub_chunks)

    stats["output_blocks"] = len(stage3)
    return stage3, stats

def download_with_retry(url: str, max_retries: int = 5, initial_delay: float = 1.0, silent: bool = True) -> Any:
    """
    Downloads dataset shards with exponential back-off and retry logic
    to mitigate network and rate-limit bottlenecks.
    """
    delay = initial_delay
    for attempt in range(1, max_retries + 1):
        try:
            if not silent:
                logger.info(f"Attempting to load shard stream (Attempt {attempt}/{max_retries}): {url}")
            # Use json format loader for streaming remote files
            dataset = load_dataset("json", data_files={"train": url}, split="train", streaming=True)
            # Trigger iterator initialization to verify connectivity
            iterator = iter(dataset)
            return iterator
        except Exception as e:
            logger.warning(f"Handshake or read timeout occurred on attempt {attempt}: {e}")
            if attempt == max_retries:
                logger.error(f"Failed to load dataset stream after {max_retries} attempts.")
                raise e
            time.sleep(delay)
            delay *= 2

def stream_and_filter_portfolio(
    shards: List[str],
    target_ciks: set,
    target_tickers: set,
    use_pbar: bool = True
) -> Generator[Dict[str, Any], None, None]:
    """
    Sequentially streams shards and yields matching target company documents.
    """
    shard_iterable = tqdm(shards, desc="Downloading & Ingesting SEC shards", unit="shard") if use_pbar else shards
    match_count = 0
    
    for shard_url in shard_iterable:
        try:
            if not use_pbar:
                logger.info(f"Attempting to load shard stream: {shard_url}")
            iterator = download_with_retry(shard_url, silent=use_pbar)
            for row in iterator:
                # Normalize CIK to 10 digits
                cik = row.get("cik", "").zfill(10)
                tickers = [t.upper() for t in row.get("tickers", [])]
                
                # Check for match against target portfolio
                is_match = (cik in target_ciks) or any(t in target_tickers for t in tickers)
                if is_match:
                    match_count += 1
                    if use_pbar:
                        shard_iterable.set_postfix({"matches": match_count})
                    else:
                        logger.info(f"MATCH FOUND: {row.get('name')} (CIK: {cik}, Tickers: {tickers})")
                    yield row
        except Exception as e:
            logger.error(f"Error streaming shard {shard_url}: {e}")

import datetime

def format_date(dt_val: Any) -> str:
    """
    Robust utility to standardize diverse datetime objects, epoch values,
    and string representations into the unified 'YYYY-MM-DD' ISO format.
    """
    if not dt_val:
        return ""
    if isinstance(dt_val, dict) and "$date" in dt_val:
        dt_val = dt_val["$date"]
    if isinstance(dt_val, (datetime.datetime, datetime.date)):
        return dt_val.strftime("%Y-%m-%d")
    
    dt_str = str(dt_val).strip()
    if dt_str.isdigit():
        try:
            if len(dt_str) == 8:
                return f"{dt_str[:4]}-{dt_str[4:6]}-{dt_str[6:]}"
            val = int(dt_str)
            if val > 10**11:  # epoch milliseconds
                val /= 1000.0
            return datetime.datetime.fromtimestamp(val, datetime.timezone.utc).strftime("%Y-%m-%d")
        except Exception:
            pass
    if len(dt_str) >= 10:
        return dt_str[:10]
    return dt_str

def process_filing(
    row: Dict[str, Any],
    start_year: Optional[int] = None,
    end_year: Optional[int] = None
) -> Dict[str, Any]:
    """
    Preprocesses the company document, validating metadata,
    extracting sections, and executing regex triage on sections.
    Supports filtering filing years.
    """
    cik = row.get("cik", "").zfill(10)
    name = row.get("name", "")
    tickers = row.get("tickers", [])
    
    # Metadata validation
    if not CIK_PATTERN.match(cik):
        logger.warning(f"Validation Warning: CIK '{cik}' for {name} does not match 10-digit format.")

    processed_filings = []
    
    for filing in row.get("filings", []):
        form_type = filing.get("form", "")
        # Only ingest 10-K filings as per system specification
        if form_type != "10-K":
            continue
            
        filing_date = format_date(filing.get("filingDate"))
        report_date = format_date(filing.get("reportDate"))
        acceptance_time = format_date(filing.get("acceptanceDateTime"))
        
        # Filter by year if specified
        if filing_date and len(filing_date) >= 4:
            try:
                filing_year = int(filing_date[:4])
                if start_year and filing_year < start_year:
                    continue
                if end_year and filing_year > end_year:
                    continue
            except ValueError:
                pass
            
        report = filing.get("report", {})
        
        # Extract Item 1A (Risk Factors) and Item 7 (MD&A)
        # Note: dataset keys are usually section_1A and section_7
        item_1a_sentences = report.get("section_1A", [])
        item_7_sentences = report.get("section_7", [])

        # ── Week 3: Apply deterministic preprocessing filters ─────────────
        item_1a_clean, item_1a_stats = clean_sentences(item_1a_sentences)
        item_7_clean,  item_7_stats  = clean_sentences(item_7_sentences)

        item_1a_text = " ".join(item_1a_clean).strip()
        item_7_text  = " ".join(item_7_clean).strip()
        
        # Execute Regex Property Triage
        t0 = time.perf_counter()
        
        # Extract financial matches in Item 1A
        item_1a_financials = []
        for match in FINANCIAL_VALUE_PATTERN.finditer(item_1a_text):
            item_1a_financials.append({
                "value": match.group(),
                "start": match.start(),
                "end": match.end()
            })
            
        # Extract financial matches in Item 7
        item_7_financials = []
        for match in FINANCIAL_VALUE_PATTERN.finditer(item_7_text):
            item_7_financials.append({
                "value": match.group(),
                "start": match.start(),
                "end": match.end()
            })
            
        t_triage_ms = (time.perf_counter() - t0) * 1000.0
        logger.debug(f"Regex sweep executed in {t_triage_ms:.3f} ms for {name} ({filing_date})")
        
        processed_filings.append({
            "filing_date": filing_date,
            "report_date": report_date,
            "acceptance_time": acceptance_time,
            "form": form_type,
            "item_1a": {
                "text": item_1a_text,
                "token_count": len(item_1a_text.split()),
                "financial_extractions": item_1a_financials,
                "preprocessing_stats": item_1a_stats,
            },
            "item_7": {
                "text": item_7_text,
                "token_count": len(item_7_text.split()),
                "financial_extractions": item_7_financials,
                "preprocessing_stats": item_7_stats,
            },
            "metrics": {
                "regex_triage_time_ms": t_triage_ms
            }
        })
        
    return {
        "cik": cik,
        "name": name,
        "tickers": tickers,
        "entity_type": row.get("entityType", ""),
        "sic": row.get("sic", ""),
        "state_of_incorporation": row.get("stateOfIncorporation", ""),
        "filings": processed_filings
    }

def get_memory_usage_mb() -> float:
    """
    Returns the current process memory (RSS) usage in Megabytes.
    Uses cross-platform imports to support Windows and Linux environments.
    """
    try:
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / (1024 * 1024)
    except ImportError:
        pass
    
    try:
        import resource
        # maxrss is in KB on Linux
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except (ImportError, AttributeError):
        pass
        
    try:
        import ctypes
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        process_counters = PROCESS_MEMORY_COUNTERS()
        process_counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(process_counters), ctypes.sizeof(process_counters)):
            return process_counters.WorkingSetSize / (1024 * 1024)
    except Exception:
        pass
        
    return 0.0

def main():
    parser = argparse.ArgumentParser(description="FinSight Stream Ingestion & Regex Triage")
    parser.add_argument("--size", type=str, choices=["small", "large"], default="small",
                        help="Dataset size split to process (default: small)")
    parser.add_argument("--split", type=str, choices=["train", "test", "validate"], default="train",
                        help="Dataset split to process (default: train)")
    parser.add_argument("--output", type=str, default="data/interim/ingested_filings.jsonl",
                        help="Path to write processed JSONL output")
    parser.add_argument("--tickers", type=str, default="",
                        help="Comma-separated list of tickers to filter (e.g. AAPL,CVNA)")
    parser.add_argument("--ciks", type=str, default="",
                        help="Comma-separated list of CIKs to filter (e.g. 0000320193)")
    parser.add_argument("--start-year", type=int, default=2012,
                        help="Minimum filing year to ingest (inclusive)")
    parser.add_argument("--end-year", type=int, default=None,
                        help="Maximum filing year to ingest (inclusive)")
    parser.add_argument("--portfolio-csv", type=str, default=None,
                        help="Path to CSV containing company portfolio (columns: CIK, Ticker)")
    parser.add_argument("--member-overlap-start", type=int, default=None,
                        help="Filter portfolio CSV: keep CIKs whose S&P 500 membership overlaps on or after "
                             "this year (inclusive). Reads MbrStartDt/MbrEndDt columns in M/D/YYYY format.")
    parser.add_argument("--member-overlap-end", type=int, default=None,
                        help="Filter portfolio CSV: keep CIKs whose S&P 500 membership overlaps on or before "
                             "this year (inclusive).")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose logging output (disables progress bar layout)")
    args = parser.parse_args()
    
    # Process portfolio overrides
    target_ciks = TARGET_CIKS
    target_tickers = TARGET_TICKERS
    
    if args.portfolio_csv:
        if not os.path.exists(args.portfolio_csv):
            raise FileNotFoundError(f"Portfolio CSV not found at: {args.portfolio_csv}")
        csv_ciks = set()
        csv_tickers = set()
        use_date_filter = (
            args.member_overlap_start is not None or args.member_overlap_end is not None
        )
        filter_start = args.member_overlap_start if args.member_overlap_start is not None else 0
        filter_end   = args.member_overlap_end   if args.member_overlap_end   is not None else 9999
        skipped_by_date = 0

        with open(args.portfolio_csv, mode="r", encoding="utf-8-sig") as f_csv:
            reader = csv.DictReader(f_csv)
            for row in reader:
                row_lower = {k.strip().lower(): v.strip() for k, v in row.items() if k is not None}

                # ── Date-overlap filter (for sp500_hist_cik.csv style CSVs) ──────────
                # Columns: MbrStartDt / MbrEndDt in M/D/YYYY format.
                # A row passes if its membership period overlaps [filter_start, filter_end]:
                #   mbr_start_year <= filter_end  AND  mbr_end_year >= filter_start
                if use_date_filter:
                    mbr_start_str = row_lower.get("mbrstartdt", "")
                    mbr_end_str   = row_lower.get("mbrenddt",   "")
                    try:
                        mbr_start_year = int(mbr_start_str.rsplit("/", 1)[-1]) if mbr_start_str else 0
                        mbr_end_year   = int(mbr_end_str.rsplit("/",   1)[-1]) if mbr_end_str   else 9999
                    except (ValueError, IndexError):
                        mbr_start_year, mbr_end_year = 0, 9999

                    if not (mbr_start_year <= filter_end and mbr_end_year >= filter_start):
                        skipped_by_date += 1
                        continue

                cik_val    = row_lower.get("cik")
                ticker_val = row_lower.get("ticker")
                if cik_val:
                    csv_ciks.add(cik_val.zfill(10))
                if ticker_val:
                    csv_tickers.add(ticker_val.upper())

        if use_date_filter:
            logger.warning(
                f"Date-overlap filter [{filter_start}\u2013{filter_end}]: "
                f"{len(csv_ciks)} unique CIKs retained, {skipped_by_date} rows skipped."
            )
        if not csv_ciks and not csv_tickers:
            logger.warning(f"No valid CIKs or Tickers found in {args.portfolio_csv}")
        else:
            target_ciks    = csv_ciks
            target_tickers = csv_tickers
            
    if args.ciks:
        target_ciks = {cik.strip().zfill(10) for cik in args.ciks.split(",") if cik.strip()}
    if args.tickers:
        target_tickers = {ticker.strip().upper() for ticker in args.tickers.split(",") if ticker.strip()}
        
    # Configure logging level based on verbose override
    if args.verbose:
        logging.getLogger().setLevel(logging.INFO)
        use_pbar = False
    else:
        logging.getLogger().setLevel(logging.WARNING)
        use_pbar = True
        
    # Construct shard URLs
    base_url = "https://huggingface.co/datasets/khaihernlow/financial-reports-sec/resolve/main"
    shards = [
        f"{base_url}/data/{args.size}/{args.split}/shard_{i}.jsonl"
        for i in range(10)
    ]
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    if args.verbose:
        logger.info(f"Starting ingestion pipeline.")
        logger.info(f"Target Tickers: {list(target_tickers)}")
        logger.info(f"Target CIKs: {list(target_ciks)}")
        logger.info(f"Filing Year Limit: {args.start_year or 'Any'} to {args.end_year or 'Any'}")
        logger.info(f"Reading from {args.size}/{args.split} split. Output: {args.output}")
    else:
        print(f"Starting Ingestion Pipeline for tickers: {', '.join(target_tickers)}")
    
    start_time = time.time()
    match_count = 0
    total_filings_count = 0
    
    with open(args.output, "w", encoding="utf-8") as f:
        for raw_company in stream_and_filter_portfolio(shards, target_ciks, target_tickers, use_pbar=use_pbar):
            processed_company = process_filing(raw_company, start_year=args.start_year, end_year=args.end_year)
            if processed_company["filings"]:
                f.write(json.dumps(processed_company, ensure_ascii=False) + "\n")
                f.flush()
                match_count += 1
                total_filings_count += len(processed_company["filings"])
                if args.verbose:
                    logger.info(
                        f"Processed {processed_company['name']} "
                        f"({len(processed_company['filings'])} filings). "
                        f"Memory usage: {get_memory_usage_mb():.1f} MB"
                    )
                
    elapsed_time = time.time() - start_time
    
    # Print clean completion report always
    print("\n" + "="*50)
    print("INGESTION COMPLETION REPORT")
    print("="*50)
    print(f"Elapsed Time:            {elapsed_time:.2f} seconds")
    print(f"Total Companies Logged:  {match_count}")
    print(f"Total 10-K Filings:      {total_filings_count}")
    print(f"Ingestion Throughput:    {total_filings_count / (elapsed_time + 1e-9):.2f} filings/sec")
    print(f"Final RAM Footprint:     {get_memory_usage_mb():.1f} MB")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()
