"""
Project FinSight — Post-Ingestion Preprocessing Script (Week 3 Patch)
=====================================================================
Reads existing JSONL ingestion files from disk, applies a corrected and
hardened three-stage deterministic preprocessing pipeline to the TEXT
FIELD of each filing section, then writes a validated clean output file.

ROOT-CAUSE CONTEXT (from targeted_eda_report.md + diagnose_violations.py):
  1. Header Filtering   — The original ingest.py filter is correct. The 6
     reported "violations" were spaCy sentencizer artefacts in the EDA
     validator, NOT surviving headers in the data.

  2. Chunk Guard        — Two failure patterns identified in SAVE filings:
       A. Semicolon-delimited colon-enum lists (e.g. "obligations could:
          ... ; limit our ability ... ; make it more difficult ...").
          These contain NO bullet characters, so BULLET_PATTERN never
          fires. The sentence is already joined text >150 words.
       B. Glossary blocks: "GLOSSARY OF AIRLINE TERMS ... 'Term' means ..."
          joined as one massive monolithic block without any delimiter.

  Root cause of both: _chunk_guard() in ingest.py is applied to individual
  SENTENCES from the raw HuggingFace sentence array. By the time those
  sentences are joined with " ".join(), adjacent short sentences produce
  combined text that re-exceeds 150 words. This script re-applies chunk
  guard at the JOINED-TEXT level, working on a sliding window over words.

STRATEGY:
  1. Re-apply Header Filter on the token-split text (catch any surviving
     artefacts). Uses a broadened pattern that catches multi-word headers
     (e.g. "ITEM 7A. Quantitative...") that exceed the <5-word guard.
  2. Extend Bullet Splitting to handle semicolon-enumerated colon-lists:
       "X could: ... ; Y; Z" → split at every "; " after a colon.
  3. Apply a Text-Level Chunk Guard: after joining, split the entire joined
     text into word-windowed chunks of MAX_CHUNK_WORDS using a sentence-
     boundary-aware splitter (respects period+space boundaries where
     possible, falls back to hard word count when no boundary found).

USAGE:
  # Run from within the container:
  docker compose exec -T app python preprocess_ingested_filings.py

  # Or directly if running locally with all deps:
  python preprocess_ingested_filings.py [--input PATH] [--output PATH]

OUTPUT:
  data/interim/ingested_filings_clean.jsonl
"""

import os
import re
import json
import argparse
import logging
from typing import List, Tuple, Dict, Any

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("finsight.preprocess")

# ── Constants ─────────────────────────────────────────────────────────────────
MAX_CHUNK_WORDS: int = 150  # Hard ceiling per semantic block

# ── Pattern Library ──────────────────────────────────────────────────────────

# Filter 1A — Strict header match (matches the FULL string)
STRICT_HEADER_PATTERNS: List[re.Pattern] = [
    re.compile(r'^ITEM\s+\d+[A-Z]?\.?$', re.IGNORECASE),
    re.compile(r'^See\s+["\u201c]?Item\s+\d+[A-Z]?\.?["\u201d]?$', re.IGNORECASE),
    re.compile(r'^Item\s+\d+[A-Z]?\s*[-\u2014]\s*\S+.*$', re.IGNORECASE),
]

# Filter 1B — Broadened: catches multi-word header sentences that BEGIN with
# "ITEM N" or "See Item N" regardless of word count (e.g. "ITEM 7A. Quantitative
# and Qualitative Disclosures About Market Risk" is a section title, not prose).
BROAD_HEADER_PATTERN = re.compile(
    r'^(ITEM\s+\d+[A-Z]?\.\s*[A-Z][A-Za-z\s]+|See\s+Item\s+\d+[A-Z]?\.?\s*$)',
    re.IGNORECASE
)

# Filter 2A — Original bullet pattern (Unicode + numbered items)
BULLET_PATTERN = re.compile(
    r'(?:\s*[\u2022\u25cf\u25e6\u2023\u2043\u2219]\s*)'   # Unicode bullets ●•◦‣⁃∙
    r'|(?:\s*\u25cf\s*)'                                    # ● heavy bullet (duplicate guard)
    r'|(?:\s*;\s*(?=\(\d+\)))'                             # semicolon before (1)(2)
    r'|(?:\s+\(\d{1,2}\)\s*)(?=\S)',                       # numbered: (1) (2)
    re.UNICODE
)

# Filter 2B — NEW: Semicolon-delimited colon-enumeration pattern.
# Catches patterns like: "X: A, B; C, D; E, F" where the colon introduces
# a list and semicolons separate list items. Only fires when the sentence
# has >= 40 words to avoid false splits on short sentences.
COLON_SEMICOLON_LIST_PATTERN = re.compile(
    r'(?<=\w):\s+(?=\w)',  # colon followed by word (start of enumeration)
)

# Filter 3 — Sentence-boundary aware splitter for text-level chunk guard.
# Splits on ". " followed by an uppercase letter (end of a sentence),
# or "; " when inside an enumeration, as a secondary split point.
SENTENCE_BOUNDARY_PATTERN = re.compile(
    r'(?<=[.!?])\s+(?=[A-Z\(\"])'   # Period/bang/? + space + Capital
)


# ── Stage 1: Header Filtering ─────────────────────────────────────────────────

def _is_strict_header(sentence: str) -> bool:
    """Returns True if the sentence fully matches a known header pattern."""
    return any(p.match(sentence.strip()) for p in STRICT_HEADER_PATTERNS)


def _is_broad_header(sentence: str) -> bool:
    """
    Returns True if the sentence BEGINS with a header prefix (e.g.
    'ITEM 7A. Quantitative...'). This catches multi-word section titles
    that were NOT dropped by the <5-word guard in ingest.py.
    """
    return bool(BROAD_HEADER_PATTERN.match(sentence.strip()))


def filter_headers(sentences: List[str]) -> Tuple[List[str], int]:
    """
    Stage 1: Drop header artefacts from a list of text sentences.
    Applies both strict (<5 words + pattern match) and broad (starts-with
    header prefix) rules.

    Returns:
        (filtered_sentences, count_dropped)
    """
    filtered = []
    dropped = 0
    for sent in sentences:
        word_count = len(sent.split())
        if word_count < 5 and _is_strict_header(sent):
            dropped += 1
            continue
        if _is_broad_header(sent):
            dropped += 1
            continue
        filtered.append(sent)
    return filtered, dropped


# ── Stage 2: Bullet + Colon-List Splitting ────────────────────────────────────

def _split_on_bullets(sentence: str) -> List[str]:
    """
    Original bullet splitter: handles Unicode bullets and (N) numbered items.
    Only activates on sentences >= 40 words to avoid false positives.
    """
    if len(sentence.split()) < 40:
        return [sentence]
    parts = BULLET_PATTERN.split(sentence)
    cleaned = [p.strip() for p in parts if p and p.strip()]
    return cleaned if len(cleaned) > 1 else [sentence]


def _split_colon_semicolon_list(sentence: str) -> List[str]:
    """
    NEW: Splits semicolon-delimited colon-enum sentences.

    Pattern: "Preamble clause: item A; item B; item C; item D"
    Strategy:
      1. Detect if the sentence contains a colon followed by >=2 semicolons
         (a reliable signal of an enumerated list structure).
      2. If detected, split at the colon to extract the preamble.
      3. Split the remainder on semicolons to produce individual items.
      4. Prepend the preamble context to each item for downstream readability.
    Only activates on sentences >= 40 words.
    """
    if len(sentence.split()) < 40:
        return [sentence]

    colon_match = COLON_SEMICOLON_LIST_PATTERN.search(sentence)
    if not colon_match:
        return [sentence]

    # Count semicolons after the colon — need >=2 to justify a split
    colon_pos = colon_match.start()
    tail = sentence[colon_pos + 1:]
    semicolon_count = tail.count(';')
    if semicolon_count < 2:
        return [sentence]

    # Split at first colon into preamble + enumeration body
    preamble = sentence[:colon_pos].strip()
    body = tail.strip()

    # Split body on semicolons
    items = [item.strip() for item in body.split(';') if item.strip()]
    if len(items) <= 1:
        return [sentence]

    # Reconstruct: each item prefixed with preamble context
    results = []
    for item in items:
        if item:
            chunk = f"{preamble}: {item}" if preamble else item
            results.append(chunk)

    return results if len(results) > 1 else [sentence]


def split_sentences(sentences: List[str]) -> Tuple[List[str], int, int]:
    """
    Stage 2: Apply bullet splitting and colon-list splitting to a sentence list.

    Returns:
        (split_sentences, bullet_splits, colon_splits)
    """
    result = []
    bullet_splits = 0
    colon_splits = 0

    for sent in sentences:
        # Try bullet split first
        parts = _split_on_bullets(sent)
        if len(parts) > 1:
            bullet_splits += 1
            result.extend(parts)
            continue

        # Try colon-semicolon split
        parts = _split_colon_semicolon_list(sent)
        if len(parts) > 1:
            colon_splits += 1
            result.extend(parts)
            continue

        result.append(sent)

    return result, bullet_splits, colon_splits


# ── Stage 3: Text-Level Chunk Guard ───────────────────────────────────────────

def _chunk_guard_sentence(block: str, max_words: int = MAX_CHUNK_WORDS) -> List[str]:
    """
    Per-block hard word-count ceiling (original logic from ingest.py).
    Splits oversized blocks into consecutive sub-chunks of max_words.
    """
    words = block.split()
    if len(words) <= max_words:
        return [block]
    return [
        " ".join(words[i:i + max_words])
        for i in range(0, len(words), max_words)
        if words[i:i + max_words]
    ]


def apply_text_level_chunk_guard(text: str, max_words: int = MAX_CHUNK_WORDS) -> Tuple[str, int]:
    """
    NEW: Post-join text-level chunk guard.

    The original chunk guard ran on individual raw sentences before they were
    joined. After joining, adjacent sentences can combine into blocks exceeding
    max_words. This function:
      1. Attempts to split the joined text at sentence boundaries (period+space
         followed by a capital letter) to produce natural sentence units.
      2. Groups those units into chunks that respect the max_words ceiling by
         accumulating sentences greedily until the ceiling would be breached.
      3. Applies the word-count splitter as a final backstop on any single
         sentence that still exceeds max_words (e.g. glossary entries).

    Returns:
        (rechunked_text, extra_chunks_created)
    """
    if len(text.split()) <= max_words:
        return text, 0

    # Step 1: split into natural sentences
    sentences = SENTENCE_BOUNDARY_PATTERN.split(text)
    sentences = [s.strip() for s in sentences if s.strip()]

    # Step 2: apply hard word cap to each individual sentence (backstop)
    atomic_blocks: List[str] = []
    for sent in sentences:
        atomic_blocks.extend(_chunk_guard_sentence(sent, max_words))

    # Step 3: greedy accumulation into max_words chunks
    chunks: List[str] = []
    current_words: List[str] = []

    for block in atomic_blocks:
        block_words = block.split()
        if len(current_words) + len(block_words) <= max_words:
            current_words.extend(block_words)
        else:
            if current_words:
                chunks.append(" ".join(current_words))
            # If block itself exceeds max_words (already handled above, but guard)
            if len(block_words) > max_words:
                sub = _chunk_guard_sentence(block, max_words)
                chunks.extend(sub[:-1])
                current_words = sub[-1].split() if sub else []
            else:
                current_words = block_words

    if current_words:
        chunks.append(" ".join(current_words))

    extra_chunks = max(0, len(chunks) - 1)
    return " [CHUNK_BOUNDARY] ".join(chunks), extra_chunks


# ── Full Pipeline ─────────────────────────────────────────────────────────────

def preprocess_section(section_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Applies the three corrected preprocessing stages to a single filing section
    (item_1a or item_7). Works on the already-joined 'text' field of the
    existing ingested JSONL record.

    Pipeline:
      Stage 1 → Header Filter (strict + broad)
      Stage 2 → Bullet + Colon-List Split
      Stage 3 → Per-block Chunk Guard + Text-Level Chunk Guard
    """
    text = section_data.get("text", "")
    original_stats = section_data.get("preprocessing_stats", {})

    if not text:
        return {**section_data, "preprocessing_stats_v2": {
            "stage": "skipped (empty text)",
            "headers_dropped_v2": 0,
            "colon_splits_v2": 0,
            "text_level_chunks_v2": 0,
        }}

    # Reconstruct approximate sentence list from the joined text
    # using the sentence-boundary splitter
    sentences = SENTENCE_BOUNDARY_PATTERN.split(text)
    sentences = [s.strip() for s in sentences if s.strip()]

    # Stage 1: Header Filtering (hardened)
    filtered, headers_dropped = filter_headers(sentences)

    # Stage 2: Bullet + Colon-List Splitting
    split, bullet_splits, colon_splits = split_sentences(filtered)

    # Stage 3a: Per-block chunk guard
    chunked: List[str] = []
    for blk in split:
        chunked.extend(_chunk_guard_sentence(blk))

    # Rejoin into text
    rejoined = " ".join(chunked)

    # Stage 3b: Text-level chunk guard (new)
    final_text, extra_chunks = apply_text_level_chunk_guard(rejoined)

    stats_v2 = {
        "original_output_blocks": original_stats.get("output_blocks", 0),
        "headers_dropped_v2": headers_dropped,
        "bullet_splits_v2": bullet_splits,
        "colon_splits_v2": colon_splits,
        "text_level_extra_chunks_v2": extra_chunks,
        "max_approx_block_words": max(
            (len(ch.split()) for ch in final_text.split(" [CHUNK_BOUNDARY] ")),
            default=0
        ),
    }

    return {
        **section_data,
        "text": final_text,
        "token_count": len(final_text.split()),
        "preprocessing_stats_v2": stats_v2,
    }


# ── Validation ────────────────────────────────────────────────────────────────

def validate_output(companies: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Post-processing validation pass. Verifies:
      1. No surviving strict header artefacts remain in the text.
      2. No CHUNK_BOUNDARY-free block exceeds MAX_CHUNK_WORDS words
         (i.e., each chunk within [CHUNK_BOUNDARY]-delimited text <= 150 words).
      3. All text fields are non-empty where the original had content.
    Returns a validation summary dict.
    """
    header_violations = []
    chunk_violations  = []
    empty_text_filings = 0

    for comp in companies:
        ticker = (comp.get("tickers") or [comp.get("name", "?")])[0]
        for filing in comp.get("filings", []):
            f_date = filing.get("filing_date", "?")
            for sec_name in ["item_1a", "item_7"]:
                sec = filing.get(sec_name, {})
                text = sec.get("text", "")
                original_stats = sec.get("preprocessing_stats", {})

                if not text and original_stats.get("output_blocks", 0) > 0:
                    empty_text_filings += 1
                    continue

                if not text:
                    continue

                # Check each chunk for oversized blocks
                chunks = text.split(" [CHUNK_BOUNDARY] ")
                for i, chunk in enumerate(chunks):
                    chunk_words = len(chunk.split())
                    if chunk_words > MAX_CHUNK_WORDS:
                        chunk_violations.append({
                            "ticker": ticker, "date": f_date,
                            "section": sec_name, "chunk_index": i,
                            "word_count": chunk_words,
                            "sample": " ".join(chunk.split()[:15]) + "..."
                        })

                # Check for surviving strict headers
                for frag in re.split(r'\.\s+', text):
                    frag = frag.strip()
                    if len(frag.split()) < 5 and _is_strict_header(frag):
                        header_violations.append({
                            "ticker": ticker, "date": f_date,
                            "section": sec_name, "text": frag
                        })

    return {
        "chunk_violations": chunk_violations,
        "header_violations": header_violations,
        "empty_text_filings": empty_text_filings,
        "chunk_violations_count": len(chunk_violations),
        "header_violations_count": len(header_violations),
        "passed": len(chunk_violations) == 0 and len(header_violations) == 0,
    }


# ── Main Entry Point ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Project FinSight — Post-ingestion preprocessing patch"
    )
    parser.add_argument(
        "--input", nargs="+",
        default=[
            "data/interim/ingested_filings.jsonl",
            "data/interim/cvna_filings.jsonl",
        ],
        help="One or more JSONL input file paths (default: ingested + cvna)"
    )
    parser.add_argument(
        "--output",
        default="data/interim/ingested_filings_clean.jsonl",
        help="Path for the cleaned output JSONL file"
    )
    parser.add_argument(
        "--skip-validation", action="store_true",
        help="Skip post-processing validation pass"
    )
    args = parser.parse_args()

    # Load all input files
    companies: List[Dict[str, Any]] = []
    for path in args.input:
        if not os.path.exists(path):
            log.warning(f"Input file not found, skipping: {path}")
            continue
        log.info(f"Loading: {path}")
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    companies.append(json.loads(line))

    if not companies:
        log.error("No company records loaded. Aborting.")
        return

    log.info(f"Loaded {len(companies)} company objects.")

    # Run preprocessing
    total_filings = 0
    total_headers_dropped = 0
    total_colon_splits = 0
    total_extra_chunks = 0

    cleaned_companies: List[Dict[str, Any]] = []
    for comp in companies:
        ticker = (comp.get("tickers") or [comp.get("name", "?")])[0]
        cleaned_filings = []

        for filing in comp.get("filings", []):
            cleaned_filing = dict(filing)
            for sec_name in ["item_1a", "item_7"]:
                if sec_name in filing:
                    cleaned_sec = preprocess_section(filing[sec_name])
                    cleaned_filing[sec_name] = cleaned_sec
                    v2 = cleaned_sec.get("preprocessing_stats_v2", {})
                    total_headers_dropped += v2.get("headers_dropped_v2", 0)
                    total_colon_splits    += v2.get("colon_splits_v2", 0)
                    total_extra_chunks    += v2.get("text_level_extra_chunks_v2", 0)
            cleaned_filings.append(cleaned_filing)
            total_filings += 1

        cleaned_comp = {**comp, "filings": cleaned_filings}
        cleaned_companies.append(cleaned_comp)
        log.info(f"  Processed: {ticker} ({len(cleaned_filings)} filings)")

    # Write output
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for comp in cleaned_companies:
            f.write(json.dumps(comp, ensure_ascii=False) + "\n")

    log.info(f"Clean output written to: {args.output}")

    # ── Validation Pass ───────────────────────────────────────────────────────
    if not args.skip_validation:
        log.info("Running post-processing validation pass...")
        validation = validate_output(cleaned_companies)

        print("\n" + "=" * 60)
        print("PREPROCESSING VALIDATION REPORT")
        print("=" * 60)
        print(f"Total Filings Processed:       {total_filings}")
        print(f"Headers Dropped (v2):          {total_headers_dropped}")
        print(f"Colon-List Splits (new):       {total_colon_splits}")
        print(f"Extra Text-Level Chunks (new): {total_extra_chunks}")
        print("-" * 60)
        print(f"Chunk Guard Violations:        {validation['chunk_violations_count']}")
        print(f"Header Violations:             {validation['header_violations_count']}")
        print(f"Empty Text Filings:            {validation['empty_text_filings']}")
        print("-" * 60)
        status = "PASSED" if validation["passed"] else "FAILED"
        print(f"Overall Validation Status:     {status}")
        print("=" * 60)

        if validation["chunk_violations"]:
            print("\nRemaining chunk violations:")
            for v in validation["chunk_violations"][:10]:
                print(f"  [{v['ticker']} {v['date']} {v['section']}] chunk#{v['chunk_index']} ({v['word_count']}w): {v['sample']}")

        if validation["header_violations"]:
            print("\nRemaining header violations:")
            for v in validation["header_violations"][:10]:
                print(f"  [{v['ticker']} {v['date']} {v['section']}]: \"{v['text']}\"")

        if validation["passed"]:
            print("\nAll cleaning constraints verified. Dataset is ready for Sentiment Modeling and KG Construction.")
        else:
            print("\nSome violations remain — review the list above before proceeding.")

        print(f"\nOutput file: {args.output}")


if __name__ == "__main__":
    main()
