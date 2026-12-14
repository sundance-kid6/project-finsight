"""
Project FinSight — JSONL Deduplication Script
==============================================
Root Cause (confirmed by audit_duplicates.py):
  The clean JSONL file contains 6 top-level company objects but only 3 unique
  CIKs. The duplication arose because preprocess_ingested_filings.py loaded
  TWO source files:
    1. data/interim/ingested_filings.jsonl   — large-split ingest (1994–2021)
    2. data/interim/cvna_filings.jsonl       — older 3-year ingest (2018–2020)

  Both files contain records for SAVE, COST, and AAPL. The 2018–2020 filings
  appear in BOTH sources, producing exact filing-date duplicates per company.

Deduplication Strategy:
  1. Group all JSONL lines by CIK (canonical unique company identifier).
  2. For each CIK group, MERGE all filings into a single record by:
       a. Collecting all filings across every duplicate line for that CIK.
       b. Deduplicating at the FILING level using (filing_date, form) as the
          compound key — keeping the version from the LARGER source (most
          filings) to prefer the richer dataset.
       c. Sorting the final merged filing list chronologically.
  3. Write one JSONL line per unique CIK to the output file.
  4. Run a validation pass confirming zero duplicate CIKs and zero duplicate
     (CIK, filing_date, form) triplets in the output.

Usage:
  docker compose exec -T app python deduplicate_filings.py
  # or:
  python deduplicate_filings.py [--input PATH] [--output PATH]
"""

import os
import json
import argparse
import logging
from collections import defaultdict
from typing import Dict, Any, List, Tuple

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger("finsight.dedup")


# ── Helpers ───────────────────────────────────────────────────────────────────

def filing_key(filing: Dict[str, Any]) -> Tuple[str, str]:
    """Compound key uniquely identifying a single 10-K filing."""
    return (filing.get("filing_date", ""), filing.get("form", ""))


def merge_company_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Merges multiple JSONL lines that share the same CIK into one canonical
    company record.

    Strategy:
      - Use the metadata (name, tickers, entity_type, sic,
        state_of_incorporation) from the record with the MOST filings
        (the richer source).
      - Merge ALL filings from all duplicate lines into a single list,
        deduplicating by (filing_date, form) compound key.
      - When two filings share the same key, keep the one from the record
        with MORE total filings (i.e. the large-split ingest), as it was
        processed with the updated preprocessing pipeline.
      - Sort the final filing list by filing_date ascending.
    """
    if len(records) == 1:
        return records[0]

    # Sort so the record with most filings comes first (preferred source)
    records_sorted = sorted(records, key=lambda r: len(r.get("filings", [])), reverse=True)

    # Base metadata from the richest record
    merged = {k: v for k, v in records_sorted[0].items() if k != "filings"}

    # Merge filings — deduplicate by (filing_date, form)
    seen_keys: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for rec in records_sorted:
        for filing in rec.get("filings", []):
            key = filing_key(filing)
            if key not in seen_keys:
                # First time seeing this key — record it (comes from richest source first)
                seen_keys[key] = filing

    # Sort chronologically
    merged_filings = sorted(seen_keys.values(), key=lambda f: f.get("filing_date", ""))
    merged["filings"] = merged_filings
    return merged


# ── Validation ────────────────────────────────────────────────────────────────

def validate_deduplication(companies: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Verifies the output satisfies all deduplication constraints:
      1. Every CIK appears exactly once.
      2. Within each company, every (filing_date, form) pair is unique.
      3. All records have a non-empty CIK.
    """
    cik_counts: Dict[str, int] = defaultdict(int)
    duplicate_ciks: List[str] = []
    filing_key_violations: List[Dict[str, Any]] = []
    missing_cik_lines: List[int] = []

    for i, comp in enumerate(companies):
        cik = comp.get("cik", "")
        if not cik:
            missing_cik_lines.append(i + 1)
        cik_counts[cik] += 1

        # Check for filing-level duplicates within this company record
        seen_keys: Dict[Tuple[str, str], int] = defaultdict(int)
        for filing in comp.get("filings", []):
            fk = filing_key(filing)
            seen_keys[fk] += 1

        for fk, count in seen_keys.items():
            if count > 1:
                filing_key_violations.append({
                    "cik": cik,
                    "filing_date": fk[0],
                    "form": fk[1],
                    "count": count,
                })

    for cik, count in cik_counts.items():
        if count > 1:
            duplicate_ciks.append(cik)

    passed = (
        len(duplicate_ciks) == 0
        and len(filing_key_violations) == 0
        and len(missing_cik_lines) == 0
    )

    return {
        "passed": passed,
        "unique_ciks": len(cik_counts),
        "duplicate_ciks": duplicate_ciks,
        "filing_key_violations": filing_key_violations,
        "missing_cik_lines": missing_cik_lines,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Project FinSight — JSONL Deduplication Script"
    )
    parser.add_argument(
        "--input",
        default="data/interim/ingested_filings_clean.jsonl",
        help="Path to the JSONL file to deduplicate (default: ingested_filings_clean.jsonl)"
    )
    parser.add_argument(
        "--output",
        default="data/interim/ingested_filings_deduped.jsonl",
        help="Path for the deduplicated output JSONL (default: ingested_filings_deduped.jsonl)"
    )
    args = parser.parse_args()

    if not os.path.exists(args.input):
        log.error(f"Input file not found: {args.input}")
        return

    # ── Load ─────────────────────────────────────────────────────────────────
    log.info(f"Loading: {args.input}")
    raw_records: List[Dict[str, Any]] = []
    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                raw_records.append(json.loads(line))

    total_input_lines = len(raw_records)
    log.info(f"Total JSONL lines loaded: {total_input_lines}")

    # ── Group by CIK ─────────────────────────────────────────────────────────
    by_cik: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for rec in raw_records:
        cik = rec.get("cik", "MISSING")
        by_cik[cik].append(rec)

    total_unique_ciks = len(by_cik)
    duplicated_ciks = {cik: recs for cik, recs in by_cik.items() if len(recs) > 1}

    # ── Report duplication findings ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DUPLICATION AUDIT REPORT")
    print("=" * 60)
    print(f"  Input file:              {args.input}")
    print(f"  Total JSONL lines:       {total_input_lines}")
    print(f"  Unique CIKs found:       {total_unique_ciks}")
    print(f"  CIKs with duplicates:    {len(duplicated_ciks)}")

    if duplicated_ciks:
        print("\n  Duplicate CIK Details:")
        print(f"  {'CIK':<14} {'Ticker':<8} {'Lines':<6} {'Filings per line':<25} {'Root Cause'}")
        print("  " + "-" * 75)
        for cik, recs in sorted(duplicated_ciks.items()):
            ticker = (recs[0].get("tickers") or ["?"])[0]
            filing_counts = [len(r.get("filings", [])) for r in recs]
            # Determine date ranges per record
            date_ranges = []
            for r in recs:
                dates = sorted(f.get("filing_date", "")[:4] for f in r.get("filings", []) if f.get("filing_date"))
                date_ranges.append(f"{dates[0]}–{dates[-1]}" if dates else "?")
            # Count duplicated filing dates
            all_dates = [f.get("filing_date", "") for r in recs for f in r.get("filings", [])]
            duped_dates = len(all_dates) - len(set(all_dates))
            print(
                f"  {cik:<14} {ticker:<8} {len(recs):<6} "
                f"{str(filing_counts):<25} "
                f"Overlapping filings: {duped_dates} | Ranges: {date_ranges}"
            )

    print("\n  Root Cause Summary:")
    print("  The clean JSONL was produced by preprocess_ingested_filings.py")
    print("  which loaded BOTH:")
    print("    (1) ingested_filings.jsonl  — large-split ingest (full history)")
    print("    (2) cvna_filings.jsonl      — older 3-year ingest (2018–2020)")
    print("  Both files contain records for the same CIKs. The 2018–2020")
    print("  filings appear in both sources, creating exact duplicate entries.")

    # ── Merge & Deduplicate ───────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DEDUPLICATION EXECUTION")
    print("=" * 60)

    deduped: List[Dict[str, Any]] = []
    total_filings_before = 0
    total_filings_after  = 0

    for cik, recs in sorted(by_cik.items()):
        filings_before = sum(len(r.get("filings", [])) for r in recs)
        merged = merge_company_records(recs)
        filings_after = len(merged.get("filings", []))
        total_filings_before += filings_before
        total_filings_after  += filings_after
        deduped.append(merged)

        ticker = (merged.get("tickers") or ["?"])[0]
        removed = filings_before - filings_after
        print(
            f"  [{ticker}] CIK {cik}: "
            f"{len(recs)} lines merged → 1 record | "
            f"filings {filings_before} → {filings_after} "
            f"({removed} duplicates removed)"
        )

    lines_removed = total_input_lines - len(deduped)
    filings_removed = total_filings_before - total_filings_after
    print(f"\n  Lines removed:   {lines_removed} (from {total_input_lines} → {len(deduped)})")
    print(f"  Filings removed: {filings_removed} duplicate filing entries")

    # ── Write output ──────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for comp in deduped:
            f.write(json.dumps(comp, ensure_ascii=False) + "\n")
    log.info(f"Deduplicated output written to: {args.output}")

    # ── Validation Pass ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DEDUPLICATION VALIDATION REPORT")
    print("=" * 60)

    validation = validate_deduplication(deduped)

    print(f"  Unique CIKs in output:     {validation['unique_ciks']}")
    print(f"  Duplicate CIKs remaining:  {len(validation['duplicate_ciks'])}")
    print(f"  Filing-key violations:     {len(validation['filing_key_violations'])}")
    print(f"  Lines with missing CIK:    {len(validation['missing_cik_lines'])}")
    print("-" * 60)
    status = "PASSED" if validation["passed"] else "FAILED"
    print(f"  Validation Status:         {status}")
    print("=" * 60)

    if validation["duplicate_ciks"]:
        print(f"\n  Remaining duplicate CIKs: {validation['duplicate_ciks']}")
    if validation["filing_key_violations"]:
        print(f"\n  Filing-key violations: {validation['filing_key_violations'][:5]}")

    if validation["passed"]:
        # Final summary table
        print("\n  Final Company Records in Output:")
        print(f"  {'Ticker':<8} {'CIK':<14} {'10-K Filings':<14} {'Date Range'}")
        print("  " + "-" * 55)
        for comp in sorted(deduped, key=lambda c: (c.get("tickers") or [""])[0]):
            ticker = (comp.get("tickers") or ["?"])[0]
            cik    = comp.get("cik", "?")
            dates  = sorted(f.get("filing_date", "") for f in comp.get("filings", []) if f.get("filing_date"))
            dr     = f"{dates[0][:4]}–{dates[-1][:4]}" if dates else "?"
            print(f"  {ticker:<8} {cik:<14} {len(comp.get('filings', [])):<14} {dr}")
        print(f"\n  Output: {args.output}")
        print("  The dataset is clean and ready for downstream processing.\n")
    else:
        print("\n  Validation FAILED — review violations above before proceeding.\n")


if __name__ == "__main__":
    main()
