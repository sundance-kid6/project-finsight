"""
consolidate_scores.py
======================
Helper script to consolidate the base 93-company scoring run with the new
50-company additional scoring run.

Steps:
1. Merge aggregated sentiment dataframes (concatenates the 18 standard columns).
2. Save merged dataframe to data/eda/sentiment_agg.csv and sentiment_agg.parquet.
3. Merge raw chunk dataframes and save to data/scored/chunks_raw.parquet.
4. Copy checkpoints from data/scored_additional/checkpoints/ to data/scored/checkpoints/.
5. Update data/scored/run_manifest.json.
6. Run add_membership_features.py to regenerate membership metrics for all 143 companies.
"""

import os
import json
import shutil
import pandas as pd
from pathlib import Path

# Config
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
EDA_DIR = DATA_DIR / "eda"
SCORED_DIR = DATA_DIR / "scored"
ADDITIONAL_DIR = DATA_DIR / "scored_additional"

def main():
    print("=" * 60)
    print("Consolidating Base and Additional Scoring Runs")
    print("=" * 60)

    # 1. Merge Aggregated Sentiment
    base_agg_path = EDA_DIR / "sentiment_agg.csv"
    add_agg_path = ADDITIONAL_DIR / "sentiment_agg.csv"

    if not base_agg_path.exists():
        raise FileNotFoundError(f"Base aggregated CSV not found at: {base_agg_path}")
    if not add_agg_path.exists():
        raise FileNotFoundError(f"Additional aggregated CSV not found at: {add_agg_path}")

    print(f"Loading base aggregation from: {base_agg_path}")
    df_base = pd.read_csv(base_agg_path)
    df_base["cik"] = df_base["cik"].astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(10)

    print(f"Loading additional aggregation from: {add_agg_path}")
    df_add = pd.read_csv(add_agg_path)
    df_add["cik"] = df_add["cik"].astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(10)

    # Verify column consistency
    base_cols = set(df_base.columns)
    add_cols = set(df_add.columns)
    if base_cols != add_cols:
        print(f"[Warning] Columns mismatch!")
        print(f"  Only in Base: {base_cols - add_cols}")
        print(f"  Only in Additional: {add_cols - base_cols}")
        # Re-align columns to the standard 18 columns of base
        common_cols = [c for c in df_base.columns if c in df_add.columns]
        df_base = df_base[common_cols]
        df_add = df_add[common_cols]

    # Combine
    print("Merging aggregated data...")
    df_combined_agg = pd.concat([df_base, df_add], ignore_index=True)
    df_combined_agg = df_combined_agg.sort_values(["cik", "section", "year"]).reset_index(drop=True)

    print(f"Merged aggregated shape: {df_combined_agg.shape}")
    print(f"Unique CIKs in merged aggregated: {df_combined_agg['cik'].nunique()}")

    # Save to data/eda/
    df_combined_agg.to_csv(EDA_DIR / "sentiment_agg.csv", index=False)
    df_combined_agg.to_parquet(EDA_DIR / "sentiment_agg.parquet", index=False)
    print(f"Saved merged aggregated scores to {EDA_DIR}/sentiment_agg.csv + .parquet")

    # Also save to data/scored/ (which is the input file for add_membership_features.py)
    df_combined_agg.to_csv(SCORED_DIR / "sentiment_agg.csv", index=False)
    df_combined_agg.to_parquet(SCORED_DIR / "sentiment_agg.parquet", index=False)
    print(f"Saved merged aggregated scores to {SCORED_DIR}/sentiment_agg.csv + .parquet")

    # 2. Merge Raw Chunks Parquet
    base_chunks_path = SCORED_DIR / "chunks_raw.parquet"
    add_chunks_path = ADDITIONAL_DIR / "chunks_raw.parquet"

    if base_chunks_path.exists() and add_chunks_path.exists():
        print(f"\nMerging raw chunks...")
        print(f"Loading base chunks: {base_chunks_path}")
        df_chunks_base = pd.read_parquet(base_chunks_path)
        df_chunks_base["cik"] = df_chunks_base["cik"].astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(10)

        print(f"Loading additional chunks: {add_chunks_path}")
        df_chunks_add = pd.read_parquet(add_chunks_path)
        df_chunks_add["cik"] = df_chunks_add["cik"].astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(10)

        df_combined_chunks = pd.concat([df_chunks_base, df_chunks_add], ignore_index=True)
        print(f"Merged chunks shape: {df_combined_chunks.shape}")
        
        df_combined_chunks.to_parquet(base_chunks_path, index=False)
        print(f"Saved merged chunks to {base_chunks_path}")
    else:
        print("\n[Skip] Raw chunks merge (one or both files missing).")

    # 3. Copy Checkpoints
    base_chk_dir = SCORED_DIR / "checkpoints"
    add_chk_dir = ADDITIONAL_DIR / "checkpoints"
    if add_chk_dir.exists():
        print(f"\nCopying checkpoints from {add_chk_dir} to {base_chk_dir}...")
        base_chk_dir.mkdir(parents=True, exist_ok=True)
        copied = 0
        for f in add_chk_dir.glob("cik_*.parquet"):
            dest = base_chk_dir / f.name
            shutil.copy(f, dest)
            copied += 1
        print(f"Copied {copied} checkpoint files.")

    # 4. Update Manifest
    base_manifest_path = SCORED_DIR / "run_manifest.json"
    add_manifest_path = ADDITIONAL_DIR / "run_manifest.json"

    if base_manifest_path.exists() and add_manifest_path.exists():
        print(f"\nUpdating run manifest...")
        with open(base_manifest_path) as f:
            manifest_base = json.load(f)
        with open(add_manifest_path) as f:
            manifest_add = json.load(f)

        # Merge fields
        manifest_base["n_companies"] = manifest_base.get("n_companies", 0) + manifest_add.get("n_companies", 0)
        manifest_base["n_chunks_total"] = manifest_base.get("n_chunks_total", 0) + manifest_add.get("n_chunks_total", 0)
        manifest_base["n_filings"] = manifest_base.get("n_filings", 0) + manifest_add.get("n_filings", 0)
        
        # Merge companies list
        existing_ciks = {c["cik"] for c in manifest_base.get("companies", [])}
        for c in manifest_add.get("companies", []):
            if c["cik"] not in existing_ciks:
                manifest_base["companies"].append(c)

        with open(base_manifest_path, "w") as f:
            json.dump(manifest_base, f, indent=2)
        print(f"Manifest updated at: {base_manifest_path}")

    # 5. Run add_membership_features.py
    membership_script = ROOT / "analysis" / "add_membership_features.py"
    if membership_script.exists():
        print(f"\nRunning add_membership_features.py to compute index metrics...")
        import subprocess
        # Run using python inside the same environment
        res = subprocess.run(["python", str(membership_script)], capture_output=True, text=True)
        if res.returncode == 0:
            print("Membership features updated successfully!")
            print(res.stdout[-300:]) # print last 300 chars of output
        else:
            print(f"[Error] add_membership_features.py failed: {res.stderr}")
    else:
        print(f"\n[Skip] add_membership_features.py not found at: {membership_script}")

    print("\n" + "=" * 60)
    print("CONSOLIDATION COMPLETE")
    print("=" * 60)

if __name__ == "__main__":
    main()
