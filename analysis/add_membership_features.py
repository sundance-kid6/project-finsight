import pandas as pd
import numpy as np
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parent.parent
SCORED_DIR = ROOT / "data" / "scored"
HIST_CIK_CSV = ROOT / "data" / "sp500_hist_cik.csv"
CHUNKS_PARQUET = SCORED_DIR / "chunks_raw.parquet"
SENTIMENT_CSV = SCORED_DIR / "sentiment_agg.csv"
SENTIMENT_PARQUET = SCORED_DIR / "sentiment_agg.parquet"

def main():
    print("Loading datasets...")
    # Load sentiment agg
    df_agg = pd.read_csv(SENTIMENT_CSV)
    df_agg["cik"] = df_agg["cik"].astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(10)
    print(f"  Aggregated sentiment shape: {df_agg.shape}")
    
    # Load chunks raw to get filing date mapping
    df_chunks = pd.read_parquet(CHUNKS_PARQUET, columns=["cik", "year", "filing_date"])
    df_chunks["cik"] = df_chunks["cik"].astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(10)
    
    # Create unique mapping (cik, year) -> filing_date
    filing_dates = df_chunks.groupby(["cik", "year"])["filing_date"].first().reset_index()
    filing_dates["filing_date"] = pd.to_datetime(filing_dates["filing_date"])
    print(f"  Extracted {len(filing_dates)} unique filing date mappings.")
    
    # Load historical CIK index membership
    df_hist = pd.read_csv(HIST_CIK_CSV)
    df_hist["cik"] = df_hist["cik"].astype(str).str.replace(r'\.0$', '', regex=True).str.zfill(10)
    df_hist["MbrStartDt"] = pd.to_datetime(df_hist["MbrStartDt"], format="%m/%d/%Y", errors="coerce")
    df_hist["MbrEndDt"] = pd.to_datetime(df_hist["MbrEndDt"], format="%m/%d/%Y", errors="coerce")
    print(f"  Historical membership shape: {df_hist.shape}")
    
    # Merge filing_date onto sentiment_agg
    df_agg = df_agg.merge(filing_dates, on=["cik", "year"], how="left")
    df_agg["filing_date"] = pd.to_datetime(df_agg["filing_date"])
    
    # Initialize new feature columns
    df_agg["is_sp500_member"] = 0
    df_agg["index_tenure_days"] = np.nan
    df_agg["days_to_deletion"] = np.nan
    df_agg["is_deleted_next_year"] = 0
    
    # Check membership for each row
    print("Computing index membership features...")
    for idx, row in df_agg.iterrows():
        cik = row["cik"]
        f_date = row["filing_date"]
        
        if pd.isnull(f_date):
            continue
            
        # Get all membership periods for this company
        periods = df_hist[df_hist["cik"] == cik]
        if periods.empty:
            continue
            
        for _, p in periods.iterrows():
            start = p["MbrStartDt"]
            end = p["MbrEndDt"]
            
            if pd.isnull(start):
                continue
            
            # Use end of 2025 as the censoring date if missing
            if pd.isnull(end):
                end = pd.to_datetime("2025-12-31")
                
            # Check if filing date falls in this membership window
            if start <= f_date <= end:
                df_agg.at[idx, "is_sp500_member"] = 1
                df_agg.at[idx, "index_tenure_days"] = (f_date - start).days
                
                # Check for future deletion (i.e. not the censoring date 2025-12-31)
                # Let's say deletion happens if end < '2025-12-31'
                if end < pd.to_datetime("2025-12-31"):
                    days_left = (end - f_date).days
                    if days_left >= 0:
                        df_agg.at[idx, "days_to_deletion"] = days_left
                        if days_left <= 365:
                            df_agg.at[idx, "is_deleted_next_year"] = 1
                break # Found the active period for this filing date
                
    # Drop temp filing_date column if not needed, or keep it for diagnostics?
    # Let's drop it to keep the schema clean as requested
    df_agg = df_agg.drop(columns=["filing_date"])
    
    # Check stats
    print("\nFeature Summary:")
    print(df_agg[["is_sp500_member", "index_tenure_days", "days_to_deletion", "is_deleted_next_year"]].describe())
    print("\nMember Counts:")
    print(df_agg["is_sp500_member"].value_counts())
    print("\nDeleted Next Year Counts:")
    print(df_agg["is_deleted_next_year"].value_counts())
    
    # Save back
    df_agg.to_csv(SENTIMENT_CSV, index=False)
    df_agg.to_parquet(SENTIMENT_PARQUET, index=False)
    print(f"\nSaved updated files to {SENTIMENT_CSV} and {SENTIMENT_PARQUET}")

if __name__ == "__main__":
    main()
