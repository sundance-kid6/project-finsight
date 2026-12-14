import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path

# Paths
ROOT = Path(__file__).resolve().parent.parent
SENTIMENT_CSV = ROOT / "data" / "scored" / "sentiment_agg.csv"
SENTIMENT_PARQUET = ROOT / "data" / "scored" / "sentiment_agg.parquet"
EDA_CSV = ROOT / "data" / "eda" / "sentiment_agg.csv"
EDA_PARQUET = ROOT / "data" / "eda" / "sentiment_agg.parquet"

# Good Friday calculation (Meeus/Jones/Butcher algorithm)
def get_good_friday(year):
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    easter = datetime(year, month, day)
    return (easter - timedelta(days=2)).date()

def get_nth_weekday(year, month, weekday, n):
    # weekday: 0=Mon, ..., 6=Sun
    first_day = datetime(year, month, 1)
    first_weekday = first_day.weekday()
    diff = (weekday - first_weekday + 7) % 7
    first_occurrence = first_day + timedelta(days=diff)
    return (first_occurrence + timedelta(weeks=n-1)).date()

def get_last_monday_of_may(year):
    last_day = datetime(year, 5, 31)
    weekday = last_day.weekday()
    diff = (weekday - 0 + 7) % 7
    return (last_day - timedelta(days=diff)).date()

def get_market_holidays(year):
    holidays = set()
    
    # New Year's Day (Jan 1)
    ny = datetime(year, 1, 1)
    if ny.weekday() == 5:
        holidays.add(datetime(year - 1, 12, 31).date())
    elif ny.weekday() == 6:
        holidays.add(datetime(year, 1, 2).date())
    else:
        holidays.add(ny.date())
        
    # MLK Day (3rd Mon of Jan)
    holidays.add(get_nth_weekday(year, 1, 0, 3))
    
    # Presidents' Day (3rd Mon of Feb)
    holidays.add(get_nth_weekday(year, 2, 0, 3))
    
    # Good Friday
    holidays.add(get_good_friday(year))
    
    # Memorial Day (Last Mon of May)
    holidays.add(get_last_monday_of_may(year))
    
    # Juneteenth (June 19, added in 2021)
    if year >= 2021:
        jt = datetime(year, 6, 19)
        if jt.weekday() == 5:
            holidays.add(datetime(year, 6, 18).date())
        elif jt.weekday() == 6:
            holidays.add(datetime(year, 6, 20).date())
        else:
            holidays.add(jt.date())
            
    # Independence Day (July 4)
    id_day = datetime(year, 7, 4)
    if id_day.weekday() == 5:
        holidays.add(datetime(year, 7, 3).date())
    elif id_day.weekday() == 6:
        holidays.add(datetime(year, 7, 5).date())
    else:
        holidays.add(id_day.date())
        
    # Labor Day (1st Mon of Sept)
    holidays.add(get_nth_weekday(year, 9, 0, 1))
    
    # Thanksgiving (4th Thurs of Nov)
    holidays.add(get_nth_weekday(year, 11, 3, 4))
    
    # Christmas Day (Dec 25)
    xm = datetime(year, 12, 25)
    if xm.weekday() == 5:
        holidays.add(datetime(year, 12, 24).date())
    elif xm.weekday() == 6:
        holidays.add(datetime(year, 12, 26).date())
    else:
        holidays.add(xm.date())
        
    return holidays

# Check if a date is a valid market trading day
def is_trading_day(date_val, holiday_cache):
    # Weekends are not trading days
    if date_val.weekday() >= 5:
        return False
    # Holidays are not trading days
    year = date_val.year
    if date_val in holiday_cache.get(year, set()):
        return False
    return True

# Get next trading day
def get_next_trading_day(date_str, holiday_cache):
    dt = datetime.strptime(date_str, "%Y-%m-%d").date()
    # Step forward day-by-day until we find a valid trading day
    while not is_trading_day(dt, holiday_cache):
        dt += timedelta(days=1)
    return dt.strftime("%Y-%m-%d")

def main():
    print("Loading sentiment_agg dataset...")
    df = pd.read_csv(SENTIMENT_CSV)
    
    # Build holiday cache
    print("Pre-computing US stock market holidays...")
    holiday_cache = {}
    for y in range(2011, 2023):
        holiday_cache[y] = get_market_holidays(y)
        
    print("Calculating trading dates...")
    # Calculate trading dates
    trading_dates = []
    shift_count = 0
    for idx, row in df.iterrows():
        f_date = row["filing_date"]
        t_date = get_next_trading_day(f_date, holiday_cache)
        if f_date != t_date:
            shift_count += 1
        trading_dates.append(t_date)
        
    print(f"  Shifted {shift_count} holiday/weekend filings to their next trading day.")
    
    # Insert trading_date column directly adjacent (after) filing_date (index 4)
    if "trading_date" in df.columns:
        df = df.drop(columns=["trading_date"])
    filing_idx = df.columns.get_loc("filing_date")
    df.insert(filing_idx + 1, "trading_date", trading_dates)
    
    print("\nVerifying schema details:")
    print(df[["cik", "ticker", "year", "filing_date", "trading_date", "section"]].head(5))
    
    # Save back to scored/
    print(f"\nSaving to {SENTIMENT_CSV} and {SENTIMENT_PARQUET}...")
    df.to_csv(SENTIMENT_CSV, index=False)
    df.to_parquet(SENTIMENT_PARQUET, index=False)
    
    # Save copies to eda/
    print(f"Copying files to eda/ directory...")
    df.to_csv(EDA_CSV, index=False)
    df.to_parquet(EDA_PARQUET, index=False)
    
    print("SUCCESS: All datasets updated with trading_date column.")

if __name__ == "__main__":
    main()
