import os
import requests
import pandas as pd
import numpy as np

RAW_PATH = "data/raw/sunspots.csv"
PROCESSED_PATH = "data/processed/sunspots_clean.csv"

def download_and_save():
    url = "https://www.sidc.be/silso/DATA/SN_m_tot_V2.0.txt"
    print(f"Downloading from {url} ...")

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    lines = response.text.strip().split("\n")
    records = []

    for line in lines:
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            year = int(parts[0])
            month = int(parts[1])
            sunspot = float(parts[3])
            std_dev = float(parts[4]) if len(parts) > 4 else np.nan
            num_obs = int(parts[5]) if len(parts) > 5 else np.nan
            records.append({
                "year": year,
                "month": month,
                "sunspot_number": sunspot,
                "std_dev": std_dev,
                "num_observations": num_obs
            })
        except (ValueError, IndexError):
            continue

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df[["year", "month"]].assign(day=1))
    df = df[["date", "year", "month", "sunspot_number", "std_dev", "num_observations"]]
    df = df.sort_values("date").reset_index(drop=True)

    os.makedirs("data/raw", exist_ok=True)
    df.to_csv(RAW_PATH, index=False)
    print(f"Raw data saved: {RAW_PATH}")
    print(f"  Rows     : {len(df)}")
    print(f"  Date range: {df['date'].min().strftime('%Y-%m')} to {df['date'].max().strftime('%Y-%m')}")

    return df

def process_and_save(df):
    df = df.copy()
    df = df[df["sunspot_number"] >= 0].dropna(subset=["sunspot_number"])
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")[["sunspot_number"]].sort_index()
    df.index = pd.DatetimeIndex(df.index).to_period("M").to_timestamp()

    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(PROCESSED_PATH)
    print(f"Processed data saved: {PROCESSED_PATH}")
    print(f"  Rows: {len(df)}")

    return df

def print_summary(df):
    print("\n--- Summary ---")
    print(f"Total months  : {len(df)}")
    print(f"Total years   : {len(df) / 12:.1f}")
    print(f"Min           : {df['sunspot_number'].min():.1f}")
    print(f"Max           : {df['sunspot_number'].max():.1f}")
    print(f"Mean          : {df['sunspot_number'].mean():.2f}")
    print(f"Std           : {df['sunspot_number'].std():.2f}")
    print(f"Zero months   : {(df['sunspot_number'] == 0).sum()}")
    print(f"Missing values: {df['sunspot_number'].isna().sum()}")

def check_already_exists():
    if os.path.exists(RAW_PATH) and os.path.exists(PROCESSED_PATH):
        print("Data files already exist.")
        print(f"  Raw       : {RAW_PATH}")
        print(f"  Processed : {PROCESSED_PATH}")
        ans = input("Re-download? (y/n): ").strip().lower()
        return ans != "y"
    return False

if __name__ == "__main__":
    if check_already_exists():
        df = pd.read_csv(PROCESSED_PATH, parse_dates=["date"], index_col="date")
    else:
        raw_df = download_and_save()
        df = process_and_save(raw_df)

    print_summary(df)
    print("\nSample (first 5 rows):")
    print(df.head())
    print("\nSample (last 5 rows):")
    print(df.tail())