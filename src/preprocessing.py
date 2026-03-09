import pandas as pd
import numpy as np
import os
import requests

RAW_PATH = "data/raw/sunspots.csv"
PROCESSED_PATH = "data/processed/sunspots_clean.csv"

def download_sunspot_data():
    url = "https://www.sidc.be/silso/DATA/SN_m_tot_V2.0.txt"
    os.makedirs("data/raw", exist_ok=True)

    response = requests.get(url)
    lines = response.text.strip().split("\n")

    records = []
    for line in lines:
        parts = line.split()
        if len(parts) >= 4:
            year = int(parts[0])
            month = int(parts[1])
            sunspot = float(parts[3])
            records.append({"year": year, "month": month, "sunspot_number": sunspot})

    df = pd.DataFrame(records)
    df["date"] = pd.to_datetime(df[["year", "month"]].assign(day=1))
    df = df[["date", "sunspot_number"]]
    df.to_csv(RAW_PATH, index=False)
    print(f"Downloaded {len(df)} monthly records (1749 - present)")
    return df

def load_data():
    if not os.path.exists(RAW_PATH):
        print("Downloading sunspot data...")
        df = download_sunspot_data()
    else:
        df = pd.read_csv(RAW_PATH, parse_dates=["date"])
    return df

def clean_data(df):
    df = df.copy()
    df = df[df["sunspot_number"] >= 0]
    df = df.dropna()
    df = df.set_index("date")
    df = df.sort_index()
    df.index = pd.DatetimeIndex(df.index).to_period("M").to_timestamp()
    return df

def train_test_split(df, test_years=10):
    split_date = df.index[-1] - pd.DateOffset(years=test_years)
    train = df[df.index <= split_date]
    test = df[df.index > split_date]
    return train, test

def save_processed(df):
    os.makedirs("data/processed", exist_ok=True)
    df.to_csv(PROCESSED_PATH)
    print(f"Saved processed data to {PROCESSED_PATH}")

if __name__ == "__main__":
    df = load_data()
    df = clean_data(df)
    save_processed(df)
    train, test = train_test_split(df)
    print(f"Train: {train.index[0]} to {train.index[-1]} ({len(train)} months)")
    print(f"Test:  {test.index[0]} to {test.index[-1]} ({len(test)} months)")
