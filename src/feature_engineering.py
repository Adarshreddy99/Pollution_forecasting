import pandas as pd
import numpy as np

def add_lag_features(df, lags=[1, 3, 6, 12, 24, 132]):
    df = df.copy()
    for lag in lags:
        df[f"lag_{lag}"] = df["sunspot_number"].shift(lag)
    return df

def add_rolling_features(df, windows=[6, 12, 24]):
    df = df.copy()
    for w in windows:
        df[f"rolling_mean_{w}"] = df["sunspot_number"].shift(1).rolling(w).mean()
        df[f"rolling_std_{w}"] = df["sunspot_number"].shift(1).rolling(w).std()
    return df

def add_time_features(df):
    df = df.copy()
    df["month"] = df.index.month
    df["year"] = df.index.year
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
    return df

def add_cycle_features(df, cycle_months=132):
    df = df.copy()
    total_months = np.arange(len(df))
    df["cycle_sin"] = np.sin(2 * np.pi * total_months / cycle_months)
    df["cycle_cos"] = np.cos(2 * np.pi * total_months / cycle_months)
    return df

def build_features(df):
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_time_features(df)
    df = add_cycle_features(df)
    df = df.dropna()
    return df

def create_sequences(series, lookback=132):
    X, y = [], []
    vals = series.values
    for i in range(lookback, len(vals)):
        X.append(vals[i - lookback:i])
        y.append(vals[i])
    return np.array(X), np.array(y)

if __name__ == "__main__":
    from preprocessing import load_data, clean_data
    df = clean_data(load_data())
    df_feat = build_features(df)
    print(df_feat.shape)
    print(df_feat.columns.tolist())
