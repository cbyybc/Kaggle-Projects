# src/features.py
import pandas as pd
import numpy as np

DATE_COL = "date_id"
TARGET_COL = "market_forward_excess_returns"

def add_time_features(df):
    df = df.copy()
    df["day"] = df[DATE_COL].dt.day
    df["weekday"] = df[DATE_COL].dt.weekday
    df["month"] = df[DATE_COL].dt.month
    df["is_month_start"] = df[DATE_COL].dt.is_month_start.astype(int)
    df["is_month_end"] = df[DATE_COL].dt.is_month_end.astype(int)
    return df

def add_lag_features(df, cols, lags=[1,2,3,5,10,20]):
    df = df.copy()
    for c in cols:
        for l in lags:
            df[f"{c}_lag_{l}"] = df[c].shift(l)
    return df

def add_rolling_stats(df, cols, windows=[5,10,20,60]):
    df = df.copy()
    for c in cols:
        for w in windows:
            df[f"{c}_rmean_{w}"] = df[c].shift(1).rolling(window=w, min_periods=1).mean()
            df[f"{c}_rstd_{w}"] = df[c].shift(1).rolling(window=w, min_periods=1).std()
            df[f"{c}_rmin_{w}"] = df[c].shift(1).rolling(window=w, min_periods=1).min()
            df[f"{c}_rmax_{w}"] = df[c].shift(1).rolling(window=w, min_periods=1).max()
    return df

def add_momentum(df, col="close", windows=[5,10,20]):
    df = df.copy()
    for w in windows:
        df[f"{col}_mom_{w}"] = (df[col] / df[col].shift(w)) - 1
    return df

def add_basic_features_all(df):
    """
    针对单一时间序列（例如 market-level 的 close/volume）
    生成一组基础特征。**所有特征均用 shift/rolling 做过去窗口统计来避免泄露**
    """
    df = df.copy()
    # NOTE: 根据你的原始列调整 input_cols（比如 'close', 'open', 'high', 'low', 'volume'）
    input_cols = []
    for possible in ["close", "price", "adjclose", "adj_close", "mid_price"]:
        if possible in df.columns:
            input_cols.append(possible)
    if "volume" in df.columns:
        input_cols.append("volume")
    # if no price-like col found, try to use target lag as a minimal feature
    if len(input_cols) == 0:
        # create a placeholder feature from target lag (safe)
        if "market_forward_excess_returns" not in df.columns:
            df["market_forward_excess_returns"] = 0.0
        df["target_lag_1"] = df[TARGET_COL].shift(1)
        input_cols = ["target_lag_1"]

    # add features
    df = add_time_features(df)
    df = add_lag_features(df, cols=input_cols + ([TARGET_COL] if TARGET_COL in df.columns else []), lags=[1,2,3,5,10])
    df = add_rolling_stats(df, cols=input_cols + ([TARGET_COL] if TARGET_COL in df.columns else []), windows=[5,10,20])
    # momentum on first found price-like column
    df = add_momentum(df, col=input_cols[0] if input_cols else "target_lag_1", windows=[5,10,20])
    # fill small NaNs produced by rolling
    df = df.fillna(method="ffill").fillna(method="bfill")
    return df

def get_feature_columns(df):
    # pick numeric cols except target and date
    exclude = {DATE_COL, TARGET_COL}
    features = [c for c in df.columns if c not in exclude and df[c].dtype in [float, int]]
    # drop low-variance / constant cols
    nunique = df[features].nunique()
    features = [f for f in features if nunique.get(f,0) > 1]
    return features
