# src/data.py
import os
import pandas as pd
import numpy as np

# --- CONFIG: 如果你的数据列名不同，在这里修改 ---
DATE_COL = "date_id"  # 或 "timestamp"
TARGET_COL = "market_forward_excess_returns"  # 训练集目标列
ID_COL = None  # 如果有id字段（比如 test 有 id），填写名称，否则 None

# --------------------

def load_csv(path, parse_dates=True):
    if parse_dates:
        return pd.read_csv(path, parse_dates=[DATE_COL])
    return pd.read_csv(path)

def load_data(data_dir="data/raw"):
    train_path = os.path.join(data_dir, "train.csv")
    test_path = os.path.join(data_dir, "test.csv")
    
    train = load_csv(train_path)
    print(train.columns.tolist())

    test = load_csv(test_path)
    # Normalize column names (lowercase)
    train.columns = [c.strip() for c in train.columns]
    test.columns = [c.strip() for c in test.columns]
    return train, test

def prepare_base(df):
    # 统一日期列名
    if 'date' not in df.columns and 'date_id' in df.columns:
        df = df.rename(columns={'date_id': 'date'})
    
    DATE_COL = 'date'
    # 安全地将 date 转为时间格式
    if pd.api.types.is_integer_dtype(df[DATE_COL]):
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], unit="D", origin="2000-01-01")
    else:
        df[DATE_COL] = pd.to_datetime(df[DATE_COL], errors="coerce")

    df = df.sort_values(DATE_COL).reset_index(drop=True)
    return df


def train_val_splits_index(n_samples, n_splits=5, train_window=None, val_window=None):
    """
    返回一系列 (train_idx, val_idx) 的 index 对，用于 expanding 或 rolling CV。
    默认：expanding window，按等分时间段做 n_splits 折验证
    """
    indices = np.arange(n_samples)
    # split boundaries equally in time
    fold_size = n_samples // (n_splits + 1)
    splits = []
    start = 0
    for i in range(n_splits):
        train_end = start + fold_size * (i + 1)
        val_start = train_end
        val_end = val_start + fold_size
        if val_end > n_samples:
            val_end = n_samples
        train_idx = indices[:train_end]
        val_idx = indices[val_start:val_end]
        if len(val_idx) == 0:
            break
        splits.append((train_idx, val_idx))
    return splits
