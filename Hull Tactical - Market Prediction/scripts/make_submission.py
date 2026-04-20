# scripts/make_submission.py
import argparse
import pandas as pd
import numpy as np
import lightgbm as lgb
import os

from src import features as feat_mod

def predict_ensemble(models, X):
    """对多个模型进行集成预测（取平均）"""
    preds = np.column_stack([
        m.predict(X, num_iteration=m.best_iteration) for m in models
    ])
    return np.mean(preds, axis=1)


def main(args):
    print("=== Loading data ===")
    train_path = os.path.join(args.data_dir, "train.csv")
    test_path = os.path.join(args.data_dir, "test.csv")

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    print(f"Train shape: {train.shape}, Test shape: {test.shape}")

    # 如果包含日期列，则统一解析日期
    for df in [train, test]:
        for col in df.columns:
            if "date" in col.lower():
                df[col] = pd.to_datetime(df[col], errors="coerce")

    print("=== Building features ===")
    # 用 features.py 提取特征
    train_feat = feat_mod.add_basic_features_all(train)
    test_feat = feat_mod.add_basic_features_all(test)

    # 填充缺失值
    train_feat = train_feat.fillna(method="ffill").fillna(method="bfill")
    test_feat = test_feat.fillna(method="ffill").fillna(method="bfill")

    # === 加载模型 ===
    print("=== Loading trained models ===")
    model_files = [f for f in os.listdir(args.models_dir) if f.endswith(".txt") or f.endswith(".lgb")]
    models = [lgb.Booster(model_file=os.path.join(args.models_dir, f)) for f in model_files]
    print(f"Loaded {len(models)} models.")

    # === 特征对齐 ===
    print("=== Aligning features with training ===")
    train_feature_names = models[0].feature_name()
    missing_cols = [c for c in train_feature_names if c not in test_feat.columns]
    extra_cols = [c for c in test_feat.columns if c not in train_feature_names]

    if missing_cols:
        print(f"[Warning] Missing {len(missing_cols)} columns in test. Filling with 0.")
        for c in missing_cols:
            test_feat[c] = 0

    if extra_cols:
        print(f"[Info] Removing {len(extra_cols)} extra columns not used in training.")
        test_feat = test_feat.drop(columns=extra_cols)

    # 按训练时顺序排列
    test_feat = test_feat[train_feature_names]

    print(f"Using {len(train_feature_names)} aligned features for prediction.")

    # === 预测 ===
    print("=== Predicting ===")
    preds = predict_ensemble(models, test_feat)

    # === 输出提交文件 ===
    print("=== Saving submission ===")
    if "row_id" in test.columns:
        submission = pd.DataFrame({
            "row_id": test["row_id"],
            "target": preds
        })
    else:
        submission = pd.DataFrame({
            "target": preds
        })

    submission.to_csv(args.out, index=False)
    print(f"✅ Submission saved to {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, required=True, help="Path to raw data directory")
    parser.add_argument("--models-dir", type=str, required=True, help="Path to trained models directory")
    parser.add_argument("--out", type=str, required=True, help="Path to output CSV file")
    args = parser.parse_args()

    main(args)
