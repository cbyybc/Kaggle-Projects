# src/model.py
import os
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm
import lightgbm as lgb
from sklearn.metrics import r2_score
from src import data as data_mod
from src import features as feat_mod
from src import utils as utils

def train_lightgbm_cv(train_df, feature_cols, target_col="market_forward_excess_returns",
                      n_splits=5, models_dir="models", params=None):
    os.makedirs(models_dir, exist_ok=True)
    n = len(train_df)
    splits = data_mod.train_val_splits_index(n, n_splits=n_splits)
    models = []
    val_scores = []
    X = train_df[feature_cols]
    y = train_df[target_col]
    for i, (train_idx, val_idx) in enumerate(splits):
        X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]
        dtrain = lgb.Dataset(X_tr, label=y_tr)
        dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
        p = params or {
            "objective": "regression",
            "metric": "rmse",
            "learning_rate": 0.05,
            "num_leaves": 31,
            "verbosity": -1,
            "seed": 42,
        }
        print(f"Training fold {i+1}/{len(splits)} — train {len(train_idx)} val {len(val_idx)}")
        model = lgb.train(
            p,
            dtrain,
            valid_sets=[dval],
            num_boost_round=2000,
            callbacks=[
                lgb.early_stopping(stopping_rounds=50),
                lgb.log_evaluation(period=50),
            ],
        )

        preds = model.predict(X_val, num_iteration=model.best_iteration)
        score = r2_score(y_val, preds)
        print(f"Fold {i+1} R2: {score:.6f}")
        val_scores.append(score)
        models.append(model)
        # save per-fold model
        model.save_model(os.path.join(models_dir, f"lgb_fold{i+1}.txt"))
    print("Mean CV R2:", np.mean(val_scores))
    # save list of models (joblib)
    utils.save_models(models, os.path.join(models_dir, "models_list.joblib"))
    return models, val_scores

def main(args):
    train, test = data_mod.load_data(args.data_dir)
    train = data_mod.prepare_base(train)
    test = data_mod.prepare_base(test)
    # feature engineering
    train_feat = feat_mod.add_basic_features_all(train)
    # Important: drop rows that don't have target (if any) or NaNs
    train_feat = train_feat[~train_feat["market_forward_excess_returns"].isna()].reset_index(drop=True)
    feature_cols = feat_mod.get_feature_columns(train_feat)
    print("Feature columns:", feature_cols)
    # drop any columns that are constant or non-numeric handled in get_feature_columns
    models, scores = train_lightgbm_cv(train_feat, feature_cols,
                                       target_col="market_forward_excess_returns",
                                       n_splits=args.n_splits,
                                       models_dir=args.models_dir,
                                       params=None)
    print("Done training. Models saved to:", args.models_dir)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default="data/raw")
    parser.add_argument("--models-dir", type=str, default="models")
    parser.add_argument("--n-splits", type=int, default=5)
    args = parser.parse_args()
    main(args)
