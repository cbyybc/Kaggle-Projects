# road_accident_prediction_v_3_dtypefix.py
"""
Road Accident Predictor v3 (LightGBM 4.x + dtype fix)
-----------------------------------------------------
✅ 修复 LightGBM 4.x 不支持 early_stopping_rounds
✅ 修复 object 类型特征无法训练 (road_type, lighting, weather, time_of_day)
✅ 自动转换所有 object → category → int
✅ 支持 LGBM / XGB / CatBoost / RF stacking
"""

import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.isotonic import IsotonicRegression
import joblib

import lightgbm as lgb
from packaging import version
LGB_VER = version.parse(lgb.__version__)

import xgboost as xgb
from catboost import CatBoostRegressor


SEED_LIST = [42, 2023, 7]
N_FOLDS = 5
N_REPEATS = len(SEED_LIST)


class ImprovedRoadAccidentPredictor:
    def __init__(self, train_path='train.csv', test_path='test.csv', save_dir='models'):
        self.train_path = train_path
        self.test_path = test_path
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

        self.num_cols = ['num_lanes', 'curvature', 'speed_limit', 'num_reported_accidents']
        self.cat_cols = ['road_type', 'lighting', 'weather', 'time_of_day']
        self.bool_cols = ['road_signs_present', 'public_road', 'holiday', 'school_season']
        self.scaler = RobustScaler()
        self.iso_calibrator = None

        self.quantile_alpha = 0.95
        self.blend_alpha = 0.5      # 与分位模型的上行保守融合强度 [0,1]，对齐 v2.0

    # ========== 数据加载 ==========
    def load_data(self):
        self.train = pd.read_csv(self.train_path)
        self.test = pd.read_csv(self.test_path)
        print(f"Loaded train {self.train.shape}, test {self.test.shape}")

    # ========== 基础缺失值处理 ==========
    def basic_impute(self):
        for c in self.num_cols:
            med = self.train[c].median()
            self.train[c] = self.train[c].fillna(med)
            self.test[c] = self.test[c].fillna(med)
        for c in self.cat_cols:
            mode_val = self.train[c].mode()[0] if self.train[c].mode().shape[0] > 0 else 'missing'
            self.train[c] = self.train[c].fillna(mode_val)
            self.test[c] = self.test[c].fillna(mode_val)
        for c in self.bool_cols:
            self.train[c] = self.train[c].fillna(False).astype(int)
            self.test[c] = self.test[c].fillna(False).astype(int)

    # ========== 特征构造 ==========
    def create_features(self, df):
        df = df.copy()
        df['speed_curvature'] = df['speed_limit'] * df['curvature']
        df['lanes_speed'] = df['num_lanes'] * df['speed_limit']
        df['accidents_curvature'] = df['num_reported_accidents'] * df['curvature']
        df['risk_factor_count'] = df[self.bool_cols].sum(axis=1)
        df['accidents_per_lane'] = df['num_reported_accidents'] / (1 + df['num_lanes'])
        df['speed_over_curvature'] = df['speed_limit'] / (1 + df['curvature'])
        df['lanes_density'] = df['num_reported_accidents'] / (1 + df['num_lanes'])

        for c in self.num_cols:
            try:
                df[c + '_qbin'] = pd.qcut(df[c], q=8, duplicates='drop').astype('category').cat.codes
            except Exception:
                df[c + '_qbin'] = pd.Series(pd.Series(df[c]).rank(method='dense')).astype(int)

        for c in self.cat_cols:
            freq = df[c].value_counts(normalize=True)
            df[c + '_freq'] = df[c].map(freq).fillna(0.0)
        return df

    # ========== Target Encoding（安全无泄露） ==========
    def oof_target_encoding(self, train_df, target, cols, n_splits=5, seed=42):
        train = train_df.copy()
        oof_encoded = pd.DataFrame(index=train.index)
        global_mean = target.mean()
        for c in cols:
            oof_encoded[c + '_te'] = 0.0
        bins = np.clip((target.values * 10).astype(int), 0, 9)
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

        for col in cols:
            oof_col = np.zeros(len(train), dtype=float)
            for tr_idx, val_idx in skf.split(train, bins):
                tr_vals = train.iloc[tr_idx]
                val_vals = train.iloc[val_idx]
                gp = pd.DataFrame({col: tr_vals[col], 'y': target.iloc[tr_idx]}).groupby(col)['y'].mean()
                mapped = val_vals[col].map(gp).fillna(global_mean)
                oof_col[val_idx] = mapped.values
            oof_encoded[col + '_te'] = oof_col

        full_maps = {}
        for col in cols:
            full_maps[col] = pd.DataFrame({col: train[col], 'y': target}).groupby(col)['y'].mean().to_dict()
        return oof_encoded, full_maps

    def apply_test_te(self, test_df, full_maps, cols, fallback=None):
        fallback = fallback if fallback is not None else 0.0
        res = pd.DataFrame(index=test_df.index)
        for c in cols:
            res[c + '_te'] = test_df[c].map(full_maps[c]).fillna(fallback)
        return res

    # ========== 特征准备 ==========
    def prepare_features(self):
        self.basic_impute()
        y = self.train['accident_risk']
        X_base = self.train.drop(columns=['id', 'accident_risk'])
        X_test_base = self.test.drop(columns=['id'])
        X_base = self.create_features(X_base)
        X_test_base = self.create_features(X_test_base)
        oof_te, full_maps = self.oof_target_encoding(X_base, target=y, cols=self.cat_cols,
                                                     n_splits=N_FOLDS, seed=SEED_LIST[0])
        test_te = self.apply_test_te(X_test_base, full_maps, self.cat_cols, fallback=y.mean())
        X_base = pd.concat([X_base.reset_index(drop=True), oof_te.reset_index(drop=True)], axis=1)
        X_test_base = pd.concat([X_test_base.reset_index(drop=True), test_te.reset_index(drop=True)], axis=1)
        self.feature_cols = list(X_base.columns)
        self.scaler.fit(X_base[self.num_cols])
        X_base[self.num_cols] = self.scaler.transform(X_base[self.num_cols])
        X_test_base[self.num_cols] = self.scaler.transform(X_test_base[self.num_cols])

        # 频率编码改为仅使用训练分布来映射测试，避免分布漂移引入差异
        for c in self.cat_cols:
            if c in X_base.columns and c in X_test_base.columns:
                freq_map = X_base[c].value_counts(normalize=True)
                X_base[c + '_freq'] = X_base[c].map(freq_map).fillna(0.0)
                X_test_base[c + '_freq'] = X_test_base[c].map(freq_map).fillna(0.0)

        # ✅ 修复：object → int 使用“训练拟合→测试映射”的一致编码（未知类别回退为 -1）
        def fit_map_and_transform(train_series, test_series):
            train_vals = train_series.astype(str).fillna('')
            test_vals = test_series.astype(str).fillna('')
            unique_vals = pd.Index(sorted(train_vals.unique()))
            mapping = {v: i for i, v in enumerate(unique_vals)}
            train_enc = train_vals.map(mapping).astype('int32')
            test_enc = test_vals.map(mapping).fillna(-1).astype('int32')
            return train_enc, test_enc

        for c in list(X_base.columns):
            if X_base[c].dtype == 'object':
                X_base[c], X_test_base[c] = fit_map_and_transform(X_base[c], X_test_base[c])

        self.X, self.y, self.X_test = X_base, y, X_test_base
        print("Features prepared:", self.X.shape, self.X_test.shape)

    # ========== 主训练 ==========
    def train_and_predict(self):
        lgb_params = dict(objective='regression', n_estimators=3000, learning_rate=0.02,
                          num_leaves=63, min_child_samples=20, subsample=0.8,
                          colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1, verbose=-1)
        xgb_params = dict(n_estimators=2000, learning_rate=0.03, max_depth=6,
                          subsample=0.8, colsample_bytree=0.8, tree_method='hist',
                          verbosity=0, eval_metric='rmse')
        cb_params = dict(iterations=2000, learning_rate=0.03, depth=6,
                         loss_function='RMSE', verbose=0)
        rf_params = dict(n_estimators=400, max_depth=10, n_jobs=-1)

        oof_stack = np.zeros((len(self.X), N_REPEATS * 4))
        test_stack = np.zeros((len(self.X_test), N_REPEATS * 4))
        col_idx = 0

        for si, seed in enumerate(SEED_LIST):
            print(f"\n=== Seed {seed} ({si+1}/{N_REPEATS}) training ===")
            bins = np.clip((self.y.values * 10).astype(int), 0, 9)
            skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)

            for fold, (tr_idx, val_idx) in enumerate(skf.split(self.X, bins)):
                X_tr, X_val = self.X.iloc[tr_idx], self.X.iloc[val_idx]
                y_tr, y_val = self.y.iloc[tr_idx], self.y.iloc[val_idx]
                w_tr = np.ones(len(y_tr)); w_tr[y_tr.values >= 0.9] *= 10.0

                # LightGBM 兼容接口
                lgb_model = lgb.LGBMRegressor(**lgb_params, random_state=seed)
                if LGB_VER >= version.parse("4.0.0"):
                    lgb_model.fit(X_tr, y_tr, sample_weight=w_tr,
                                  eval_set=[(X_val, y_val)],
                                  callbacks=[lgb.early_stopping(100), lgb.log_evaluation(0)])
                else:
                    lgb_model.fit(X_tr, y_tr, sample_weight=w_tr,
                                  eval_set=[(X_val, y_val)],
                                  early_stopping_rounds=100, verbose=0)
                oof_stack[val_idx, col_idx] = lgb_model.predict(X_val)
                test_stack[:, col_idx] += lgb_model.predict(self.X_test) / N_FOLDS

                # XGBoost 不同版本兼容早停选项
                xgb_model = xgb.XGBRegressor(**xgb_params, random_state=seed)
                base_kwargs = dict(X=X_tr, y=y_tr, sample_weight=w_tr, eval_set=[(X_val, y_val)])
                used = False
                # 优先尝试老版接口（许多旧版本支持）
                try:
                    xgb_model.fit(**base_kwargs, early_stopping_rounds=80, verbose=False)
                    used = True
                except TypeError:
                    pass
                # 次选尝试新版 callbacks 接口
                if not used:
                    try:
                        xgb_model.fit(**base_kwargs, verbose=False,
                                      callbacks=[xgb.callback.EarlyStopping(rounds=80)])
                        used = True
                    except TypeError:
                        pass
                # 最后不启用早停
                if not used:
                    xgb_model.fit(**base_kwargs)
                oof_stack[val_idx, col_idx+1] = xgb_model.predict(X_val)
                test_stack[:, col_idx+1] += xgb_model.predict(self.X_test) / N_FOLDS

                # CatBoost
                cb_model = CatBoostRegressor(**cb_params, random_seed=seed)
                cb_model.fit(X_tr, y_tr, sample_weight=w_tr,
                             eval_set=(X_val, y_val), early_stopping_rounds=80, verbose=False)
                oof_stack[val_idx, col_idx+2] = cb_model.predict(X_val)
                test_stack[:, col_idx+2] += cb_model.predict(self.X_test) / N_FOLDS

                # RandomForest
                rf_model = RandomForestRegressor(**rf_params, random_state=seed)
                rf_model.fit(X_tr, y_tr, sample_weight=w_tr)
                oof_stack[val_idx, col_idx+3] = rf_model.predict(X_val)
                test_stack[:, col_idx+3] += rf_model.predict(self.X_test) / N_FOLDS

                rmse = np.sqrt(mean_squared_error(y_val,
                        (oof_stack[val_idx, col_idx:col_idx+4].mean(axis=1))))
                print(f"  Seed{seed} Fold{fold} RMSE: {rmse:.5f}")

            col_idx += 4

        print("\nTraining meta-model on OOF stack (RidgeCV)...")
        from sklearn.linear_model import RidgeCV
        meta_model = RidgeCV(alphas=(0.1, 0.3, 1.0, 3.0, 10.0), cv=5)
        meta_model.fit(oof_stack, self.y)
        meta_oof = meta_model.predict(oof_stack)
        meta_rmse = np.sqrt(mean_squared_error(self.y, meta_oof))
        print(f"Meta OOF RMSE: {meta_rmse:.5f}")

        self.iso_calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds='clip')
        w_full = np.ones(len(self.y)); w_full[self.y >= 0.9] = 10.0
        self.iso_calibrator.fit(meta_oof, self.y.values, sample_weight=w_full)

        calibrated_test = self.iso_calibrator.predict(meta_model.predict(test_stack))

        q_model = lgb.LGBMRegressor(objective='quantile', alpha=self.quantile_alpha,
                                    n_estimators=1200, learning_rate=0.03,
                                    num_leaves=31, subsample=0.8,
                                    colsample_bytree=0.8, random_state=42)
        # 量化模型同样使用样本权重（对齐 v2.0）
        w_full_for_q = np.ones(len(self.y)); w_full_for_q[self.y >= 0.9] = 10.0
        q_model.fit(self.X, self.y, sample_weight=w_full_for_q)
        q_pred = q_model.predict(self.X_test)

        # 与高分位模型做上行保守融合（提升顶端预测）- 对齐 v2.0 逻辑
        blend = self.blend_alpha * q_pred + (1 - self.blend_alpha) * calibrated_test
        blended = np.maximum(calibrated_test, blend)
        blended = np.clip(blended, 0.0, 1.0)

        joblib.dump(meta_model, f"{self.save_dir}/meta_model.pkl")
        joblib.dump(self.iso_calibrator, f"{self.save_dir}/isotonic.pkl")
        joblib.dump(q_model, f"{self.save_dir}/quantile_model.pkl")

        sub = pd.DataFrame({'id': self.test['id'], 'accident_risk': blended})
        sub.to_csv('submission_v3_dtypefix.csv', index=False)
        print("Saved submission_v3_dtypefix.csv")

        print("Calibrated Meta OOF RMSE:",
              np.sqrt(mean_squared_error(self.y, self.iso_calibrator.predict(meta_oof))))

    def run_all(self):
        self.load_data()
        self.prepare_features()
        self.train_and_predict()


if __name__ == '__main__':
    p = ImprovedRoadAccidentPredictor(train_path='train.csv', test_path='test.csv', save_dir='models')
    p.run_all()
