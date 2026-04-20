import os
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, RobustScaler
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.metrics import mean_squared_error
from sklearn.linear_model import RidgeCV
from sklearn.isotonic import IsotonicRegression
import joblib
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

class RoadAccidentPredictorV2:
    def __init__(self):
        self.scaler = RobustScaler()
        self.model = None
        self.high_risk_clf = None
        self.high_risk_threshold = 0.9
        self.oversample_factor = 1  # 关闭过采样（改用样本权重）
        self.sample_weight_high = 10.0  # 高风险样本权重系数
        self.iso_calibrator = None  # 单调校准器
        self.quantile_model = None  # 高分位辅助模型
        self.quantile_alpha = 0.95  # 分位数
        self.blend_alpha = 0.5      # 与分位模型的上行保守融合强度 [0,1]
        self.use_gpu = False
        self._detect_gpu()

    def _detect_gpu(self):
        """简易GPU检测（cupy/torch 任一可用即认为可用）"""
        gpu_found = False
        try:
            import cupy  # type: ignore  # noqa: F401
            from cupy.cuda import runtime as _cupy_runtime  # type: ignore
            gpu_found = _cupy_runtime.getDeviceCount() > 0
        except Exception:
            pass
        if not gpu_found:
            try:
                import torch  # type: ignore  # noqa: F401
                gpu_found = hasattr(torch, 'cuda') and torch.cuda.is_available()
            except Exception:
                pass
        self.use_gpu = bool(gpu_found)
        print(f"GPU可用: {self.use_gpu}")

    def load_data(self, train_path='train.csv', test_path='test.csv'):
        self.train = pd.read_csv(train_path)
        self.test = pd.read_csv(test_path)
        print(f"Train: {self.train.shape}, Test: {self.test.shape}")

    def preprocess(self):
        cat_cols = ['road_type', 'lighting', 'weather', 'time_of_day']
        # 缺失值处理（先填充，避免编码/相乘时报错）
        num_cols = ['num_lanes', 'curvature', 'speed_limit', 'num_reported_accidents']
        for c in num_cols:
            if c in self.train.columns:
                med = self.train[c].median()
                self.train[c] = self.train[c].fillna(med)
                self.test[c] = self.test[c].fillna(med)
        for c in cat_cols:
            mode_val = self.train[c].mode()[0] if self.train[c].mode().shape[0] > 0 else 'unknown'
            self.train[c] = self.train[c].fillna(mode_val)
            self.test[c] = self.test[c].fillna(mode_val)
        bool_cols = ['road_signs_present', 'public_road', 'holiday', 'school_season']
        for c in bool_cols:
            self.train[c] = self.train[c].fillna(False).astype(int)
            self.test[c] = self.test[c].fillna(False).astype(int)

        # 标签编码（防止测试集中出现新类别报错：用训练集拟合，未知填充为最频类别）
        for c in cat_cols:
            le = LabelEncoder()
            self.train[c] = le.fit_transform(self.train[c])
            # 安全转换测试集
            self.test[c] = self.test[c].map(lambda x: x if x in le.classes_ else le.classes_[0])
            self.test[c] = le.transform(self.test[c])

        # 轻量特征工程
        self.train['speed_curvature'] = self.train['speed_limit'] * self.train['curvature']
        self.test['speed_curvature'] = self.test['speed_limit'] * self.test['curvature']
        self.train['lanes_speed'] = self.train['num_lanes'] * self.train['speed_limit']
        self.test['lanes_speed'] = self.test['num_lanes'] * self.test['speed_limit']
        self.train['accidents_curvature'] = self.train['num_reported_accidents'] * self.train['curvature']
        self.test['accidents_curvature'] = self.test['num_reported_accidents'] * self.test['curvature']
        self.train['risk_factor_count'] = self.train[bool_cols].sum(axis=1)
        self.test['risk_factor_count'] = self.test[bool_cols].sum(axis=1)

        # 压缩数据类型以降低内存
        for c in num_cols + ['speed_curvature', 'lanes_speed', 'accidents_curvature']:
            if c in self.train.columns:
                self.train[c] = self.train[c].astype(np.float32)
            if c in self.test.columns:
                self.test[c] = self.test[c].astype(np.float32)
        for c in cat_cols:
            if c in self.train.columns:
                self.train[c] = self.train[c].astype(np.int16)
            if c in self.test.columns:
                self.test[c] = self.test[c].astype(np.int16)
        for c in bool_cols + ['risk_factor_count']:
            if c in self.train.columns:
                self.train[c] = self.train[c].astype(np.int8)
            if c in self.test.columns:
                self.test[c] = self.test[c].astype(np.int8)

        self.features = self.train.drop(['id','accident_risk'],axis=1)
        self.target = self.train['accident_risk']

    def kfold_train(self):
        # 根据目标分布分层，提升验证稳定性
        bins = np.clip((self.target.values * 10).astype(int), 0, 9)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        # 安全构建 LGB/XGB（若GPU不可用或构造失败，自动回退CPU参数）
        lgb_params = dict(n_estimators=1500, learning_rate=0.03, subsample=0.8,
                          colsample_bytree=0.8, num_leaves=31, reg_alpha=0.1,
                          reg_lambda=0.1, random_state=42)
        if self.use_gpu:
            # 仅在GPU版lightgbm存在时这些参数才生效
            lgb_gpu_extra = dict(device_type='gpu', device='gpu', gpu_platform_id=0, gpu_device_id=0, verbosity=-1)
            try:
                tentative_lgb = lgb.LGBMRegressor(**{**lgb_params, **lgb_gpu_extra})
                # 运行时探测：用小样本快速试训，失败则回退CPU
                try:
                    sample_X = self.features.iloc[:1000]
                    sample_y = self.target.iloc[:1000]
                    tentative_lgb.fit(sample_X, sample_y)
                    print("LightGBM: 已启用 GPU(OpenCL/CUDA)")
                    # 重新构建一个干净的同参模型供后续正式训练
                    lgb_model = lgb.LGBMRegressor(**{**lgb_params, **lgb_gpu_extra})
                except Exception as _e:  # 包含 No OpenCL device found 等
                    print(f"LightGBM GPU不可用（{type(_e).__name__}），回退CPU")
                    lgb_model = lgb.LGBMRegressor(**lgb_params)
            except Exception:
                print("LightGBM GPU构造失败，回退CPU")
                lgb_model = lgb.LGBMRegressor(**lgb_params)
        else:
            lgb_model = lgb.LGBMRegressor(**lgb_params)

        xgb_params = dict(n_estimators=1500, learning_rate=0.03, subsample=0.8,
                          colsample_bytree=0.8, max_depth=6, reg_alpha=0.1,
                          reg_lambda=0.1, random_state=42, n_jobs=1)
        if self.use_gpu:
            # XGBoost 3.1+ 使用 device='cuda'，不再支持 gpu_id/predictor
            xgb_extra = dict(device='cuda', tree_method='hist')
            try:
                xgb_model = xgb.XGBRegressor(**{**xgb_params, **xgb_extra})
                print("XGBoost: 已启用 GPU (device='cuda')")
            except Exception:
                print("XGBoost GPU不可用，回退CPU(hist)")
                xgb_model = xgb.XGBRegressor(**{**xgb_params, **dict(tree_method='hist', device='cpu')})
        else:
            xgb_model = xgb.XGBRegressor(**{**xgb_params, **dict(tree_method='hist', device='cpu')})

        # 若检测到GPU，将CPU-only模型（RF/GB）适度降配，避免训练时间被CPU模型主导
        rf_estimators = 500 if not self.use_gpu else 200

        models = [
            ('rf', RandomForestRegressor(n_estimators=rf_estimators, max_depth=None, min_samples_split=4,
                                         max_features=0.8, random_state=42, n_jobs=-1)),
            ('lgb', lgb_model),
            ('xgb', xgb_model)
        ]
        stack = StackingRegressor(estimators=models, final_estimator=RidgeCV(), n_jobs=1)

        scores = []
        oof_preds = np.zeros(len(self.features), dtype=float)
        for tr, val in skf.split(self.features, bins):
            X_tr, X_val = self.features.iloc[tr].copy(), self.features.iloc[val].copy()
            y_tr, y_val = self.target.iloc[tr].copy(), self.target.iloc[val].copy()

            # 样本权重：高风险样本权重放大
            w_tr = np.ones(len(y_tr), dtype=float)
            w_tr[y_tr.values >= self.high_risk_threshold] *= self.sample_weight_high

            stack.fit(X_tr, y_tr, sample_weight=w_tr)
            p = stack.predict(X_val)
            oof_preds[val] = p
            mse = mean_squared_error(y_val, p)
            rmse = np.sqrt(mse)
            scores.append(rmse)

        # 基于OOF执行单调校准：缓解高端低估（带权）
        self.iso_calibrator = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True, out_of_bounds='clip')
        w_full_for_iso = np.ones(len(self.target), dtype=float)
        w_full_for_iso[self.target.values >= self.high_risk_threshold] *= self.sample_weight_high
        self.iso_calibrator.fit(oof_preds, self.target.values, sample_weight=w_full_for_iso)

        # 用全量数据带权重重训基模型
        X_full, y_full = self.features.copy(), self.target.copy()
        w_full = np.ones(len(y_full), dtype=float)
        w_full[y_full.values >= self.high_risk_threshold] *= self.sample_weight_high

        stack.fit(X_full, y_full, sample_weight=w_full)
        self.model = stack
        print(f"Mean Stratified CV RMSE: {np.mean(scores):.5f}")

        # 训练高分位数 LightGBM 辅助模型（专注上界预测）
        quant_params = dict(objective='quantile', alpha=self.quantile_alpha, n_estimators=1200,
                            learning_rate=0.03, subsample=0.8, colsample_bytree=0.8,
                            num_leaves=31, reg_alpha=0.1, reg_lambda=0.1, random_state=42)
        if self.use_gpu:
            gpu_extra = dict(device_type='gpu', device='gpu', gpu_platform_id=0, gpu_device_id=0, verbosity=-1)
            try:
                tentative_q = lgb.LGBMRegressor(**{**quant_params, **gpu_extra})
                # 小样本试训以探测GPU可用性
                try:
                    sample_X = self.features.iloc[:1000]
                    sample_y = self.target.iloc[:1000]
                    tentative_q.fit(sample_X, sample_y)
                    print("Quantile LightGBM: 已启用 GPU")
                    self.quantile_model = lgb.LGBMRegressor(**{**quant_params, **gpu_extra})
                except Exception as _qe:
                    print(f"Quantile LightGBM GPU不可用（{type(_qe).__name__}），回退CPU")
                    self.quantile_model = lgb.LGBMRegressor(**quant_params)
            except Exception:
                print("Quantile LightGBM GPU构造失败，回退CPU")
                self.quantile_model = lgb.LGBMRegressor(**quant_params)
        else:
            self.quantile_model = lgb.LGBMRegressor(**quant_params)

        # 量化模型同样使用样本权重
        self.quantile_model.fit(self.features, self.target, sample_weight=w_full)

    def predict(self):
        test_X = self.test.drop(['id'],axis=1)
        preds = self.model.predict(test_X)
        # 应用单调校准（若存在）
        if self.iso_calibrator is not None:
            preds = self.iso_calibrator.predict(preds)
        # 与高分位模型做上行保守融合（提升顶端预测）
        if self.quantile_model is not None and self.blend_alpha > 0:
            q_pred = self.quantile_model.predict(test_X)
            blend = self.blend_alpha * q_pred + (1 - self.blend_alpha) * preds
            preds = np.maximum(preds, blend)
        preds = np.clip(preds,0,1)
        sub = pd.DataFrame({'id': self.test['id'], 'accident_risk': preds})
        sub.to_csv('submission.csv', index=False)
        print("Saved submission.csv")

    def save_model(self):
        joblib.dump(self.model, 'stacked_model.pkl')
        print("Model saved.")

if __name__ == '__main__':
    r = RoadAccidentPredictorV2()
    r.load_data()
    r.preprocess()
    r.kfold_train()
    r.predict()
    r.save_model()
