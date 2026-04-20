import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, VotingRegressor, ExtraTreesRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.preprocessing import LabelEncoder, StandardScaler, PolynomialFeatures, RobustScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.feature_selection import SelectKBest, f_regression, RFE, SelectFromModel
from sklearn.isotonic import IsotonicRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import mean_absolute_percentage_error, median_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib
import os
from scipy import stats
from scipy.optimize import minimize
import time
from sklearn.utils.class_weight import compute_sample_weight
try:
    from imblearn.over_sampling import SMOTE
    SMOTE_AVAILABLE = True
except ImportError:
    print("警告: imblearn不可用，将跳过SMOTE过采样")
    SMOTE_AVAILABLE = False
import xgboost as xgb
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')

class RoadAccidentPredictor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.model = None
        self.high_risk_model = None
        self.high_risk_classifier = None
        self.use_high_risk_strategy = True
        self.high_risk_threshold = 0.85  # 降低高风险阈值
        self.selected_features = None
        self.feature_importance_threshold = 0.01
        self.cv_folds = 5
        self.model_save_path = "saved_models"
        self.feature_save_path = "saved_features"
        # GPU 开关（自动检测）
        self.use_gpu = False
        self._detect_gpu()

    def _detect_gpu(self):
        """检测是否有可用的 GPU（CUDA/OpenCL），用于 XGBoost/LightGBM 加速"""
        gpu_found = False
        # 方式1: cupy（CUDA）
        try:
            import cupy  # type: ignore  # noqa: F401
            from cupy.cuda import runtime as _cupy_runtime  # type: ignore
            gpu_found = _cupy_runtime.getDeviceCount() > 0
        except Exception:
            pass
        # 方式2: PyTorch（CUDA）
        if not gpu_found:
            try:
                import torch  # noqa: F401
                gpu_found = hasattr(torch, 'cuda') and torch.cuda.is_available()
            except Exception:
                pass
        # 方式3: LightGBM GPU 可用性简单探测（若安装了GPU版本会正常工作，具体在训练时再回退）
        self.use_gpu = bool(gpu_found)
        print(f"GPU可用: {self.use_gpu}")
        
    def load_data(self, train_path='train.csv', test_path='test.csv'):
        """加载训练和测试数据"""
        print("正在加载数据...")
        self.train_data = pd.read_csv(train_path)
        self.test_data = pd.read_csv(test_path)
        
        print(f"训练集形状: {self.train_data.shape}")
        print(f"测试集形状: {self.test_data.shape}")
        
        return self.train_data, self.test_data
    
    def analyze_data(self):
        """分析数据特征"""
        print("\n=== 数据基本信息 ===")
        print(self.train_data.info())
        
        print("\n=== 目标变量分布 ===")
        print(self.train_data['accident_risk'].describe())
        
        # 分析高风险样本分布
        high_risk_samples = self.train_data[self.train_data['accident_risk'] > self.high_risk_threshold]
        print(f"\n=== 高风险样本分析 (accident_risk > {self.high_risk_threshold}) ===")
        print(f"高风险样本数量: {len(high_risk_samples)}")
        print(f"高风险样本占比: {len(high_risk_samples) / len(self.train_data) * 100:.2f}%")
        
        if len(high_risk_samples) > 0:
            print(f"高风险样本风险值范围: {high_risk_samples['accident_risk'].min():.4f} - {high_risk_samples['accident_risk'].max():.4f}")
            print(f"高风险样本平均风险值: {high_risk_samples['accident_risk'].mean():.4f}")
            
            # 分析高风险样本的特征分布
            print("\n高风险样本特征分布:")
            categorical_cols = ['road_type', 'lighting', 'weather', 'time_of_day']
            for col in categorical_cols:
                print(f"\n{col} (高风险样本):")
                print(high_risk_samples[col].value_counts())
        
        print("\n=== 分类变量分布 ===")
        categorical_cols = ['road_type', 'lighting', 'weather', 'time_of_day']
        for col in categorical_cols:
            print(f"\n{col}:")
            print(self.train_data[col].value_counts())
        
        print("\n=== 数值变量相关性 ===")
        numerical_cols = ['num_lanes', 'curvature', 'speed_limit', 'num_reported_accidents']
        corr_matrix = self.train_data[numerical_cols + ['accident_risk']].corr()
        print(corr_matrix['accident_risk'].sort_values(ascending=False))
        
        
        
    def preprocess_data(self):
        """数据预处理"""
        print("\n=== 开始数据预处理 ===")
        
        # 分离特征和目标变量
        self.features = self.train_data.drop(['id', 'accident_risk'], axis=1)
        self.target = self.train_data['accident_risk']
        
        # 处理分类变量
        categorical_cols = ['road_type', 'lighting', 'weather', 'time_of_day']
        
        for col in categorical_cols:
            le = LabelEncoder()
            self.features[col] = le.fit_transform(self.features[col])
            self.label_encoders[col] = le
            
            # 对测试集应用相同的编码
            self.test_data[col] = le.transform(self.test_data[col])
        
        # 处理布尔变量
        boolean_cols = ['road_signs_present', 'public_road', 'holiday', 'school_season']
        for col in boolean_cols:
            self.features[col] = self.features[col].astype(int)
            self.test_data[col] = self.test_data[col].astype(int)
        
        print("数据预处理完成")
        print(f"特征数量: {self.features.shape[1]}")
        print(f"特征列名: {list(self.features.columns)}")
        
        # 数据清理和缺失值处理
        self.clean_data()
        
        # 特征工程
        self.create_features()
        
    def clean_data(self):
        """清理数据和处理缺失值"""
        print("\n=== 开始数据清理 ===")
        
        # 检查缺失值
        print("检查缺失值...")
        missing_train = self.features.isnull().sum()
        missing_test = self.test_data.drop(['id'], axis=1).isnull().sum()
        
        if missing_train.sum() > 0:
            print("训练集缺失值:")
            print(missing_train[missing_train > 0])
        
        if missing_test.sum() > 0:
            print("测试集缺失值:")
            print(missing_test[missing_test > 0])
        
        # 处理缺失值
        print("处理缺失值...")
        
        # 数值特征：用中位数填充
        numerical_cols = ['num_lanes', 'curvature', 'speed_limit', 'num_reported_accidents']
        for col in numerical_cols:
            if col in self.features.columns:
                median_val = self.features[col].median()
                self.features[col].fillna(median_val, inplace=True)
                self.test_data[col].fillna(median_val, inplace=True)
        
        # 分类特征：用众数填充
        categorical_cols = ['road_type', 'lighting', 'weather', 'time_of_day']
        for col in categorical_cols:
            if col in self.features.columns:
                mode_val = self.features[col].mode()[0] if len(self.features[col].mode()) > 0 else 'unknown'
                self.features[col].fillna(mode_val, inplace=True)
                self.test_data[col].fillna(mode_val, inplace=True)
        
        # 布尔特征：用False填充
        boolean_cols = ['road_signs_present', 'public_road', 'holiday', 'school_season']
        for col in boolean_cols:
            if col in self.features.columns:
                self.features[col].fillna(False, inplace=True)
                self.test_data[col].fillna(False, inplace=True)
        
        # 检查是否还有缺失值
        remaining_missing = self.features.isnull().sum().sum()
        if remaining_missing > 0:
            print(f"警告: 仍有 {remaining_missing} 个缺失值")
            # 用0填充剩余的缺失值
            self.features.fillna(0, inplace=True)
            self.test_data.drop(['id'], axis=1).fillna(0, inplace=True)
        else:
            print("所有缺失值已处理完成")
        
        # 检查无穷值
        print("检查无穷值...")
        inf_count_train = np.isinf(self.features.select_dtypes(include=[np.number])).sum().sum()
        inf_count_test = np.isinf(self.test_data.select_dtypes(include=[np.number])).sum().sum()
        
        if inf_count_train > 0 or inf_count_test > 0:
            print(f"发现无穷值 - 训练集: {inf_count_train}, 测试集: {inf_count_test}")
            # 用0替换无穷值
            self.features.replace([np.inf, -np.inf], 0, inplace=True)
            self.test_data.replace([np.inf, -np.inf], 0, inplace=True)
            print("无穷值已替换为0")
        
        print("数据清理完成")
        
        # 最终验证：确保没有NaN或无穷值
        self.validate_data_quality()
        
    def validate_data_quality(self):
        """验证数据质量"""
        print("\n=== 数据质量验证 ===")
        
        # 检查训练集
        nan_count_train = self.features.isnull().sum().sum()
        inf_count_train = np.isinf(self.features.select_dtypes(include=[np.number])).sum().sum()
        
        # 检查测试集
        test_features_only = self.test_data.drop(['id'], axis=1)
        nan_count_test = test_features_only.isnull().sum().sum()
        inf_count_test = np.isinf(test_features_only.select_dtypes(include=[np.number])).sum().sum()
        
        print(f"训练集 - NaN: {nan_count_train}, 无穷值: {inf_count_train}")
        print(f"测试集 - NaN: {nan_count_test}, 无穷值: {inf_count_test}")
        
        # 如果有问题，强制清理
        if nan_count_train > 0 or inf_count_train > 0 or nan_count_test > 0 or inf_count_test > 0:
            print("发现数据质量问题，进行强制清理...")
            
            # 强制填充所有NaN
            self.features.fillna(0, inplace=True)
            test_features_only.fillna(0, inplace=True)
            
            # 强制替换所有无穷值
            self.features.replace([np.inf, -np.inf], 0, inplace=True)
            test_features_only.replace([np.inf, -np.inf], 0, inplace=True)
            
            # 更新测试集
            self.test_data = pd.concat([self.test_data[['id']], test_features_only], axis=1)
            
            print("强制清理完成")
            
            # 再次验证
            nan_count_train = self.features.isnull().sum().sum()
            inf_count_train = np.isinf(self.features.select_dtypes(include=[np.number])).sum().sum()
            nan_count_test = test_features_only.isnull().sum().sum()
            inf_count_test = np.isinf(test_features_only.select_dtypes(include=[np.number])).sum().sum()
            
            print(f"清理后 - 训练集 NaN: {nan_count_train}, 无穷值: {inf_count_train}")
            print(f"清理后 - 测试集 NaN: {nan_count_test}, 无穷值: {inf_count_test}")
        
        # 检查数据类型
        print("检查数据类型...")
        for col in self.features.columns:
            if self.features[col].dtype == 'object':
                print(f"警告: 列 '{col}' 仍为object类型，尝试转换...")
                try:
                    self.features[col] = pd.to_numeric(self.features[col], errors='coerce')
                    test_features_only[col] = pd.to_numeric(test_features_only[col], errors='coerce')
                    # 填充转换失败的NaN
                    self.features[col].fillna(0, inplace=True)
                    test_features_only[col].fillna(0, inplace=True)
                    print(f"列 '{col}' 已转换为数值类型")
                except:
                    print(f"列 '{col}' 无法转换为数值类型，保持原样")
        
        print("数据质量验证完成")
        
    def create_features(self):
        """创建新特征"""
        print("\n=== 开始特征工程 ===")
        
        # 创建交互特征
        self.features['speed_curvature'] = self.features['speed_limit'] * self.features['curvature']
        self.features['lanes_speed'] = self.features['num_lanes'] * self.features['speed_limit']
        self.features['accidents_curvature'] = self.features['num_reported_accidents'] * self.features['curvature']
        
        # 创建风险组合特征
        risk_factors = ['road_signs_present', 'public_road', 'holiday', 'school_season']
        self.features['risk_factor_count'] = self.features[risk_factors].sum(axis=1)
        
        # 创建时间与风险等级特征（注意：此时分类列已被LabelEncoder编码为整数，直接使用编码值）
        self.features['time_numeric'] = self.features['time_of_day'].astype(int)
        self.features['weather_risk'] = self.features['weather'].astype(int)
        self.features['lighting_risk'] = self.features['lighting'].astype(int)
        self.features['road_risk'] = self.features['road_type'].astype(int)
        
        # 创建综合风险评分
        self.features['composite_risk'] = (
            self.features['weather_risk'] + 
            self.features['lighting_risk'] + 
            self.features['road_risk'] + 
            self.features['risk_factor_count']
        )
        
        # 对测试集应用相同的特征工程
        test_features = self.test_data.drop(['id'], axis=1)
        
        # 交互特征
        test_features['speed_curvature'] = test_features['speed_limit'] * test_features['curvature']
        test_features['lanes_speed'] = test_features['num_lanes'] * test_features['speed_limit']
        test_features['accidents_curvature'] = test_features['num_reported_accidents'] * test_features['curvature']
        
        # 风险组合特征
        test_features['risk_factor_count'] = test_features[risk_factors].sum(axis=1)
        
        # 时间与风险等级特征（测试集同样直接使用已编码整数）
        test_features['time_numeric'] = test_features['time_of_day'].astype(int)
        test_features['weather_risk'] = test_features['weather'].astype(int)
        test_features['lighting_risk'] = test_features['lighting'].astype(int)
        test_features['road_risk'] = test_features['road_type'].astype(int)
        
        # 综合风险评分
        test_features['composite_risk'] = (
            test_features['weather_risk'] + 
            test_features['lighting_risk'] + 
            test_features['road_risk'] + 
            test_features['risk_factor_count']
        )
        
        # 更新测试集
        self.test_data = pd.concat([self.test_data[['id']], test_features], axis=1)
        
        print(f"特征工程完成，新特征数量: {self.features.shape[1]}")
        print(f"新增特征: {[col for col in self.features.columns if col not in ['road_type', 'lighting', 'weather', 'time_of_day', 'road_signs_present', 'public_road', 'holiday', 'school_season', 'num_lanes', 'curvature', 'speed_limit', 'num_reported_accidents']]}")
        
        # 特征工程后再次验证数据质量
        self.validate_data_quality()
        
    def create_sample_weights(self, y_train):
        """创建样本权重，对高风险样本给予更高权重"""
        print("\n=== 创建样本权重 ===")
        
        # 基于风险值创建权重
        weights = np.ones(len(y_train))
        
        # 对高风险样本给予更高权重
        high_risk_mask = y_train > self.high_risk_threshold
        weights[high_risk_mask] = 20.0  # 高风险样本权重为20
        
        # 对中等风险样本给予中等权重
        medium_risk_mask = (y_train > 0.7) & (y_train <= self.high_risk_threshold)
        weights[medium_risk_mask] = 5.0  # 中等风险样本权重为5
        
        print(f"高风险样本权重: {weights[high_risk_mask][0] if np.any(high_risk_mask) else 'N/A'}")
        print(f"中等风险样本权重: {weights[medium_risk_mask][0] if np.any(medium_risk_mask) else 'N/A'}")
        print(f"低风险样本权重: {weights[~(high_risk_mask | medium_risk_mask)][0] if np.any(~(high_risk_mask | medium_risk_mask)) else 'N/A'}")
        
        return weights
    
    def apply_oversampling(self, X_train, y_train):
        """应用SMOTE过采样技术增加高风险样本"""
        print("\n=== 应用过采样技术 ===")
        
        if not SMOTE_AVAILABLE:
            print("SMOTE不可用，跳过过采样")
            return X_train, y_train
        
        # 将连续的风险值转换为分类标签用于SMOTE
        # 创建风险等级标签
        risk_labels = np.zeros(len(y_train))
        risk_labels[y_train > self.high_risk_threshold] = 2  # 高风险
        risk_labels[(y_train > 0.7) & (y_train <= self.high_risk_threshold)] = 1  # 中等风险
        risk_labels[y_train <= 0.7] = 0  # 低风险
        
        print(f"过采样前各类别样本数量:")
        unique, counts = np.unique(risk_labels, return_counts=True)
        for label, count in zip(unique, counts):
            risk_level = ['低风险', '中等风险', '高风险'][int(label)]
            print(f"  {risk_level}: {count}")
        
        # 检查是否有足够的高风险样本进行过采样
        high_risk_count = np.sum(risk_labels == 2)
        if high_risk_count < 2:
            print("警告: 高风险样本数量不足，跳过过采样")
            return X_train, y_train
        
        try:
            # 应用SMOTE
            smote = SMOTE(random_state=42, k_neighbors=min(high_risk_count-1, 3))
            X_resampled, risk_labels_resampled = smote.fit_resample(X_train, risk_labels)
            
            # 将分类标签转换回连续的风险值
            y_resampled = np.zeros(len(risk_labels_resampled))
            
            # 为每个风险等级生成合理的风险值
            for i, label in enumerate(risk_labels_resampled):
                if label == 0:  # 低风险
                    y_resampled[i] = np.random.uniform(0.1, 0.7)
                elif label == 1:  # 中等风险
                    y_resampled[i] = np.random.uniform(0.7, self.high_risk_threshold)
                else:  # 高风险
                    y_resampled[i] = np.random.uniform(self.high_risk_threshold, 1.0)
            
            print(f"过采样后各类别样本数量:")
            unique, counts = np.unique(risk_labels_resampled, return_counts=True)
            for label, count in zip(unique, counts):
                risk_level = ['低风险', '中等风险', '高风险'][int(label)]
                print(f"  {risk_level}: {count}")
            
            print(f"过采样完成: {len(X_train)} -> {len(X_resampled)} 样本")
            return X_resampled, y_resampled
            
        except Exception as e:
            print(f"过采样失败: {e}")
            print("使用原始数据")
            return X_train, y_train
    
    def train_high_risk_model(self, X_train, y_train):
        """训练专门的高风险预测模型"""
        print("\n=== 训练高风险专门模型 ===")
        
        # 筛选高风险样本
        high_risk_mask = y_train > self.high_risk_threshold
        X_high_risk = X_train[high_risk_mask]
        y_high_risk = y_train[high_risk_mask]
        
        if len(X_high_risk) < 5:
            print(f"警告: 高风险样本数量不足 ({len(X_high_risk)})，跳过高风险模型训练")
            return None
        
        print(f"高风险样本数量: {len(X_high_risk)}")
        
        # 使用专门针对高风险样本的模型；若GPU可用则使用XGBoost GPU
        if self.use_gpu:
            print("高风险模型使用 XGBoost GPU")
            high_risk_model = xgb.XGBRegressor(
                n_estimators=400,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method='gpu_hist',
                predictor='gpu_predictor',
                gpu_id=0,
                random_state=42
            )
        else:
            high_risk_model = GradientBoostingRegressor(
                n_estimators=300,
                max_depth=8,
                learning_rate=0.05,
                subsample=0.8,
                random_state=42
            )
        
        # 训练高风险模型
        high_risk_model.fit(X_high_risk, y_high_risk)
        
        print("高风险专门模型训练完成")
        return high_risk_model
    
    def hyperparameter_tuning(self, X_train, y_train, model_name, model_class, param_grid, cv=3):
        """超参数调优"""
        print(f"\n=== {model_name} 超参数调优 ===")
        
        # 使用随机搜索进行超参数调优（比网格搜索更快）
        random_search = RandomizedSearchCV(
            estimator=model_class,
            param_distributions=param_grid,
            n_iter=20,  # 随机搜索20次
            cv=cv,
            scoring='neg_mean_squared_error',
            random_state=42,
            n_jobs=-1,
            verbose=1
        )
        
        random_search.fit(X_train, y_train)
        
        print(f"最佳参数: {random_search.best_params_}")
        print(f"最佳分数: {-random_search.best_score_:.4f}")
        
        return random_search.best_estimator_
    
    def advanced_feature_selection(self, X_train, y_train, X_val, y_val):
        """高级特征选择"""
        print("\n=== 高级特征选择 ===")
        
        # 1. 基于相关性的特征选择
        correlations = np.abs(np.corrcoef(X_train.T, y_train)[:-1, -1])
        correlation_threshold = 0.05
        high_corr_features = np.where(correlations > correlation_threshold)[0]
        
        print(f"基于相关性选择特征: {len(high_corr_features)}/{X_train.shape[1]}")
        
        # 2. 基于随机森林的特征重要性选择
        rf_selector = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_selector.fit(X_train, y_train)
        
        feature_importance = rf_selector.feature_importances_
        importance_threshold = np.percentile(feature_importance, 70)  # 保留前30%的特征
        important_features = np.where(feature_importance > importance_threshold)[0]
        
        print(f"基于重要性选择特征: {len(important_features)}/{X_train.shape[1]}")
        
        # 3. 递归特征消除
        rfe_selector = RFE(
            estimator=RandomForestRegressor(n_estimators=50, random_state=42),
            n_features_to_select=min(20, X_train.shape[1]//2)
        )
        rfe_selector.fit(X_train, y_train)
        rfe_features = np.where(rfe_selector.support_)[0]
        
        print(f"基于RFE选择特征: {len(rfe_features)}/{X_train.shape[1]}")
        
        # 4. 综合选择：取交集
        selected_features = np.intersect1d(
            np.intersect1d(high_corr_features, important_features),
            rfe_features
        )
        
        if len(selected_features) < 5:
            # 如果交集太小，使用并集
            selected_features = np.union1d(
                np.union1d(high_corr_features, important_features),
                rfe_features
            )
        
        print(f"最终选择特征数量: {len(selected_features)}")
        
        return selected_features
    
    def outlier_detection_and_removal(self, X_train, y_train):
        """异常值检测和处理 - 保护高风险样本"""
        print("\n=== 异常值检测和处理 ===")
        
        # 使用IQR方法检测异常值
        Q1 = np.percentile(y_train, 25)
        Q3 = np.percentile(y_train, 75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # 只检测低端异常值，保护高风险样本
        low_outlier_mask = y_train < lower_bound
        high_outlier_mask = y_train > upper_bound
        
        low_outlier_count = np.sum(low_outlier_mask)
        high_outlier_count = np.sum(high_outlier_mask)
        
        print(f"检测到低端异常值: {low_outlier_count} 个")
        print(f"检测到高端异常值: {high_outlier_count} 个")
        
        # 分析高端异常值（高风险样本）
        if high_outlier_count > 0:
            high_outliers = y_train[high_outlier_mask]
            print(f"高端异常值范围: {high_outliers.min():.4f} - {high_outliers.max():.4f}")
            print(f"高端异常值平均: {high_outliers.mean():.4f}")
            
            # 检查这些是否真的是高风险样本
            high_risk_count = np.sum(high_outliers > self.high_risk_threshold)
            print(f"其中高风险样本数量: {high_risk_count}")
            
            if high_risk_count > 0:
                print("警告: 检测到的高端异常值包含高风险样本，将保留这些样本")
                # 只移除低端异常值
                outlier_mask = low_outlier_mask
            else:
                outlier_mask = low_outlier_mask | high_outlier_mask
        else:
            outlier_mask = low_outlier_mask
        
        outlier_count = np.sum(outlier_mask)
        
        if outlier_count > 0:
            print(f"将移除异常值: {outlier_count} 个 ({outlier_count/len(y_train)*100:.2f}%)")
            
            # 只移除低端异常值，保护高风险样本
            clean_mask = ~outlier_mask
            X_clean = X_train[clean_mask]
            y_clean = y_train[clean_mask]
            print(f"清理后样本数量: {len(y_clean)}")
            
            # 检查清理后是否还有高风险样本
            remaining_high_risk = np.sum(y_clean > self.high_risk_threshold)
            print(f"清理后剩余高风险样本: {remaining_high_risk} 个")
            
            return X_clean, y_clean
        
        return X_train, y_train
    
    def aggressive_high_risk_handling(self, X_train, y_train):
        """激进的高风险样本处理策略"""
        print("\n=== 激进的高风险样本处理策略 ===")
        
        # 1. 识别高风险样本
        high_risk_mask = y_train > self.high_risk_threshold
        high_risk_count = np.sum(high_risk_mask)
        
        print(f"原始高风险样本数量: {high_risk_count}")
        
        if high_risk_count < 100:  # 如果高风险样本太少
            print("高风险样本数量不足，实施激进策略...")
            
            # 2. 降低高风险阈值，增加训练样本
            medium_high_risk_mask = y_train > 0.8
            medium_high_risk_count = np.sum(medium_high_risk_mask)
            print(f"中等高风险样本数量 (>0.8): {medium_high_risk_count}")
            
            # 3. 人工生成高风险样本
            if medium_high_risk_count > 0:
                print("基于中等高风险样本生成更多高风险样本...")
                
                # 选择中等高风险样本
                medium_high_X = X_train[medium_high_risk_mask]
                medium_high_y = y_train[medium_high_risk_mask]
                
                # 生成新的高风险样本
                synthetic_samples = []
                synthetic_targets = []
                
                for i in range(min(200, medium_high_risk_count * 2)):  # 生成最多200个样本
                    # 随机选择一个中等高风险样本
                    idx = np.random.randint(0, len(medium_high_X))
                    
                    # 添加小量噪声
                    noise = np.random.normal(0, 0.01, medium_high_X.shape[1])
                    synthetic_sample = medium_high_X.iloc[idx] + noise if hasattr(medium_high_X, 'iloc') else medium_high_X[idx] + noise
                    
                    # 生成高风险目标值
                    synthetic_target = np.random.uniform(self.high_risk_threshold, 1.0)
                    
                    synthetic_samples.append(synthetic_sample)
                    synthetic_targets.append(synthetic_target)
                
                # 合并原始数据和合成数据
                if len(synthetic_samples) > 0:
                    synthetic_X = pd.DataFrame(synthetic_samples) if hasattr(X_train, 'iloc') else np.array(synthetic_samples)
                    synthetic_y = np.array(synthetic_targets)
                    
                    X_enhanced = pd.concat([X_train, synthetic_X], ignore_index=True) if hasattr(X_train, 'iloc') else np.vstack([X_train, synthetic_X])
                    y_enhanced = np.concatenate([y_train, synthetic_y])
                    
                    print(f"增强后样本数量: {len(y_enhanced)}")
                    print(f"增强后高风险样本数量: {np.sum(y_enhanced > self.high_risk_threshold)}")
                    
                    return X_enhanced, y_enhanced
        
        return X_train, y_train
    
    def kfold_cross_validation(self, X_train, y_train, models_config):
        """KFold交叉验证训练多个模型"""
        print(f"\n=== KFold交叉验证训练 (K={self.cv_folds}) ===")
        
        kfold = KFold(n_splits=self.cv_folds, shuffle=True, random_state=42)
        model_scores = {}
        cv_predictions = {}
        
        for name, config in models_config.items():
            print(f"\n训练和验证 {name}...")
            
            # 存储每个fold的预测结果
            fold_predictions = []
            fold_scores = []
            
            for fold, (train_idx, val_idx) in enumerate(kfold.split(X_train)):
                print(f"  Fold {fold + 1}/{self.cv_folds}")
                
                # 分割数据
                X_fold_train = X_train.iloc[train_idx] if hasattr(X_train, 'iloc') else X_train[train_idx]
                y_fold_train = y_train[train_idx]
                X_fold_val = X_train.iloc[val_idx] if hasattr(X_train, 'iloc') else X_train[val_idx]
                y_fold_val = y_train[val_idx]
                
                # 超参数调优
                tuned_model = self.hyperparameter_tuning(
                    X_fold_train, y_fold_train, 
                    f"{name}_fold{fold+1}", config['model'], config['params'], cv=2
                )
                
                # 预测
                y_pred = tuned_model.predict(X_fold_val)
                fold_predictions.extend(y_pred)
                fold_scores.append(mean_squared_error(y_fold_val, y_pred))
            
            # 计算平均性能
            avg_score = np.mean(fold_scores)
            cv_predictions[name] = np.array(fold_predictions)
            model_scores[name] = {'mse': avg_score, 'model': tuned_model}
            
            print(f"{name} - 平均MSE: {avg_score:.4f}")
        
        return model_scores, cv_predictions
    
    def create_stacking_regressor(self, model_scores, X_train, y_train):
        """创建StackingRegressor集成模型"""
        print("\n=== 创建StackingRegressor集成模型 ===")
        
        # 选择表现最好的3个模型作为基础模型
        top_models = sorted(model_scores.items(), key=lambda x: x[1]['mse'])[:3]
        print(f"选择前3个模型进行Stacking: {[name for name, _ in top_models]}")
        
        # 创建基础估计器列表
        estimators = [(name, score['model']) for name, score in top_models]
        
        # 创建StackingRegressor
        stacking_regressor = StackingRegressor(
            estimators=estimators,
            final_estimator=Ridge(alpha=1.0),
            cv=3,
            n_jobs=-1
        )
        
        # 训练Stacking模型
        stacking_regressor.fit(X_train, y_train)
        
        print("StackingRegressor训练完成")
        return stacking_regressor
    
    def train_high_risk_classifier(self, X_train, y_train):
        """训练高风险分类器"""
        print("\n=== 训练高风险分类器 ===")
        
        # 创建二分类标签
        high_risk_labels = (y_train > self.high_risk_threshold).astype(int)
        high_risk_count = np.sum(high_risk_labels)
        
        print(f"高风险样本数量: {high_risk_count}")
        
        if high_risk_count < 10:
            print("高风险样本数量不足，跳过高风险分类器训练")
            return None
        
        # 使用随机森林分类器
        classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            random_state=42,
            class_weight='balanced'  # 处理类别不平衡
        )
        
        classifier.fit(X_train, high_risk_labels)
        
        print("高风险分类器训练完成")
        return classifier
    
    def auto_feature_importance_selection(self, X_train, y_train):
        """基于重要性自动筛选特征"""
        print("\n=== 自动重要性特征筛选 ===")
        
        # 使用随机森林计算特征重要性
        rf_selector = RandomForestRegressor(n_estimators=100, random_state=42)
        rf_selector.fit(X_train, y_train)
        
        feature_importance = rf_selector.feature_importances_
        
        # 筛选重要性大于阈值的特征
        important_mask = feature_importance > self.feature_importance_threshold
        selected_features = np.where(important_mask)[0]
        
        print(f"原始特征数量: {X_train.shape[1]}")
        print(f"重要性阈值: {self.feature_importance_threshold}")
        print(f"筛选后特征数量: {len(selected_features)}")
        
        # 显示特征重要性
        if hasattr(X_train, 'columns'):
            feature_names = X_train.columns
        else:
            feature_names = [f'feature_{i}' for i in range(X_train.shape[1])]
        
        importance_df = pd.DataFrame({
            'feature': [feature_names[i] for i in range(len(feature_names))],
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        print("\n特征重要性排序:")
        print(importance_df.head(10))
        
        return selected_features, importance_df
    
    def bayesian_hyperparameter_optimization(self, X_train, y_train, model_class, param_bounds, n_calls=10, timeout_minutes=5):
        """贝叶斯优化超参数调优 - 优化版"""
        print(f"\n=== 贝叶斯优化超参数调优 (n_calls={n_calls}, 超时={timeout_minutes}分钟) ===")
        
        import signal
        import time
        from sklearn.model_selection import cross_val_score
        
        # 超时处理
        class TimeoutError(Exception):
            pass
        
        def timeout_handler(signum, frame):
            raise TimeoutError("优化超时")
        
        def objective(params):
            """目标函数 - 简化版"""
            try:
                # 创建模型实例
                model = model_class(**params)
                
                # 使用更少的交叉验证折数以加快速度
                scores = cross_val_score(model, X_train, y_train, cv=2, scoring='neg_mean_squared_error', n_jobs=1)
                return -scores.mean()  # 返回负值因为我们要最小化MSE
            except Exception as e:
                print(f"参数评估失败: {e}")
                return float('inf')
        
        # 使用scipy.optimize进行优化
        from scipy.optimize import differential_evolution
        
        # 转换参数边界
        bounds = []
        param_names = []
        for param_name, (min_val, max_val, param_type) in param_bounds.items():
            bounds.append((min_val, max_val))
            param_names.append((param_name, param_type))
        
        def objective_wrapper(x):
            """包装目标函数"""
            params = {}
            for i, (param_name, param_type) in enumerate(param_names):
                if param_type == 'int':
                    params[param_name] = int(x[i])
                else:
                    params[param_name] = x[i]
            return objective(params)
        
        # 设置超时
        signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(timeout_minutes * 60)  # 转换为秒
        
        try:
            # 执行优化 - 减少迭代次数
            result = differential_evolution(
                objective_wrapper, 
                bounds, 
                maxiter=min(n_calls, 10),  # 限制最大迭代次数
                seed=42,
                workers=1,  # 单线程避免冲突
                popsize=3   # 减少种群大小
            )
            
            # 转换最优参数
            best_params = {}
            for i, (param_name, param_type) in enumerate(param_names):
                if param_type == 'int':
                    best_params[param_name] = int(result.x[i])
                else:
                    best_params[param_name] = result.x[i]
            
            print(f"最优参数: {best_params}")
            print(f"最优分数: {result.fun:.4f}")
            
            return best_params
            
        except TimeoutError:
            print(f"优化超时 ({timeout_minutes}分钟)，使用默认参数")
            # 返回保守的默认参数
            default_params = {}
            for param_name, (min_val, max_val, param_type) in param_bounds.items():
                if param_type == 'int':
                    default_params[param_name] = int((min_val + max_val) / 2)
                else:
                    default_params[param_name] = (min_val + max_val) / 2
            return default_params
            
        finally:
            signal.alarm(0)  # 取消超时
    
    def advanced_feature_engineering(self, X_train, y_train):
        """高级特征工程"""
        print("\n=== 高级特征工程 ===")
        
        # 创建多项式特征
        poly_features = PolynomialFeatures(degree=2, include_bias=False, interaction_only=True)
        X_poly = poly_features.fit_transform(X_train)
        
        print(f"多项式特征数量: {X_poly.shape[1]}")
        
        # 创建统计特征
        X_stats = X_train.copy()
        
        # 数值特征的统计特征
        numerical_cols = X_train.select_dtypes(include=[np.number]).columns
        
        for col in numerical_cols:
            # 滚动统计特征
            X_stats[f'{col}_rolling_mean'] = X_train[col].rolling(window=5, min_periods=1).mean()
            X_stats[f'{col}_rolling_std'] = X_train[col].rolling(window=5, min_periods=1).std()
            
            # 分位数特征
            X_stats[f'{col}_quantile_25'] = X_train[col].quantile(0.25)
            X_stats[f'{col}_quantile_75'] = X_train[col].quantile(0.75)
        
        # 创建交互特征
        for i, col1 in enumerate(numerical_cols[:5]):  # 限制特征数量
            for col2 in numerical_cols[i+1:6]:
                X_stats[f'{col1}_x_{col2}'] = X_train[col1] * X_train[col2]
                X_stats[f'{col1}_div_{col2}'] = X_train[col1] / (X_train[col2] + 1e-8)
        
        # 处理无穷值和NaN
        X_stats = X_stats.replace([np.inf, -np.inf], np.nan)
        X_stats = X_stats.fillna(X_stats.median())
        
        print(f"增强后特征数量: {X_stats.shape[1]}")
        
        return X_stats
    
    def model_calibration(self, model, X_val, y_val):
        """模型校准"""
        print("\n=== 模型校准 ===")
        
        # 获取模型预测
        predictions = model.predict(X_val)
        
        # 使用Isotonic回归校准
        calibrator = IsotonicRegression(out_of_bounds='clip')
        calibrator.fit(predictions, y_val)
        
        # 评估校准效果
        calibrated_predictions = calibrator.predict(predictions)
        
        original_mse = mean_squared_error(y_val, predictions)
        calibrated_mse = mean_squared_error(y_val, calibrated_predictions)
        
        print(f"原始MSE: {original_mse:.4f}")
        print(f"校准后MSE: {calibrated_mse:.4f}")
        print(f"改进: {((original_mse - calibrated_mse) / original_mse * 100):.2f}%")
        
        return calibrator
    
    def early_stopping_monitor(self, model, X_train, y_train, X_val, y_val, patience=10):
        """早停机制监控"""
        print(f"\n=== 早停机制监控 (patience={patience}) ===")
        
        best_score = float('inf')
        patience_counter = 0
        best_model = None
        
        # 对于支持增量学习的模型
        if hasattr(model, 'warm_start') and model.warm_start:
            n_estimators = model.n_estimators
            model.n_estimators = 1
            
            for epoch in range(n_estimators):
                # 训练一个epoch
                model.fit(X_train, y_train)
                
                # 验证性能
                val_predictions = model.predict(X_val)
                val_score = mean_squared_error(y_val, val_predictions)
                
                if val_score < best_score:
                    best_score = val_score
                    patience_counter = 0
                    best_model = model.__class__(**model.get_params())
                    best_model.fit(X_train, y_train)
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    print(f"早停触发，在第{epoch+1}轮停止")
                    break
            
            return best_model
        else:
            print("模型不支持早停机制")
            return model
    
    def comprehensive_model_evaluation(self, model, X_test, y_test):
        """综合模型评估"""
        print("\n=== 综合模型评估 ===")
        
        predictions = model.predict(X_test)
        
        metrics = {
            'MSE': mean_squared_error(y_test, predictions),
            'RMSE': np.sqrt(mean_squared_error(y_test, predictions)),
            'MAE': mean_absolute_error(y_test, predictions),
            'MAPE': mean_absolute_percentage_error(y_test, predictions),
            'MedAE': median_absolute_error(y_test, predictions),
            'R²': r2_score(y_test, predictions)
        }
        
        # 高风险样本专门评估
        high_risk_mask = y_test > self.high_risk_threshold
        if np.any(high_risk_mask):
            high_risk_metrics = {
                'High_Risk_MSE': mean_squared_error(y_test[high_risk_mask], predictions[high_risk_mask]),
                'High_Risk_MAE': mean_absolute_error(y_test[high_risk_mask], predictions[high_risk_mask]),
                'Underestimation_Rate': np.mean(predictions[high_risk_mask] < y_test[high_risk_mask]),
                'High_Risk_R²': r2_score(y_test[high_risk_mask], predictions[high_risk_mask])
            }
            metrics.update(high_risk_metrics)
        
        # 打印评估结果
        print("整体性能指标:")
        for metric, value in metrics.items():
            if metric.startswith('High_Risk'):
                continue
            print(f"  {metric}: {value:.4f}")
        
        if np.any(high_risk_mask):
            print("\n高风险样本性能指标:")
            for metric, value in high_risk_metrics.items():
                print(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def ensemble_weight_optimization(self, models, X_val, y_val):
        """集成权重优化"""
        print("\n=== 集成权重优化 ===")
        
        # 获取各模型的预测
        predictions = []
        for model in models:
            pred = model.predict(X_val)
            predictions.append(pred)
        
        predictions = np.array(predictions).T  # shape: (n_samples, n_models)
        
        def objective(weights):
            """优化目标函数"""
            weights = weights / np.sum(weights)  # 归一化权重
            ensemble_pred = np.dot(predictions, weights)
            return mean_squared_error(y_val, ensemble_pred)
        
        # 约束条件：权重和为1，权重非负
        constraints = {'type': 'eq', 'fun': lambda w: np.sum(w) - 1}
        bounds = [(0, 1) for _ in range(len(models))]
        
        # 初始权重（均匀分布）
        x0 = np.ones(len(models)) / len(models)
        
        # 优化权重
        result = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=constraints)
        
        optimal_weights = result.x / np.sum(result.x)
        
        print(f"最优权重: {optimal_weights}")
        print(f"权重优化后MSE: {result.fun:.4f}")
        
        return optimal_weights
    
    def save_model_and_features(self):
        """保存模型和特征状态"""
        print("\n=== 保存模型和特征状态 ===")
        
        # 创建保存目录
        os.makedirs(self.model_save_path, exist_ok=True)
        os.makedirs(self.feature_save_path, exist_ok=True)
        
        # 保存主模型
        if self.model is not None:
            joblib.dump(self.model, f"{self.model_save_path}/main_model.pkl")
            print("✓ 主模型已保存")
        
        # 保存高风险模型
        if self.high_risk_model is not None:
            joblib.dump(self.high_risk_model, f"{self.model_save_path}/high_risk_model.pkl")
            print("✓ 高风险模型已保存")
        
        # 保存高风险分类器
        if self.high_risk_classifier is not None:
            joblib.dump(self.high_risk_classifier, f"{self.model_save_path}/high_risk_classifier.pkl")
            print("✓ 高风险分类器已保存")
        
        # 保存特征选择器
        if self.selected_features is not None:
            joblib.dump(self.selected_features, f"{self.feature_save_path}/selected_features.pkl")
            print("✓ 特征选择器已保存")
        
        # 保存标签编码器
        joblib.dump(self.label_encoders, f"{self.feature_save_path}/label_encoders.pkl")
        print("✓ 标签编码器已保存")
        
        # 保存缩放器
        joblib.dump(self.scaler, f"{self.feature_save_path}/scaler.pkl")
        print("✓ 缩放器已保存")
        
        print("所有模型和特征状态已保存完成")
    
    def load_model_and_features(self):
        """加载模型和特征状态"""
        print("\n=== 加载模型和特征状态 ===")
        
        try:
            # 加载主模型
            if os.path.exists(f"{self.model_save_path}/main_model.pkl"):
                self.model = joblib.load(f"{self.model_save_path}/main_model.pkl")
                print("✓ 主模型已加载")
            
            # 加载高风险模型
            if os.path.exists(f"{self.model_save_path}/high_risk_model.pkl"):
                self.high_risk_model = joblib.load(f"{self.model_save_path}/high_risk_model.pkl")
                print("✓ 高风险模型已加载")
            
            # 加载高风险分类器
            if os.path.exists(f"{self.model_save_path}/high_risk_classifier.pkl"):
                self.high_risk_classifier = joblib.load(f"{self.model_save_path}/high_risk_classifier.pkl")
                print("✓ 高风险分类器已加载")
            
            # 加载特征选择器
            if os.path.exists(f"{self.feature_save_path}/selected_features.pkl"):
                self.selected_features = joblib.load(f"{self.feature_save_path}/selected_features.pkl")
                print("✓ 特征选择器已加载")
            
            # 加载标签编码器
            if os.path.exists(f"{self.feature_save_path}/label_encoders.pkl"):
                self.label_encoders = joblib.load(f"{self.feature_save_path}/label_encoders.pkl")
                print("✓ 标签编码器已加载")
            
            # 加载缩放器
            if os.path.exists(f"{self.feature_save_path}/scaler.pkl"):
                self.scaler = joblib.load(f"{self.feature_save_path}/scaler.pkl")
                print("✓ 缩放器已加载")
            
            return True
            
        except Exception as e:
            print(f"加载失败: {e}")
            return False
        
    def prepare_training_data(self):
        """准备训练数据"""
        print("\n=== 准备训练数据 ===")
        
        # 分割训练集和验证集
        X_train, X_val, y_train, y_val = train_test_split(
            self.features, self.target, test_size=0.2, random_state=42
        )
        
        # 异常值检测和处理（保护高风险样本）
        X_train, y_train = self.outlier_detection_and_removal(X_train, y_train)
        
        # 激进的高风险样本处理
        X_train, y_train = self.aggressive_high_risk_handling(X_train, y_train)
        
        return X_train, X_val, y_train, y_val
    
    def select_and_prepare_features(self, X_train, y_train, X_val, y_val):
        """特征选择和准备 - 增强版"""
        print("\n=== 特征选择和准备（增强版） ===")
        
        # 高级特征工程
        X_train_enhanced = self.advanced_feature_engineering(X_train, y_train)
        X_val_enhanced = self.advanced_feature_engineering(X_val, y_val)
        
        # 自动重要性特征筛选
        self.selected_features, importance_df = self.auto_feature_importance_selection(X_train_enhanced, y_train)
        
        # 应用特征选择
        X_train_selected = X_train_enhanced.iloc[:, self.selected_features] if hasattr(X_train_enhanced, 'iloc') else X_train_enhanced[:, self.selected_features]
        X_val_selected = X_val_enhanced.iloc[:, self.selected_features] if hasattr(X_val_enhanced, 'iloc') else X_val_enhanced[:, self.selected_features]
        
        # 应用过采样技术（如果启用）
        if self.use_high_risk_strategy:
            X_train_selected, y_train = self.apply_oversampling(X_train_selected, y_train)
        
        # 创建样本权重
        sample_weights = self.create_sample_weights(y_train)
        
        # 特征缩放
        X_train_scaled = self.scaler.fit_transform(X_train_selected)
        X_val_scaled = self.scaler.transform(X_val_selected)
        
        return X_train_selected, X_val_selected, y_train, y_val, sample_weights, X_train_scaled, X_val_scaled
    
    def train_base_models(self, X_train, y_train, use_fast_mode=True):
        """训练基础模型 - 使用贝叶斯优化或快速模式"""
        if use_fast_mode:
            print("\n=== 训练基础模型（快速模式） ===")
        else:
            print("\n=== 训练基础模型（贝叶斯优化） ===")
        
        # 定义模型和贝叶斯优化参数边界 - 优化版（减少搜索空间）
        try:
            models_config = {
                'Random Forest': {
                    'model_class': RandomForestRegressor,
                    'param_bounds': {
                        'n_estimators': (100, 200, 'int'),  # 减少范围
                        'max_depth': (8, 15, 'int'),        # 减少范围
                        'min_samples_split': (2, 8, 'int'), # 减少范围
                        'max_features': (0.7, 1.0, 'float') # 减少参数数量
                    }
                },
                'Gradient Boosting': {
                    'model_class': GradientBoostingRegressor,
                    'param_bounds': {
                        'n_estimators': (100, 200, 'int'),  # 减少范围
                        'max_depth': (3, 6, 'int'),         # 减少范围
                        'learning_rate': (0.05, 0.2, 'float'), # 减少范围
                        'subsample': (0.8, 1.0, 'float')   # 减少参数数量
                    }
                },
                'XGBoost': {
                    'model_class': xgb.XGBRegressor,
                    'param_bounds': {
                        'n_estimators': (100, 200, 'int'),  # 减少范围
                        'max_depth': (3, 6, 'int'),         # 减少范围
                        'learning_rate': (0.05, 0.2, 'float'), # 减少范围
                        'subsample': (0.8, 1.0, 'float')   # 减少参数数量
                    }
                },
                'LightGBM': {
                    'model_class': lgb.LGBMRegressor,
                    'param_bounds': {
                        'n_estimators': (100, 200, 'int'),  # 减少范围
                        'max_depth': (3, 6, 'int'),         # 减少范围
                        'learning_rate': (0.05, 0.2, 'float'), # 减少范围
                        'num_leaves': (31, 50, 'int')      # 减少参数数量
                    }
                }
            }
        except NameError:
            # 如果XGBoost或LightGBM不可用，使用基础模型
            print("注意: XGBoost或LightGBM不可用，使用基础模型")
            models_config = {
                'Random Forest': {
                    'model_class': RandomForestRegressor,
                    'param_bounds': {
                        'n_estimators': (100, 500, 'int'),
                        'max_depth': (5, 25, 'int'),
                        'min_samples_split': (2, 20, 'int'),
                        'min_samples_leaf': (1, 10, 'int')
                    }
                },
                'Gradient Boosting': {
                    'model_class': GradientBoostingRegressor,
                    'param_bounds': {
                        'n_estimators': (100, 500, 'int'),
                        'max_depth': (3, 10, 'int'),
                        'learning_rate': (0.01, 0.3, 'float'),
                        'subsample': (0.7, 1.0, 'float')
                    }
                }
            }
        
        model_scores = {}
        optimized_models = {}
        
        if use_fast_mode:
            # 快速模式：使用预设的最佳参数
            print("使用快速模式，跳过贝叶斯优化...")
            fast_params = {
                'Random Forest': {'n_estimators': 150, 'max_depth': 12, 'min_samples_split': 4, 'max_features': 0.8},
                'Gradient Boosting': {'n_estimators': 150, 'max_depth': 4, 'learning_rate': 0.1, 'subsample': 0.9},
                'XGBoost': {'n_estimators': 150, 'max_depth': 4, 'learning_rate': 0.1, 'subsample': 0.9},
                'LightGBM': {'n_estimators': 150, 'max_depth': 4, 'learning_rate': 0.1, 'num_leaves': 40}
            }
            
            for name, config in models_config.items():
                print(f"\n训练 {name} (快速模式)...")
                
                # 使用预设参数并在可用时注入GPU参数
                params = fast_params.get(name, {}).copy()
                if self.use_gpu and name == 'XGBoost':
                    params.update({'tree_method': 'gpu_hist', 'predictor': 'gpu_predictor', 'gpu_id': 0})
                    print("XGBoost 启用 GPU: tree_method=gpu_hist")
                if self.use_gpu and name == 'LightGBM':
                    params.update({'device_type': 'gpu', 'device': 'gpu', 'gpu_platform_id': 0, 'gpu_device_id': 0, 'verbosity': -1})
                    print("LightGBM 启用 GPU: device_type=gpu")
                optimized_model = config['model_class'](random_state=42, **params)
                
                # 简单评估
                from sklearn.model_selection import cross_val_score
                cv_scores = cross_val_score(optimized_model, X_train, y_train, cv=3, scoring='neg_mean_squared_error')
                avg_score = -cv_scores.mean()
                
                # 在评估后对模型进行完整拟合，供后续集成阶段直接使用
                optimized_model.fit(X_train, y_train)
                model_scores[name] = {'mse': avg_score, 'model': optimized_model}
                optimized_models[name] = optimized_model
                
                print(f"{name} - MSE: {avg_score:.4f}")
        else:
            # 贝叶斯优化模式
            for name, config in models_config.items():
                print(f"\n优化 {name}...")
                
                # 贝叶斯优化 - 减少调用次数
                best_params = self.bayesian_hyperparameter_optimization(
                    X_train, y_train, 
                    config['model_class'], 
                    config['param_bounds'],
                    n_calls=5,  # 大幅减少调用次数
                    timeout_minutes=3  # 设置3分钟超时
                )
                
                # 创建优化后的模型，并在可用时注入GPU参数
                extra_params = {}
                if self.use_gpu and name == 'XGBoost':
                    extra_params.update({'tree_method': 'gpu_hist', 'predictor': 'gpu_predictor', 'gpu_id': 0})
                    print("XGBoost 启用 GPU: tree_method=gpu_hist")
                if self.use_gpu and name == 'LightGBM':
                    extra_params.update({'device_type': 'gpu', 'device': 'gpu', 'gpu_platform_id': 0, 'gpu_device_id': 0, 'verbosity': -1})
                    print("LightGBM 启用 GPU: device_type=gpu")
                optimized_model = config['model_class'](random_state=42, **{**best_params, **extra_params})
                
                # 交叉验证评估
                from sklearn.model_selection import cross_val_score
                cv_scores = cross_val_score(optimized_model, X_train, y_train, cv=3, scoring='neg_mean_squared_error')
                avg_score = -cv_scores.mean()
                
                # 在评估后对模型进行完整拟合，供后续集成阶段直接使用
                optimized_model.fit(X_train, y_train)
                model_scores[name] = {'mse': avg_score, 'model': optimized_model}
                optimized_models[name] = optimized_model
                
                print(f"{name} - 优化后MSE: {avg_score:.4f}")
        
        return model_scores, optimized_models
    
    def create_ensemble_model(self, model_scores, X_train, y_train, X_val, y_val):
        """创建集成模型 - 增强版"""
        print("\n=== 创建集成模型（增强版） ===")
        
        # 创建StackingRegressor
        stacking_model = self.create_stacking_regressor(model_scores, X_train, y_train)
        
        # 选择最佳模型
        best_model_name = min(model_scores.keys(), key=lambda x: model_scores[x]['mse'])
        best_model = model_scores[best_model_name]['model']
        
        print(f"最佳单模型: {best_model_name}")
        print(f"最佳MSE: {model_scores[best_model_name]['mse']:.4f}")
        
        # 集成权重优化
        models_list = [score['model'] for score in model_scores.values()]
        optimal_weights = self.ensemble_weight_optimization(models_list, X_val, y_val)
        
        # 创建加权集成模型
        class WeightedEnsemble:
            def __init__(self, models, weights):
                self.models = models
                self.weights = weights
            
            def predict(self, X):
                predictions = []
                for model in self.models:
                    # 对 XGBoost/LightGBM 对象，如果启用了 GPU，仍然按常规 predict 即可
                    try:
                        pred = model.predict(X)
                    except Exception:
                        pred = model.predict(np.array(X))
                    predictions.append(pred)
                predictions = np.array(predictions)
                return np.average(predictions, axis=0, weights=self.weights)
        
        weighted_ensemble = WeightedEnsemble(models_list, optimal_weights)
        
        # 比较不同集成方法
        stacking_pred = stacking_model.predict(X_val)
        weighted_pred = weighted_ensemble.predict(X_val)
        
        stacking_mse = mean_squared_error(y_val, stacking_pred)
        weighted_mse = mean_squared_error(y_val, weighted_pred)
        
        print(f"Stacking MSE: {stacking_mse:.4f}")
        print(f"Weighted Ensemble MSE: {weighted_mse:.4f}")
        
        # 选择最佳集成方法
        if weighted_mse < stacking_mse:
            print("选择加权集成模型")
            self.model = weighted_ensemble
        else:
            print("选择Stacking模型")
            self.model = stacking_model
        
        self.use_scaled_features = False
        
        return self.model
    
    def train_specialized_models(self, X_train, y_train):
        """训练专门模型"""
        print("\n=== 训练专门模型 ===")
        
        # 训练高风险分类器
        self.high_risk_classifier = self.train_high_risk_classifier(X_train, y_train)
        
        # 训练高风险专门模型
        if self.use_high_risk_strategy:
            self.high_risk_model = self.train_high_risk_model(X_train, y_train)
    
    def train_model(self):
        """训练模型 - 精度优化版"""
        print("\n=== 开始模型训练（精度优化版） ===")
        
        # 1. 准备训练数据
        X_train, X_val, y_train, y_val = self.prepare_training_data()
        
        # 2. 特征选择和准备（增强版）
        X_train_selected, X_val_selected, y_train, y_val, sample_weights, X_train_scaled, X_val_scaled = self.select_and_prepare_features(X_train, y_train, X_val, y_val)
        
        # 3. 训练基础模型（快速模式）
        model_scores, optimized_models = self.train_base_models(X_train_selected, y_train, use_fast_mode=True)
        
        # 创建集成模型
        self.create_ensemble_model(model_scores, X_train_selected, y_train, X_val_selected, y_val)
        
        # 5. 模型校准
        calibrator = self.model_calibration(self.model, X_val_selected, y_val)
        self.calibrator = calibrator
        
        # 6. 早停机制（如果适用）
        if hasattr(self.model, 'warm_start'):
            self.model = self.early_stopping_monitor(self.model, X_train_selected, y_train, X_val_selected, y_val)
        
        # 7. 训练专门模型
        self.train_specialized_models(X_train_selected, y_train)
        
        # 8. 综合模型评估
        metrics = self.comprehensive_model_evaluation(self.model, X_val_selected, y_val)
        
        # 9. 保存模型和特征状态
        self.save_model_and_features()
        
        print("\n=== 模型训练完成（精度优化版） ===")
        return metrics
        
        # 定义模型和超参数网格
        try:
            models_config = {
                'Random Forest': {
                    'model': RandomForestRegressor(random_state=42),
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [10, 15, 20, None],
                        'min_samples_split': [2, 5, 10],
                        'min_samples_leaf': [1, 2, 4]
                    }
                },
                'Gradient Boosting': {
                    'model': GradientBoostingRegressor(random_state=42),
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [3, 6, 9],
                        'learning_rate': [0.01, 0.1, 0.2],
                        'subsample': [0.8, 0.9, 1.0]
                    }
                },
                'XGBoost': {
                    'model': xgb.XGBRegressor(random_state=42),
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [3, 6, 9],
                        'learning_rate': [0.01, 0.1, 0.2],
                        'subsample': [0.8, 0.9, 1.0]
                    }
                },
                'LightGBM': {
                    'model': lgb.LGBMRegressor(random_state=42, verbose=-1),
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [3, 6, 9],
                        'learning_rate': [0.01, 0.1, 0.2],
                        'num_leaves': [31, 50, 100]
                    }
                },
                'Extra Trees': {
                    'model': ExtraTreesRegressor(random_state=42),
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [10, 15, 20, None],
                        'min_samples_split': [2, 5, 10]
                    }
                }
            }
        except NameError:
            # 如果XGBoost或LightGBM不可用，使用基础模型
            print("注意: XGBoost或LightGBM不可用，使用基础模型")
            models_config = {
                'Random Forest': {
                    'model': RandomForestRegressor(random_state=42),
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [10, 15, 20, None],
                        'min_samples_split': [2, 5, 10]
                    }
                },
                'Gradient Boosting': {
                    'model': GradientBoostingRegressor(random_state=42),
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [3, 6, 9],
                        'learning_rate': [0.01, 0.1, 0.2]
                    }
                },
                'Extra Trees': {
                    'model': ExtraTreesRegressor(random_state=42),
                    'params': {
                        'n_estimators': [100, 200, 300],
                        'max_depth': [10, 15, 20, None]
                    }
                }
            }
        
        best_model = None
        best_score = float('inf')
        model_scores = {}
        
        print("训练各个模型并进行超参数调优...")
        for name, config in models_config.items():
            print(f"\n训练和调优 {name}...")
            
            # 超参数调优
            tuned_model = self.hyperparameter_tuning(
                X_train_selected, y_train, 
                name, config['model'], config['params']
            )
            
            # 预测
            y_pred = tuned_model.predict(X_val_selected)
            
            # 评估
            mse = mean_squared_error(y_val, y_pred)
            r2 = r2_score(y_val, y_pred)
            mae = mean_absolute_error(y_val, y_pred)
            
            # 专门评估高风险样本的预测效果
            high_risk_val_mask = y_val > self.high_risk_threshold
            if np.any(high_risk_val_mask):
                high_risk_mse = mean_squared_error(y_val[high_risk_val_mask], y_pred[high_risk_val_mask])
                high_risk_mae = mean_absolute_error(y_val[high_risk_val_mask], y_pred[high_risk_val_mask])
                print(f"{name} - MSE: {mse:.4f}, R²: {r2:.4f}, MAE: {mae:.4f}")
                print(f"  {name} (高风险样本) - MSE: {high_risk_mse:.4f}, MAE: {high_risk_mae:.4f}")
            else:
                print(f"{name} - MSE: {mse:.4f}, R²: {r2:.4f}, MAE: {mae:.4f}")
            
            model_scores[name] = {'mse': mse, 'r2': r2, 'mae': mae, 'model': tuned_model}
            
            if mse < best_score:
                best_score = mse
                best_model = tuned_model
                self.model = tuned_model
                self.use_scaled_features = False  # 树模型不需要缩放
        
        print(f"\n最佳模型: {type(self.model).__name__}")
        print(f"最佳MSE: {best_score:.4f}")
        
        # 交叉验证评估最佳模型
        print(f"\n对最佳模型进行交叉验证...")
        cv_scores = cross_val_score(self.model, 
                                  X_train_selected, 
                                  y_train, 
                                  cv=5, 
                                  scoring='neg_mean_squared_error')
        print(f"交叉验证MSE: {-cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # 特征重要性（如果是树模型）
        if hasattr(self.model, 'feature_importances_'):
            selected_feature_names = self.features.columns[self.selected_features]
            feature_importance = pd.DataFrame({
                'feature': selected_feature_names,
                'importance': self.model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            print("\n特征重要性 (Top 10):")
            print(feature_importance.head(10))
        
        # 训练高风险专门模型
        if self.use_high_risk_strategy:
            self.high_risk_model = self.train_high_risk_model(X_train_selected, y_train)
        
        # 创建集成模型
        self.create_ensemble_model(model_scores, X_train_selected, y_train, X_val_selected, y_val)
        
        # 评估高风险样本预测性能
        self.evaluate_high_risk_performance(X_val_selected, y_val)
        
            
    
    def make_predictions(self):
        """生成预测结果 - 双层结构（分类器+回归器）"""
        print("\n=== 生成预测结果 ===")
        
        # 准备测试集特征
        test_features = self.test_data.drop(['id'], axis=1)
        
        # 确保特征顺序一致，并使用选择的特征
        test_features = test_features[self.features.columns]
        if self.selected_features is not None:
            test_features = test_features.iloc[:, self.selected_features]
        
        # 根据模型类型决定是否使用缩放特征
        if hasattr(self, 'use_scaled_features') and self.use_scaled_features:
            test_features_scaled = self.scaler.transform(test_features)
            base_predictions = self.model.predict(test_features_scaled)
        else:
            base_predictions = self.model.predict(test_features)
        
        # 双层结构预测
        if self.use_high_risk_strategy and self.high_risk_classifier is not None:
            print("使用双层结构预测策略...")
            
            # 第一层：高风险分类器
            high_risk_probabilities = self.high_risk_classifier.predict_proba(test_features)[:, 1]
            high_risk_predictions = self.high_risk_classifier.predict(test_features)
            
            print(f"高风险分类器预测的高风险样本数量: {np.sum(high_risk_predictions)}")
            print(f"高风险概率范围: {high_risk_probabilities.min():.4f} - {high_risk_probabilities.max():.4f}")
            
            # 第二层：根据分类结果选择回归器
            final_predictions = base_predictions.copy()
            
            # 对高风险样本使用专门模型
            if self.high_risk_model is not None and np.any(high_risk_predictions):
                high_risk_features = test_features[high_risk_predictions == 1]
                high_risk_pred = self.high_risk_model.predict(high_risk_features)
                final_predictions[high_risk_predictions == 1] = high_risk_pred
                
                print(f"高风险专门模型预测范围: {high_risk_pred.min():.4f} - {high_risk_pred.max():.4f}")
            
            # 混合预测：结合分类概率和回归预测
            mixed_predictions = (
                0.7 * final_predictions + 
                0.3 * (high_risk_probabilities * 0.9 + (1 - high_risk_probabilities) * 0.3)
            )
            
            final_predictions = mixed_predictions
            
        else:
            # 传统单层预测
            if self.use_high_risk_strategy and self.high_risk_model is not None:
                print("使用传统分层预测策略...")
                
                # 识别可能的高风险样本（预测值 > 0.7）
                potential_high_risk_mask = base_predictions > 0.7
                
                if np.any(potential_high_risk_mask):
                    print(f"识别出 {np.sum(potential_high_risk_mask)} 个潜在高风险样本")
                    
                    # 对潜在高风险样本使用高风险专门模型重新预测
                    high_risk_features = test_features[potential_high_risk_mask]
                    high_risk_predictions = self.high_risk_model.predict(high_risk_features)
                    
                    # 更新预测结果
                    base_predictions[potential_high_risk_mask] = high_risk_predictions
                    
                    print(f"高风险专门模型预测范围: {high_risk_predictions.min():.4f} - {high_risk_predictions.max():.4f}")
                
                final_predictions = base_predictions
            else:
                final_predictions = base_predictions
        
        # 确保预测值在合理范围内
        final_predictions = np.clip(final_predictions, 0.0, 1.0)
        
        # 创建提交文件
        submission = pd.DataFrame({
            'id': self.test_data['id'],
            'accident_risk': final_predictions
        })
        
        # 保存提交文件
        submission.to_csv('submission.csv', index=False)
        
        print(f"预测完成，共 {len(final_predictions)} 个预测结果")
        print(f"预测值范围: {final_predictions.min():.4f} - {final_predictions.max():.4f}")
        
        # 分析预测结果分布
        high_risk_pred_count = np.sum(final_predictions > self.high_risk_threshold)
        print(f"预测的高风险样本数量 (>{self.high_risk_threshold}): {high_risk_pred_count}")
        print(f"高风险样本占比: {high_risk_pred_count / len(final_predictions) * 100:.2f}%")
        
        print("提交文件已保存为 'submission.csv'")
        
        return submission
    
    def evaluate_high_risk_performance(self, X_val, y_val):
        """评估模型对高风险样本的预测性能"""
        print("\n=== 高风险样本预测性能评估 ===")
        
        if hasattr(self, 'use_scaled_features') and self.use_scaled_features:
            X_val_scaled = self.scaler.transform(X_val)
            predictions = self.model.predict(X_val_scaled)
        else:
            predictions = self.model.predict(X_val)
        
        # 分析不同风险等级的预测效果
        risk_levels = [
            ('低风险', y_val <= 0.7),
            ('中等风险', (y_val > 0.7) & (y_val <= self.high_risk_threshold)),
            ('高风险', y_val > self.high_risk_threshold)
        ]
        
        for level_name, mask in risk_levels:
            if np.any(mask):
                level_predictions = predictions[mask]
                level_actual = y_val[mask]
                
                mse = mean_squared_error(level_actual, level_predictions)
                mae = mean_absolute_error(level_actual, level_predictions)
                r2 = r2_score(level_actual, level_predictions)
                
                print(f"{level_name}样本 ({np.sum(mask)}个):")
                print(f"  MSE: {mse:.4f}, MAE: {mae:.4f}, R²: {r2:.4f}")
                print(f"  实际值范围: {level_actual.min():.4f} - {level_actual.max():.4f}")
                print(f"  预测值范围: {level_predictions.min():.4f} - {level_predictions.max():.4f}")
                
                # 检查是否存在低估问题
                if level_name == '高风险':
                    underestimation = np.mean(level_predictions < level_actual)
                    print(f"  低估比例: {underestimation:.2%}")
                    if underestimation > 0.5:
                        print("  警告: 存在严重的高风险低估问题")
                    else:
                        print("  高风险预测表现良好")
        
        return predictions
    
    def run_complete_pipeline(self):
        """运行完整的预测流程"""
        print("=== 道路事故风险预测系统 ===")
        
        # 1. 加载数据
        self.load_data()
        
        # 2. 分析数据
        self.analyze_data()
        
        # 3. 预处理数据
        self.preprocess_data()
        
        # 4. 训练模型
        self.train_model()
        
        # 5. 生成预测
        submission = self.make_predictions()
        
        print("\n=== 任务完成 ===")
        return submission

if __name__ == "__main__":
    # 创建预测器实例
    predictor = RoadAccidentPredictor()
    
    # 运行完整流程
    submission = predictor.run_complete_pipeline()
