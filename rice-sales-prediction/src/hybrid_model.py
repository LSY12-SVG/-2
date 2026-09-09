"""Prophet+XGBoost混合预测模型

结合Prophet的时间序列分析能力和XGBoost的非线性特征学习能力
"""

import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
import xgboost as xgb
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
from loguru import logger
import pickle
import warnings
warnings.filterwarnings('ignore')


class HybridProphetXGBoostModel:
    """Prophet+XGBoost混合预测模型"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化混合模型
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.prophet_config = config.get('prophet', {})
        self.xgboost_config = config.get('xgboost', {})
        
        # 模型存储
        self.prophet_models = {}  # Prophet模型
        self.xgboost_models = {}  # XGBoost模型
        self.ensemble_weights = {}  # 集成权重
        self.scalers = {}  # 特征缩放器
        self.feature_names = {}  # 训练时的特征名称
        
        # Prophet参数
        self.prophet_params = {
            'growth': self.prophet_config.get('growth', 'linear'),
            'yearly_seasonality': self.prophet_config.get('yearly_seasonality', True),
            'weekly_seasonality': self.prophet_config.get('weekly_seasonality', True),
            'daily_seasonality': self.prophet_config.get('daily_seasonality', False),
            'interval_width': self.prophet_config.get('interval_width', 0.8),
            'changepoint_prior_scale': self.prophet_config.get('changepoint_prior_scale', 0.05),
            'seasonality_prior_scale': self.prophet_config.get('seasonality_prior_scale', 10.0)
        }
        
        # XGBoost参数
        self.xgboost_params = {
            'objective': 'reg:squarederror',
            'n_estimators': self.xgboost_config.get('n_estimators', 100),
            'max_depth': self.xgboost_config.get('max_depth', 6),
            'learning_rate': self.xgboost_config.get('learning_rate', 0.1),
            'subsample': self.xgboost_config.get('subsample', 0.8),
            'colsample_bytree': self.xgboost_config.get('colsample_bytree', 0.8),
            'random_state': 42
        }
        
        self.forecast_days = self.prophet_config.get('forecast_days', 7)
        
        logger.info("混合预测模型初始化完成")
    
    def train_hybrid_model(self, data: pd.DataFrame, city: str, 
                          regressor_columns: List[str] = None,
                          validation_split: float = 0.2,
                          optimized_params: Dict[str, Any] = None) -> Dict[str, Any]:
        """训练混合模型
        
        Args:
            data: Prophet格式的训练数据 (ds, y, 其他特征列)
            city: 城市名称
            regressor_columns: 回归变量列名列表
            validation_split: 验证集比例
            
        Returns:
            训练结果字典
        """
        try:
            logger.info(f"开始训练城市 {city} 的混合模型")
            logger.info(f"数据形状: {data.shape}, 回归变量: {regressor_columns}")
            
            if data.empty:
                raise ValueError(f"城市 {city} 的训练数据为空")
            
            # 数据预处理
            train_data = data.copy().sort_values('ds')
            
            # 分割训练集和验证集（时间序列分割）
            split_idx = int(len(train_data) * (1 - validation_split))
            train_set = train_data.iloc[:split_idx]
            val_set = train_data.iloc[split_idx:]
            
            logger.info(f"训练集大小: {len(train_set)}, 验证集大小: {len(val_set)}")
            
            # 1. 训练Prophet模型
            logger.info(f"开始训练Prophet模型...")
            # 使用优化后的参数（如果有）
            prophet_params = None
            if optimized_params and 'prophet_optimization' in optimized_params:
                prophet_params = optimized_params['prophet_optimization'].get('best_params')
            prophet_result = self._train_prophet_model(train_set, city, regressor_columns, prophet_params)
            
            # 2. 训练XGBoost模型
            logger.info(f"开始训练XGBoost模型...")
            xgboost_result = self._train_xgboost_model(train_set, city, regressor_columns)
            
            # 3. 在验证集上评估两个模型
            logger.info(f"开始模型验证...")
            prophet_val_pred = self._predict_prophet(val_set, city)
            xgboost_val_pred = self._predict_xgboost(val_set, city, regressor_columns)
            
            # 4. 计算集成权重
            ensemble_weights = self._calculate_ensemble_weights(
                val_set['y'].values, prophet_val_pred, xgboost_val_pred
            )
            self.ensemble_weights[city] = ensemble_weights
            
            # 5. 评估混合模型
            hybrid_val_pred = (ensemble_weights['prophet'] * prophet_val_pred + 
                              ensemble_weights['xgboost'] * xgboost_val_pred)
            
            # 计算评估指标
            metrics = self._calculate_metrics(val_set['y'].values, hybrid_val_pred)
            
            result = {
                'city': city,
                'prophet_metrics': prophet_result.get('metrics', {}),
                'xgboost_metrics': xgboost_result.get('metrics', {}),
                'hybrid_metrics': metrics,
                'ensemble_weights': ensemble_weights,
                'training_samples': len(train_set),
                'validation_samples': len(val_set)
            }
            
            logger.info(f"城市 {city} 混合模型训练完成，混合模型MAPE: {metrics['mape']:.4f}")
            return result
            
        except Exception as e:
            logger.error(f"城市 {city} 混合模型训练失败: {str(e)}")
            logger.error(f"错误类型: {type(e).__name__}")
            import traceback
            logger.error(f"错误堆栈: {traceback.format_exc()}")
            return {
                'city': city,
                'error': str(e),
                'error_type': type(e).__name__,
                'training_failed': True
            }
    
    def _train_prophet_model(self, data: pd.DataFrame, city: str, 
                           regressor_columns: List[str] = None,
                           optimized_params: Dict[str, Any] = None) -> Dict[str, Any]:
        """训练Prophet模型"""
        logger.info(f"训练城市 {city} 的Prophet模型")
        
        # 创建Prophet模型，使用优化后的参数（如果有）
        prophet_params = optimized_params if optimized_params else self.prophet_params
        model = Prophet(**prophet_params)
        
        # 添加回归变量
        prophet_data = data[['ds', 'y']].copy()
        if regressor_columns:
            for col in regressor_columns:
                if col in data.columns:
                    model.add_regressor(col)
                    prophet_data[col] = data[col]
        
        # 添加自定义季节性
        model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
        
        # 训练模型
        try:
            model.fit(prophet_data)
            self.prophet_models[city] = model
            
            # 计算训练集预测
            train_pred = model.predict(prophet_data)
            metrics = self._calculate_metrics(data['y'].values, train_pred['yhat'].values)
            
            return {'model': model, 'metrics': metrics}
            
        except Exception as e:
            logger.error(f"Prophet模型训练失败: {e}")
            raise
    
    def _train_xgboost_model(self, data: pd.DataFrame, city: str, 
                           regressor_columns: List[str] = None) -> Dict[str, Any]:
        """训练XGBoost模型"""
        logger.info(f"训练城市 {city} 的XGBoost模型")
        
        # 准备特征
        features = self._prepare_xgboost_features(data, regressor_columns)
        
        if features.empty:
            raise ValueError("XGBoost特征为空")
        
        # 特征缩放
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(features)
        self.scalers[city] = scaler
        
        y = data['y'].values
        
        # 训练XGBoost模型
        try:
            model = xgb.XGBRegressor(**self.xgboost_params)
            model.fit(X_scaled, y)
            self.xgboost_models[city] = model
            self.feature_names[city] = features.columns.tolist()
            
            # 计算训练集预测
            train_pred = model.predict(X_scaled)
            metrics = self._calculate_metrics(y, train_pred)
            
            return {'model': model, 'metrics': metrics, 'feature_names': features.columns.tolist()}
            
        except Exception as e:
            logger.error(f"XGBoost模型训练失败: {e}")
            raise
    
    def _prepare_xgboost_features(self, data: pd.DataFrame, 
                                 regressor_columns: List[str] = None) -> pd.DataFrame:
        """为XGBoost准备特征 - 使用与优化模型一致的15个标准特征"""
        features = pd.DataFrame()
        
        # 标准特征集（与优化模型保持一致）
        standard_features = [
            'weather_encoded', 'weekday', 'quarter', 'is_holiday', 'temperature',
            'humidity', 'dayofweek', 'month', 'is_weekend', 'sales_lag_1',
            'current_inventory', 'sales_lag_3', 'max_capacity', 'min_threshold', 'sales_lag_14'
        ]
        
        # 时间特征
        features['weekday'] = data['ds'].dt.weekday
        features['quarter'] = data['ds'].dt.quarter
        features['dayofweek'] = data['ds'].dt.dayofweek
        features['month'] = data['ds'].dt.month
        features['is_weekend'] = (data['ds'].dt.weekday >= 5).astype(int)
        
        # 编码分类特征
        if 'weather_type' in data.columns:
            # 使用简单的标签编码
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            features['weather_encoded'] = le.fit_transform(data['weather_type'].fillna('晴天'))
        else:
            features['weather_encoded'] = 0  # 默认值
        
        # 添加默认特征值
        default_features = {
            'is_holiday': 0,
            'temperature': 25.0,
            'humidity': 60.0,
            'sales_lag_1': 1000.0,
            'current_inventory': 5000.0,
            'sales_lag_3': 1000.0,
            'max_capacity': 20000.0,
            'min_threshold': 1000.0,
            'sales_lag_14': 1000.0
        }
        
        # 从数据中获取特征值或使用默认值
        for feature in standard_features:
            if feature not in features.columns:
                if feature in data.columns:
                    features[feature] = data[feature].values
                elif feature in default_features:
                    features[feature] = default_features[feature]
                else:
                    features[feature] = 0
        
        # 添加回归变量（如果在标准特征中）
        if regressor_columns:
            for col in regressor_columns:
                if col in standard_features and col in data.columns:
                    features[col] = data[col].values
        
        # 确保只返回标准特征
        features = features[standard_features]
        
        # 填充缺失值
        features = features.fillna(0)
        
        return features
    
    def _predict_prophet(self, data: pd.DataFrame, city: str) -> np.ndarray:
        """使用Prophet模型预测"""
        if city not in self.prophet_models:
            raise ValueError(f"城市 {city} 的Prophet模型未训练")
        
        model = self.prophet_models[city]
        
        # 准备预测数据
        future_data = data[['ds']].copy()
        
        # 添加回归变量
        for regressor in model.extra_regressors:
            if regressor in data.columns:
                future_data[regressor] = data[regressor]
        
        forecast = model.predict(future_data)
        return forecast['yhat'].values
    
    def _predict_xgboost(self, data: pd.DataFrame, city: str, 
                       regressor_columns: List[str] = None) -> np.ndarray:
        """使用XGBoost模型预测"""
        if city not in self.xgboost_models:
            raise ValueError(f"城市 {city} 的XGBoost模型未训练")
        
        model = self.xgboost_models[city]
        scaler = self.scalers[city]
        
        # 准备特征
        features = self._prepare_xgboost_features(data, regressor_columns)
        
        # 确保特征列与训练时一致
        if city in self.feature_names:
            expected_features = self.feature_names[city]
            # 重新排序特征列以匹配训练时的顺序
            missing_features = set(expected_features) - set(features.columns)
            if missing_features:
                # 为缺失的特征添加默认值0
                for feature in missing_features:
                    features[feature] = 0
            # 按训练时的顺序选择特征
            features = features[expected_features]
        
        X_scaled = scaler.transform(features)
        
        return model.predict(X_scaled)
    
    def _add_default_regressors(self, future_data: pd.DataFrame, city: str) -> pd.DataFrame:
        """为未来数据添加默认的回归变量值"""
        future_data_with_regressors = future_data.copy()
        
        # 如果有训练时的特征名称，使用它们来生成所有必要的特征
        if city in self.feature_names:
            expected_features = self.feature_names[city]
            
            # 为所有训练时的特征添加默认值
            for feature in expected_features:
                if feature in future_data_with_regressors.columns:
                    continue  # 如果特征已存在，跳过
                    
                if feature == 'has_promotion':
                    # 促销活动：假设15%的概率有促销
                    future_data_with_regressors[feature] = np.random.choice([0, 1], 
                        size=len(future_data), p=[0.85, 0.15])
                elif feature == 'discount_rate':
                    # 折扣率：有促销时的平均折扣率
                    future_data_with_regressors[feature] = np.where(
                        future_data_with_regressors.get('has_promotion', 0) == 1, 0.1, 0.0)
                elif feature == 'competitor_count':
                    # 竞争对手数量：使用历史平均值
                    future_data_with_regressors[feature] = 3.0
                elif feature == 'avg_competitor_price':
                    # 竞争对手平均价格：使用合理默认值
                    future_data_with_regressors[feature] = 25.0
                elif feature == 'cpi_index':
                    # CPI指数：使用稳定值
                    future_data_with_regressors[feature] = 1.0
                elif feature == 'income_index':
                    # 收入指数：使用稳定值
                    future_data_with_regressors[feature] = 1.0
                elif feature == 'inventory_turnover':
                    # 库存周转率：使用合理默认值
                    future_data_with_regressors[feature] = 0.8
                elif feature == 'delivery_efficiency':
                    # 配送效率：使用高效率默认值
                    future_data_with_regressors[feature] = 0.9
                elif feature == 'is_weekend':
                    # 周末标识
                    future_data_with_regressors[feature] = (future_data['ds'].dt.dayofweek >= 5).astype(int)
                elif feature == 'is_holiday':
                    # 节假日标识：简单假设，实际应该查询节假日日历
                    future_data_with_regressors[feature] = 0
                elif 'lag_' in feature:
                    # 滞后特征：使用0作为默认值
                    future_data_with_regressors[feature] = 0.0
                elif feature in ['year', 'month', 'day', 'dayofweek', 'quarter']:
                    # 时间特征
                    if feature == 'year':
                        future_data_with_regressors[feature] = future_data['ds'].dt.year
                    elif feature == 'month':
                        future_data_with_regressors[feature] = future_data['ds'].dt.month
                    elif feature == 'day':
                        future_data_with_regressors[feature] = future_data['ds'].dt.day
                    elif feature == 'dayofweek':
                        future_data_with_regressors[feature] = future_data['ds'].dt.dayofweek
                    elif feature == 'quarter':
                        future_data_with_regressors[feature] = future_data['ds'].dt.quarter
                else:
                    # 其他特征使用0作为默认值
                    future_data_with_regressors[feature] = 0.0
        
        # 如果没有特征名称信息，回退到Prophet回归变量处理
        elif city in self.prophet_models:
            model = self.prophet_models[city]
            for regressor in model.extra_regressors:
                if regressor not in future_data_with_regressors.columns:
                    if regressor == 'has_promotion':
                        future_data_with_regressors[regressor] = np.random.choice([0, 1], 
                            size=len(future_data), p=[0.85, 0.15])
                    elif regressor == 'is_weekend':
                        future_data_with_regressors[regressor] = (future_data['ds'].dt.dayofweek >= 5).astype(int)
                    elif regressor == 'is_holiday':
                        future_data_with_regressors[regressor] = 0
                    else:
                        future_data_with_regressors[regressor] = 0.0
        
        return future_data_with_regressors
    
    def _calculate_ensemble_weights(self, y_true: np.ndarray, 
                                  prophet_pred: np.ndarray, 
                                  xgboost_pred: np.ndarray) -> Dict[str, float]:
        """计算集成权重"""
        # 计算各模型的MAPE
        prophet_mape = mean_absolute_percentage_error(y_true, prophet_pred)
        xgboost_mape = mean_absolute_percentage_error(y_true, xgboost_pred)
        
        # 基于性能的权重分配（性能越好权重越高）
        prophet_score = 1 / (1 + prophet_mape)
        xgboost_score = 1 / (1 + xgboost_mape)
        
        total_score = prophet_score + xgboost_score
        
        weights = {
            'prophet': prophet_score / total_score,
            'xgboost': xgboost_score / total_score
        }
        
        logger.info(f"集成权重 - Prophet: {weights['prophet']:.3f}, XGBoost: {weights['xgboost']:.3f}")
        return weights
    
    def _calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """计算评估指标"""
        # 确保预测值非负
        y_pred = np.maximum(y_pred, 0)
        
        metrics = {
            'mae': mean_absolute_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mape': mean_absolute_percentage_error(y_true, y_pred),
            'r2': 1 - (np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2))
        }
        
        return metrics
    
    def predict_hybrid(self, city: str, periods: int = None, 
                      historical_data: pd.DataFrame = None,
                      future_data: pd.DataFrame = None) -> pd.DataFrame:
        """使用混合模型进行预测
        
        Args:
            city: 城市名称
            periods: 预测天数
            historical_data: 历史数据（包含增强特征）
            future_data: 未来数据（包含回归变量）
            
        Returns:
            预测结果DataFrame
        """
        if city not in self.prophet_models or city not in self.xgboost_models:
            raise ValueError(f"城市 {city} 的模型未完全训练")
        
        periods = periods or self.forecast_days
        
        logger.info(f"使用混合模型预测城市 {city} 未来 {periods} 天的销量")
        
        # 使用传入的历史数据或从prophet模型获取
        if historical_data is None:
            prophet_model = self.prophet_models[city]
            historical_data = prophet_model.history[['ds', 'y']].copy()
        else:
            # 确保历史数据包含必要的列
            if 'ds' not in historical_data.columns or 'y' not in historical_data.columns:
                raise ValueError("历史数据必须包含'ds'和'y'列")
            historical_data = historical_data.copy()
        
        # 创建未来时间框架
        if future_data is None:
            last_date = historical_data['ds'].max()
            future_dates = pd.date_range(start=last_date + timedelta(days=1), periods=periods, freq='D')
            future_data = pd.DataFrame({'ds': future_dates})
            
            # 为未来数据添加默认的回归变量值
            future_data = self._add_default_regressors(future_data, city)
        
        # Prophet预测
        prophet_pred = self._predict_prophet(future_data, city)
        
        # 为XGBoost预测准备数据（包含历史数据）
        # 创建包含历史和未来的完整数据集
        future_with_history = pd.concat([
            historical_data.tail(30),  # 取最后30天的历史数据用于计算滞后特征
            pd.DataFrame({
                'ds': future_data['ds'],
                'y': prophet_pred  # 使用Prophet预测作为未来的y值
            })
        ], ignore_index=True)
        
        # XGBoost预测（只取未来部分）
        xgboost_pred = self._predict_xgboost(future_with_history, city)[-periods:]
        
        # 集成预测
        weights = self.ensemble_weights[city]
        hybrid_pred = (weights['prophet'] * prophet_pred + 
                      weights['xgboost'] * xgboost_pred)
        
        # 确保预测值非负
        hybrid_pred = np.maximum(hybrid_pred, 0)
        
        # 构建结果DataFrame
        result = pd.DataFrame({
            'ds': future_data['ds'],
            'yhat_prophet': prophet_pred,
            'yhat_xgboost': xgboost_pred,
            'yhat_hybrid': hybrid_pred,
            'city': city
        })
        
        logger.info(f"城市 {city} 混合预测完成，平均预测销量: {hybrid_pred.mean():.2f}")
        return result
    
    def batch_predict_hybrid(self, cities: List[str], periods: int = None) -> Dict[str, pd.DataFrame]:
        """批量混合预测"""
        results = {}
        
        for city in cities:
            try:
                forecast = self.predict_hybrid(city, periods)
                results[city] = forecast
            except Exception as e:
                logger.error(f"城市 {city} 混合预测失败: {e}")
                continue
        
        logger.info(f"批量混合预测完成，成功预测 {len(results)}/{len(cities)} 个城市")
        return results
    
    def get_feature_importance(self, city: str) -> Dict[str, float]:
        """获取XGBoost特征重要性"""
        if city not in self.xgboost_models:
            return {}
        
        model = self.xgboost_models[city]
        importance = model.feature_importances_
        
        # 获取特征名称（需要重新构建）
        dummy_data = pd.DataFrame({'ds': [pd.Timestamp.now()], 'y': [0]})
        features = self._prepare_xgboost_features(dummy_data)
        feature_names = features.columns.tolist()
        
        return dict(zip(feature_names, importance))
    
    def save_models(self, city: str, model_dir: str = "models") -> Dict[str, str]:
        """保存混合模型"""
        import os
        os.makedirs(model_dir, exist_ok=True)
        
        saved_files = {}
        
        # 保存Prophet模型
        if city in self.prophet_models:
            prophet_path = os.path.join(model_dir, f"prophet_{city}.pkl")
            with open(prophet_path, 'wb') as f:
                pickle.dump(self.prophet_models[city], f)
            saved_files['prophet'] = prophet_path
        
        # 保存XGBoost模型
        if city in self.xgboost_models:
            xgboost_path = os.path.join(model_dir, f"xgboost_{city}.pkl")
            with open(xgboost_path, 'wb') as f:
                pickle.dump(self.xgboost_models[city], f)
            saved_files['xgboost'] = xgboost_path
        
        # 保存缩放器
        if city in self.scalers:
            scaler_path = os.path.join(model_dir, f"scaler_{city}.pkl")
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.scalers[city], f)
            saved_files['scaler'] = scaler_path
        
        # 保存集成权重
        if city in self.ensemble_weights:
            weights_path = os.path.join(model_dir, f"ensemble_weights_{city}.pkl")
            with open(weights_path, 'wb') as f:
                pickle.dump(self.ensemble_weights[city], f)
            saved_files['ensemble_weights'] = weights_path
        
        # 保存特征名称
        if city in self.feature_names:
            features_path = os.path.join(model_dir, f"feature_names_{city}.pkl")
            with open(features_path, 'wb') as f:
                pickle.dump(self.feature_names[city], f)
            saved_files['feature_names'] = features_path
        
        logger.info(f"城市 {city} 的混合模型已保存")
        return saved_files
    
    def load_models(self, city: str, model_dir: str = "models") -> bool:
        """加载混合模型"""
        import os
        
        try:
            # 检查所有必要的模型文件是否存在
            prophet_path = os.path.join(model_dir, f"prophet_{city}.pkl")
            xgboost_path = os.path.join(model_dir, f"xgboost_{city}.pkl")
            scaler_path = os.path.join(model_dir, f"scaler_{city}.pkl")
            weights_path = os.path.join(model_dir, f"ensemble_weights_{city}.pkl")
            features_path = os.path.join(model_dir, f"feature_names_{city}.pkl")
            
            required_files = [prophet_path, xgboost_path, scaler_path, weights_path, features_path]
            missing_files = [f for f in required_files if not os.path.exists(f)]
            
            if missing_files:
                logger.warning(f"城市 {city} 缺少模型文件: {[os.path.basename(f) for f in missing_files]}")
                return False
            
            # 加载Prophet模型
            with open(prophet_path, 'rb') as f:
                self.prophet_models[city] = pickle.load(f)
            
            # 加载XGBoost模型
            with open(xgboost_path, 'rb') as f:
                self.xgboost_models[city] = pickle.load(f)
            
            # 加载缩放器
            with open(scaler_path, 'rb') as f:
                self.scalers[city] = pickle.load(f)
            
            # 加载集成权重
            with open(weights_path, 'rb') as f:
                self.ensemble_weights[city] = pickle.load(f)
            
            # 加载特征名称
            with open(features_path, 'rb') as f:
                self.feature_names[city] = pickle.load(f)
            
            logger.info(f"城市 {city} 的混合模型加载成功")
            return True
            
        except Exception as e:
            logger.error(f"城市 {city} 的混合模型加载失败: {e}")
            return False