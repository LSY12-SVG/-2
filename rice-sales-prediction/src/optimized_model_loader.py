"""优化模型加载器

集成最优模型到预测系统中
"""

import os
import pickle
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from loguru import logger
from sklearn.preprocessing import LabelEncoder

class OptimizedModelLoader:
    """优化模型加载器"""
    
    def __init__(self, models_dir: str = "models", config: Optional[Dict[str, Any]] = None):
        """初始化模型加载器
        
        Args:
            models_dir: 模型文件目录
            config: 配置参数
        """
        self.models_dir = models_dir
        self.config = config or {}  # 添加配置属性
        self.loaded = False
        self.best_model_config = None
        self.city_models = {}
        self.feature_names = {}
        self.scalers = {}
        self.required_features = []
        self.feature_encoders = {}
        
        # 加载最优模型配置
        self._load_best_model_config()
        
        # 加载城市特定模型
        self._load_city_models()
    
    def _load_best_model_config(self):
        """加载最优模型配置"""
        try:
            # 查找最新的模型配置文件
            config_files = [f for f in os.listdir(self.models_dir) if f.startswith('model_config_') and f.endswith('.json')]
            if not config_files:
                logger.warning("未找到模型配置文件")
                return
            
            # 选择最新的配置文件
            latest_config = sorted(config_files)[-1]
            config_path = os.path.join(self.models_dir, latest_config)
            
            with open(config_path, 'r', encoding='utf-8') as f:
                self.best_model_config = json.load(f)
            
            logger.info(f"加载最优模型配置: {latest_config}")
            logger.info(f"最优模型类型: {self.best_model_config.get('best_model_type')}")
            logger.info(f"模型性能 - MAPE: {self.best_model_config.get('performance', {}).get('test_mape', 'N/A'):.4f}")
            
        except Exception as e:
            logger.error(f"加载模型配置失败: {e}")
    
    def _load_city_models(self):
        """加载城市特定模型"""
        if not self.best_model_config:
            logger.warning("模型配置未加载，跳过城市模型加载")
            return
        
        try:
            # 获取所有城市列表
            cities = self._get_available_cities()
            
            for city in cities:
                try:
                    # 加载Prophet模型
                    prophet_path = os.path.join(self.models_dir, f"prophet_{city}.pkl")
                    if os.path.exists(prophet_path):
                        with open(prophet_path, 'rb') as f:
                            prophet_model = pickle.load(f)
                    else:
                        prophet_model = None
                    
                    # 加载XGBoost模型
                    xgb_path = os.path.join(self.models_dir, f"xgboost_{city}.pkl")
                    if os.path.exists(xgb_path):
                        with open(xgb_path, 'rb') as f:
                            xgb_model = pickle.load(f)
                    else:
                        xgb_model = None
                    
                    # 加载集成权重
                    weights_path = os.path.join(self.models_dir, f"ensemble_weights_{city}.pkl")
                    if os.path.exists(weights_path):
                        with open(weights_path, 'rb') as f:
                            ensemble_weights = pickle.load(f)
                    else:
                        ensemble_weights = {'prophet': 0.5, 'xgboost': 0.5}
                    
                    # 加载特征缩放器
                    scaler_path = os.path.join(self.models_dir, f"scaler_{city}.pkl")
                    if os.path.exists(scaler_path):
                        with open(scaler_path, 'rb') as f:
                            scaler = pickle.load(f)
                        self.scalers[city] = scaler
                    
                    # 加载特征名称
                    feature_names_path = os.path.join(self.models_dir, f"feature_names_{city}.pkl")
                    if os.path.exists(feature_names_path):
                        with open(feature_names_path, 'rb') as f:
                            feature_names = pickle.load(f)
                        self.feature_names[city] = feature_names
                    
                    # 存储城市模型
                    self.city_models[city] = {
                        'prophet': prophet_model,
                        'xgboost': xgb_model,
                        'ensemble_weights': ensemble_weights,
                        'loaded': prophet_model is not None or xgb_model is not None
                    }
                    
                    if self.city_models[city]['loaded']:
                        logger.info(f"成功加载城市 {city} 的优化模型")
                    else:
                        logger.warning(f"城市 {city} 的模型文件不存在")
                        
                except Exception as e:
                    logger.error(f"加载城市 {city} 模型失败: {e}")
            
            self.loaded = len([m for m in self.city_models.values() if m['loaded']]) > 0
            logger.info(f"优化模型加载完成，成功加载 {len([m for m in self.city_models.values() if m['loaded']])} 个城市模型")
            
        except Exception as e:
            logger.error(f"加载城市模型失败: {e}")
    
    def _get_available_cities(self) -> List[str]:
        """获取可用的城市列表"""
        cities = set()
        
        # 从模型文件名中提取城市名
        for filename in os.listdir(self.models_dir):
            if filename.startswith('prophet_') and filename.endswith('.pkl'):
                city = filename[8:-4]  # 移除 'prophet_' 前缀和 '.pkl' 后缀
                cities.add(city)
        
        return list(cities)
    
    def prepare_features(self, data: pd.DataFrame, city: str) -> pd.DataFrame:
        """准备预测特征
        
        Args:
            data: 原始数据
            city: 城市名称
            
        Returns:
            处理后的特征数据
        """
        try:
            # 复制数据
            features_df = data.copy()
            
            # 确保有必要的列
            if 'ds' not in features_df.columns:
                features_df['ds'] = pd.date_range(start=datetime.now().date(), periods=len(features_df))
            
            # 添加时间特征
            features_df['weekday'] = features_df['ds'].dt.weekday
            features_df['quarter'] = features_df['ds'].dt.quarter
            features_df['dayofweek'] = features_df['ds'].dt.dayofweek
            features_df['month'] = features_df['ds'].dt.month
            features_df['is_weekend'] = (features_df['ds'].dt.weekday >= 5).astype(int)
            
            # 编码分类特征
            if 'weather_type' in features_df.columns:
                # 使用简单的标签编码
                le = LabelEncoder()
                features_df['weather_encoded'] = le.fit_transform(features_df['weather_type'].fillna('晴天'))
            else:
                features_df['weather_encoded'] = 0  # 默认值
            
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
            
            for feature, default_value in default_features.items():
                if feature not in features_df.columns:
                    features_df[feature] = default_value
            
            # 选择配置中指定的特征
            if self.best_model_config and 'features' in self.best_model_config:
                required_features = self.best_model_config['features']
                available_features = [f for f in required_features if f in features_df.columns]
                
                if len(available_features) < len(required_features):
                    missing_features = set(required_features) - set(available_features)
                    logger.warning(f"缺少特征: {missing_features}，使用默认值")
                    
                    # 为缺少的特征添加默认值
                    for feature in missing_features:
                        if feature in default_features:
                            features_df[feature] = default_features[feature]
                        else:
                            features_df[feature] = 0
                
                # 选择所需特征
                features_df = features_df[required_features]
            
            return features_df
            
        except Exception as e:
            logger.error(f"准备特征失败: {e}")
            # 返回基本特征
            basic_features = pd.DataFrame({
                'weather_encoded': [0] * len(data),
                'weekday': [0] * len(data),
                'quarter': [1] * len(data),
                'is_holiday': [0] * len(data),
                'temperature': [25.0] * len(data),
                'humidity': [60.0] * len(data),
                'dayofweek': [0] * len(data),
                'month': [1] * len(data),
                'is_weekend': [0] * len(data),
                'sales_lag_1': [1000.0] * len(data),
                'current_inventory': [5000.0] * len(data),
                'sales_lag_3': [1000.0] * len(data),
                'max_capacity': [20000.0] * len(data),
                'min_threshold': [1000.0] * len(data),
                'sales_lag_14': [1000.0] * len(data)
            })
            return basic_features
    
    def predict_city(self, city: str, forecast_days: int, features_data: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
        """为指定城市进行预测
        
        Args:
            city: 城市名称
            forecast_days: 预测天数
            features_data: 特征数据
            
        Returns:
            预测结果
        """
        if not self.loaded or city not in self.city_models or not self.city_models[city]['loaded']:
            logger.warning(f"城市 {city} 的优化模型未加载，使用默认预测")
            return self._default_prediction(city, forecast_days)
        
        try:
            city_model = self.city_models[city]
            
            # 准备预测数据
            if features_data is None:
                # 创建默认的预测数据
                future_dates = pd.date_range(start=datetime.now().date() + timedelta(days=1), periods=forecast_days)
                features_data = pd.DataFrame({'ds': future_dates})
            
            # 准备特征
            features = self.prepare_features(features_data, city)
            
            predictions = []
            
            # Prophet预测
            prophet_pred = None
            if city_model['prophet'] is not None:
                try:
                    # 为Prophet准备数据
                    prophet_data = pd.DataFrame({
                        'ds': pd.date_range(start=datetime.now().date() + timedelta(days=1), periods=forecast_days)
                    })
                    
                    prophet_forecast = city_model['prophet'].predict(prophet_data)
                    prophet_pred = prophet_forecast['yhat'].values
                    logger.debug(f"Prophet预测完成: {city}")
                except Exception as e:
                    logger.warning(f"Prophet预测失败 {city}: {e}")
            
            # XGBoost预测
            xgb_pred = None
            if city_model['xgboost'] is not None:
                try:
                    # 确保特征顺序正确
                    if city in self.feature_names:
                        feature_order = self.feature_names[city]
                        features_ordered = features[feature_order]
                    else:
                        features_ordered = features
                    
                    # 特征缩放
                    if city in self.scalers:
                        features_scaled = self.scalers[city].transform(features_ordered)
                    else:
                        features_scaled = features_ordered.values
                    
                    xgb_pred = city_model['xgboost'].predict(features_scaled)
                    logger.debug(f"XGBoost预测完成: {city}")
                except Exception as e:
                    logger.warning(f"XGBoost预测失败 {city}: {e}")
            
            # 集成预测
            ensemble_weights = city_model['ensemble_weights']
            
            if prophet_pred is not None and xgb_pred is not None:
                # 两个模型都可用，使用加权平均
                final_pred = (prophet_pred * ensemble_weights.get('prophet', 0.5) + 
                             xgb_pred * ensemble_weights.get('xgboost', 0.5))
                logger.info(f"使用集成预测: {city}")
            elif prophet_pred is not None:
                # 只有Prophet可用
                final_pred = prophet_pred
                logger.info(f"使用Prophet预测: {city}")
            elif xgb_pred is not None:
                # 只有XGBoost可用
                final_pred = xgb_pred
                logger.info(f"使用XGBoost预测: {city}")
            else:
                # 都不可用，尝试使用混合模型
                logger.warning(f"优化模型预测失败，尝试使用混合模型: {city}")
                hybrid_pred = self._try_hybrid_model(city, forecast_days, features_data)
                if hybrid_pred is not None:
                    return hybrid_pred
                else:
                    logger.warning(f"混合模型也失败，使用默认预测: {city}")
                    return self._default_prediction(city, forecast_days)
            
            # 确保预测值为正数
            final_pred = np.maximum(final_pred, 0)
            
            # 构建预测结果
            forecast_df = pd.DataFrame({
                'ds': pd.date_range(start=datetime.now().date() + timedelta(days=1), periods=forecast_days),
                'yhat': final_pred
            })
            
            total_forecast = float(final_pred.sum())
            daily_average = float(final_pred.mean())
            
            result = {
                'forecast': forecast_df,
                'total_forecast': total_forecast,
                'daily_average': daily_average,
                'model_type': 'optimized_ensemble',
                'city': city
            }
            
            logger.info(f"城市 {city} 优化预测完成，未来{forecast_days}天预计销量: {total_forecast:.0f}kg")
            return result
            
        except Exception as e:
            logger.error(f"城市 {city} 优化预测失败: {e}")
            return self._default_prediction(city, forecast_days)
    
    def _try_hybrid_model(self, city: str, forecast_days: int, features_data: Optional[pd.DataFrame] = None) -> Optional[Dict[str, Any]]:
        """尝试使用混合模型进行预测
        
        Args:
            city: 城市名称
            forecast_days: 预测天数
            features_data: 特征数据
            
        Returns:
            混合模型预测结果或None
        """
        try:
            from hybrid_model import HybridProphetXGBoostModel
            
            # 创建混合模型实例
            hybrid_model = HybridProphetXGBoostModel(self.config)
            
            # 尝试加载预训练模型
            model_loaded = hybrid_model.load_models(city, "models")
            
            if model_loaded:
                logger.info(f"成功加载城市 {city} 的预训练混合模型")
                
                # 准备预测数据
                if features_data is None:
                    # 创建基本的预测数据框架
                    future_dates = pd.date_range(start=datetime.now().date() + timedelta(days=1), periods=forecast_days)
                    features_data = pd.DataFrame({'ds': future_dates})
                
                # 使用混合模型进行预测
                forecast_result = hybrid_model.predict_hybrid(city, forecast_days, features_data)
                
                if forecast_result is not None and len(forecast_result) > 0:
                    # 转换为标准格式
                    forecast_df = forecast_result[['ds', 'yhat_hybrid']].rename(columns={'yhat_hybrid': 'yhat'})
                    total_forecast = float(forecast_df['yhat'].sum())
                    daily_average = float(forecast_df['yhat'].mean())
                    
                    result = {
                        'forecast': forecast_df,
                        'total_forecast': total_forecast,
                        'daily_average': daily_average,
                        'model_type': 'hybrid_fallback',
                        'city': city
                    }
                    
                    logger.info(f"城市 {city} 混合模型预测成功，未来{forecast_days}天预计销量: {total_forecast:.0f}kg")
                    return result
                else:
                    logger.warning(f"城市 {city} 混合模型预测返回空结果")
                    return None
            else:
                logger.warning(f"城市 {city} 的预训练混合模型不存在")
                return None
                
        except Exception as e:
            logger.warning(f"混合模型预测失败 {city}: {e}")
            return None
    
    def _default_prediction(self, city: str, forecast_days: int) -> Dict[str, Any]:
        """生成默认预测结果
        
        Args:
            city: 城市名称
            forecast_days: 预测天数
            
        Returns:
            默认预测结果
        """
        # 基于历史平均值的简单预测
        base_sales = 1000  # 基础销量
        
        # 根据城市调整基础销量
        city_multipliers = {
            '长沙市': 1.5, '株洲市': 1.2, '湘潭市': 1.1, '衡阳市': 1.3,
            '邵阳市': 1.0, '岳阳市': 1.2, '常德市': 1.1, '张家界市': 0.8,
            '益阳市': 0.9, '郴州市': 1.0, '永州市': 0.9, '怀化市': 0.8,
            '娄底市': 0.7, '湘西州': 0.6
        }
        
        multiplier = city_multipliers.get(city, 1.0)
        daily_sales = base_sales * multiplier
        
        # 生成预测数据
        future_dates = pd.date_range(start=datetime.now().date() + timedelta(days=1), periods=forecast_days)
        predictions = [daily_sales] * forecast_days
        
        forecast_df = pd.DataFrame({
            'ds': future_dates,
            'yhat': predictions
        })
        
        total_forecast = float(sum(predictions))
        daily_average = float(daily_sales)
        
        result = {
            'forecast': forecast_df,
            'total_forecast': total_forecast,
            'daily_average': daily_average,
            'model_type': 'default',
            'city': city
        }
        
        logger.info(f"城市 {city} 使用默认预测，未来{forecast_days}天预计销量: {total_forecast:.0f}kg")
        return result
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        if not self.best_model_config:
            return {'status': 'no_config'}
        
        loaded_cities = [city for city, model in self.city_models.items() if model['loaded']]
        
        return {
            'status': 'loaded' if self.loaded else 'not_loaded',
            'best_model_type': self.best_model_config.get('best_model_type'),
            'performance': self.best_model_config.get('performance', {}),
            'features': self.best_model_config.get('features', []),
            'loaded_cities': loaded_cities,
            'total_cities': len(loaded_cities),
            'timestamp': self.best_model_config.get('timestamp')
        }
    
    def is_available(self) -> bool:
        """检查优化模型是否可用"""
        return self.loaded and len([m for m in self.city_models.values() if m['loaded']]) > 0