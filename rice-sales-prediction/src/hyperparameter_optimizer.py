"""超参数自动调优模块

支持Prophet和XGBoost模型的超参数优化
使用贝叶斯优化和网格搜索
"""

import pandas as pd
import numpy as np
from prophet import Prophet
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from sklearn.preprocessing import StandardScaler
from typing import Dict, List, Tuple, Any, Optional
from loguru import logger
import itertools
import warnings
warnings.filterwarnings('ignore')

try:
    from skopt import gp_minimize
    from skopt.space import Real, Integer, Categorical
    from skopt.utils import use_named_args
    BAYESIAN_AVAILABLE = True
except ImportError:
    logger.warning("scikit-optimize未安装，将使用网格搜索")
    BAYESIAN_AVAILABLE = False


class HyperparameterOptimizer:
    """超参数优化器"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化优化器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.optimization_config = config.get('optimization', {})
        
        # 优化参数
        self.n_splits = self.optimization_config.get('cv_splits', 3)
        self.n_calls = self.optimization_config.get('bayesian_calls', 50)
        self.random_state = self.optimization_config.get('random_state', 42)
        self.scoring_metric = self.optimization_config.get('scoring_metric', 'mape')
        
        # Prophet参数空间 - 简化版本以避免cmdstanpy问题
        self.prophet_param_space = {
            'changepoint_prior_scale': [0.01, 0.05, 0.1],
            'seasonality_prior_scale': [0.1, 1.0, 10.0],
            'holidays_prior_scale': [0.1, 1.0, 10.0],
            'seasonality_mode': ['additive'],  # 只使用additive模式
            'growth': ['linear']  # 只使用linear增长，避免logistic导致的问题
        }
        
        # XGBoost参数空间
        self.xgboost_param_space = {
            'n_estimators': [50, 100, 200, 300],
            'max_depth': [3, 4, 5, 6, 7, 8],
            'learning_rate': [0.01, 0.05, 0.1, 0.15, 0.2],
            'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
            'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
            'reg_alpha': [0, 0.1, 0.5, 1.0],
            'reg_lambda': [0, 0.1, 0.5, 1.0]
        }
        
        logger.info("超参数优化器初始化完成")
    
    def optimize_prophet_params(self, data: pd.DataFrame, 
                              method: str = 'bayesian',
                              regressor_columns: List[str] = None) -> Dict[str, Any]:
        """优化Prophet模型参数
        
        Args:
            data: 训练数据
            method: 优化方法 ('bayesian' 或 'grid')
            regressor_columns: 回归变量列名
            
        Returns:
            最优参数和评估结果
        """
        logger.info(f"开始使用{method}方法优化Prophet参数")
        
        if method == 'bayesian' and BAYESIAN_AVAILABLE:
            return self._bayesian_optimize_prophet(data, regressor_columns)
        else:
            return self._grid_search_prophet(data, regressor_columns)
    
    def optimize_xgboost_params(self, data: pd.DataFrame,
                              method: str = 'bayesian',
                              regressor_columns: List[str] = None) -> Dict[str, Any]:
        """优化XGBoost模型参数
        
        Args:
            data: 训练数据
            method: 优化方法
            regressor_columns: 回归变量列名
            
        Returns:
            最优参数和评估结果
        """
        logger.info(f"开始使用{method}方法优化XGBoost参数")
        
        if method == 'bayesian' and BAYESIAN_AVAILABLE:
            return self._bayesian_optimize_xgboost(data, regressor_columns)
        else:
            return self._grid_search_xgboost(data, regressor_columns)
    
    def _bayesian_optimize_prophet(self, data: pd.DataFrame, 
                                 regressor_columns: List[str] = None) -> Dict[str, Any]:
        """贝叶斯优化Prophet参数"""
        if not BAYESIAN_AVAILABLE:
            logger.warning("贝叶斯优化不可用，使用网格搜索")
            return self._grid_search_prophet(data, regressor_columns)
        
        # 定义搜索空间
        dimensions = [
            Real(0.001, 0.5, name='changepoint_prior_scale'),
            Real(0.01, 100.0, name='seasonality_prior_scale'),
            Real(0.01, 100.0, name='holidays_prior_scale'),
            Categorical(['additive', 'multiplicative'], name='seasonality_mode'),
            Categorical(['linear'], name='growth')  # 暂时只使用linear
        ]
        
        # 定义目标函数
        @use_named_args(dimensions)
        def objective(**params):
            return self._evaluate_prophet_params(data, params, regressor_columns)
        
        # 执行贝叶斯优化
        result = gp_minimize(
            func=objective,
            dimensions=dimensions,
            n_calls=self.n_calls,
            random_state=self.random_state,
            acq_func='EI'
        )
        
        # 提取最优参数
        best_params = {
            'changepoint_prior_scale': result.x[0],
            'seasonality_prior_scale': result.x[1],
            'holidays_prior_scale': result.x[2],
            'seasonality_mode': result.x[3],
            'growth': result.x[4]
        }
        
        logger.info(f"Prophet贝叶斯优化完成，最优{self.scoring_metric}: {result.fun:.4f}")
        
        return {
            'best_params': best_params,
            'best_score': result.fun,
            'optimization_history': result.func_vals,
            'method': 'bayesian'
        }
    
    def _grid_search_prophet(self, data: pd.DataFrame, 
                           regressor_columns: List[str] = None) -> Dict[str, Any]:
        """网格搜索Prophet参数"""
        logger.info("开始Prophet网格搜索")
        
        # 生成参数组合
        param_grid = list(ParameterGrid(self.prophet_param_space))
        
        best_score = float('inf')
        best_params = None
        scores = []
        failed_count = 0
        
        logger.info(f"开始评估 {len(param_grid)} 个参数组合")
        
        for i, params in enumerate(param_grid):
            try:
                score = self._evaluate_prophet_params(data, params, regressor_columns)
                scores.append(score)
                
                if score < best_score:
                    best_score = score
                    best_params = params
                    logger.info(f"找到更好的参数组合，得分: {best_score:.4f}")
                
                if (i + 1) % 5 == 0:  # 更频繁的进度报告
                    logger.info(f"已完成 {i + 1}/{len(param_grid)} 个参数组合，当前最佳得分: {best_score:.4f}")
                    
            except Exception as e:
                logger.warning(f"参数组合 {params} 评估失败: {e}")
                scores.append(float('inf'))
                failed_count += 1
                
                # 如果失败率过高，提前终止
                if failed_count > len(param_grid) * 0.8:
                    logger.warning(f"失败率过高 ({failed_count}/{i+1})，提前终止优化")
                    break
                    
                continue
        
        logger.info(f"Prophet网格搜索完成，最优{self.scoring_metric}: {best_score:.4f}")
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'all_scores': scores,
            'method': 'grid_search'
        }
    
    def _bayesian_optimize_xgboost(self, data: pd.DataFrame, 
                                 regressor_columns: List[str] = None) -> Dict[str, Any]:
        """贝叶斯优化XGBoost参数"""
        if not BAYESIAN_AVAILABLE:
            logger.warning("贝叶斯优化不可用，使用网格搜索")
            return self._grid_search_xgboost(data, regressor_columns)
        
        # 定义搜索空间
        dimensions = [
            Integer(50, 300, name='n_estimators'),
            Integer(3, 8, name='max_depth'),
            Real(0.01, 0.2, name='learning_rate'),
            Real(0.6, 1.0, name='subsample'),
            Real(0.6, 1.0, name='colsample_bytree'),
            Real(0, 1.0, name='reg_alpha'),
            Real(0, 1.0, name='reg_lambda')
        ]
        
        # 定义目标函数
        @use_named_args(dimensions)
        def objective(**params):
            return self._evaluate_xgboost_params(data, params, regressor_columns)
        
        # 执行贝叶斯优化
        result = gp_minimize(
            func=objective,
            dimensions=dimensions,
            n_calls=self.n_calls,
            random_state=self.random_state,
            acq_func='EI'
        )
        
        # 提取最优参数
        best_params = {
            'n_estimators': result.x[0],
            'max_depth': result.x[1],
            'learning_rate': result.x[2],
            'subsample': result.x[3],
            'colsample_bytree': result.x[4],
            'reg_alpha': result.x[5],
            'reg_lambda': result.x[6]
        }
        
        logger.info(f"XGBoost贝叶斯优化完成，最优{self.scoring_metric}: {result.fun:.4f}")
        
        return {
            'best_params': best_params,
            'best_score': result.fun,
            'optimization_history': result.func_vals,
            'method': 'bayesian'
        }
    
    def _grid_search_xgboost(self, data: pd.DataFrame, 
                           regressor_columns: List[str] = None) -> Dict[str, Any]:
        """网格搜索XGBoost参数"""
        logger.info("开始XGBoost网格搜索")
        
        # 减少参数空间以提高效率
        reduced_param_space = {
            'n_estimators': [100, 200],
            'max_depth': [4, 6, 8],
            'learning_rate': [0.05, 0.1, 0.15],
            'subsample': [0.8, 1.0],
            'colsample_bytree': [0.8, 1.0]
        }
        
        param_grid = list(ParameterGrid(reduced_param_space))
        
        best_score = float('inf')
        best_params = None
        scores = []
        
        for i, params in enumerate(param_grid):
            try:
                score = self._evaluate_xgboost_params(data, params, regressor_columns)
                scores.append(score)
                
                if score < best_score:
                    best_score = score
                    best_params = params
                
                if (i + 1) % 5 == 0:
                    logger.info(f"已完成 {i + 1}/{len(param_grid)} 个参数组合")
                    
            except Exception as e:
                logger.warning(f"参数组合 {params} 评估失败: {e}")
                scores.append(float('inf'))
                continue
        
        logger.info(f"XGBoost网格搜索完成，最优{self.scoring_metric}: {best_score:.4f}")
        
        return {
            'best_params': best_params,
            'best_score': best_score,
            'all_scores': scores,
            'method': 'grid_search'
        }
    
    def _evaluate_prophet_params(self, data: pd.DataFrame, params: Dict[str, Any], 
                               regressor_columns: List[str] = None) -> float:
        """评估Prophet参数组合"""
        try:
            # 时间序列交叉验证
            tscv = TimeSeriesSplit(n_splits=self.n_splits)
            scores = []
            
            for train_idx, val_idx in tscv.split(data):
                train_data = data.iloc[train_idx]
                val_data = data.iloc[val_idx]
                
                try:
                    # 创建和训练模型
                    model = Prophet(**params)
                    
                    # 准备训练数据
                    prophet_train = train_data[['ds', 'y']].copy()
                    prophet_val = val_data[['ds']].copy()
                    
                    # 如果使用logistic增长，添加cap参数
                    if params.get('growth') == 'logistic':
                        # 设置容量为历史最大值的1.2倍
                        cap_value = train_data['y'].max() * 1.2
                        prophet_train['cap'] = cap_value
                        prophet_val['cap'] = cap_value
                    
                    # 添加回归变量
                    if regressor_columns:
                        for col in regressor_columns:
                            if col in train_data.columns:
                                model.add_regressor(col)
                                prophet_train[col] = train_data[col]
                                prophet_val[col] = val_data[col]
                    
                    # 训练和预测，添加错误处理
                    # 使用更严格的错误处理和日志记录
                    import warnings
                    warnings.filterwarnings('ignore')
                    
                    try:
                        # 添加详细的日志记录
                        logger.debug(f"开始训练参数组合: {params}")
                        
                        # 设置Prophet的详细程度为最低
                        import logging
                        cmdstanpy_logger = logging.getLogger('cmdstanpy')
                        original_level = cmdstanpy_logger.level
                        cmdstanpy_logger.setLevel(logging.ERROR)
                        
                        model.fit(prophet_train)
                        forecast = model.predict(prophet_val)
                        
                        # 恢复日志级别
                        cmdstanpy_logger.setLevel(original_level)
                        
                        logger.debug(f"参数组合训练成功: {params}")
                        
                    except Exception as e:
                        # 恢复日志级别
                        cmdstanpy_logger.setLevel(original_level)
                        
                        error_msg = str(e).lower()
                        if any(keyword in error_msg for keyword in ["operation not permitted", "cmdstanpy", "optimization terminated", "chain", "stan"]):
                            logger.warning(f"Prophet训练遇到Stan/cmdstanpy错误，跳过参数组合: {params}")
                            return float('inf')
                        else:
                            logger.warning(f"Prophet训练失败 ({type(e).__name__}): {e}")
                            return float('inf')
                    
                except Exception as fold_error:
                    logger.warning(f"折叠训练失败: {fold_error}")
                    return float('inf')
                
                # 计算评估指标
                y_true = val_data['y'].values
                y_pred = forecast['yhat'].values
                
                if self.scoring_metric == 'mape':
                    score = mean_absolute_percentage_error(y_true, y_pred)
                elif self.scoring_metric == 'rmse':
                    score = np.sqrt(mean_squared_error(y_true, y_pred))
                else:
                    score = mean_absolute_percentage_error(y_true, y_pred)
                
                scores.append(score)
            
            return np.mean(scores)
            
        except Exception as e:
            logger.warning(f"Prophet参数评估失败: {e}")
            return float('inf')
    
    def _evaluate_xgboost_params(self, data: pd.DataFrame, params: Dict[str, Any], 
                               regressor_columns: List[str] = None) -> float:
        """评估XGBoost参数组合"""
        try:
            # 准备特征
            features = self._prepare_xgboost_features(data, regressor_columns)
            y = data['y'].values
            
            # 时间序列交叉验证
            tscv = TimeSeriesSplit(n_splits=self.n_splits)
            scores = []
            
            for train_idx, val_idx in tscv.split(features):
                X_train, X_val = features.iloc[train_idx], features.iloc[val_idx]
                y_train, y_val = y[train_idx], y[val_idx]
                
                # 特征缩放
                scaler = StandardScaler()
                X_train_scaled = scaler.fit_transform(X_train)
                X_val_scaled = scaler.transform(X_val)
                
                # 创建和训练模型
                model_params = {
                    'objective': 'reg:squarederror',
                    'random_state': self.random_state,
                    **params
                }
                
                model = xgb.XGBRegressor(**model_params)
                model.fit(X_train_scaled, y_train)
                
                # 预测
                y_pred = model.predict(X_val_scaled)
                y_pred = np.maximum(y_pred, 0)  # 确保非负
                
                # 计算评估指标
                if self.scoring_metric == 'mape':
                    score = mean_absolute_percentage_error(y_val, y_pred)
                elif self.scoring_metric == 'rmse':
                    score = np.sqrt(mean_squared_error(y_val, y_pred))
                else:
                    score = mean_absolute_percentage_error(y_val, y_pred)
                
                scores.append(score)
            
            return np.mean(scores)
            
        except Exception as e:
            logger.warning(f"XGBoost参数评估失败: {e}")
            return float('inf')
    
    def _prepare_xgboost_features(self, data: pd.DataFrame, 
                                regressor_columns: List[str] = None) -> pd.DataFrame:
        """为XGBoost准备特征"""
        features = pd.DataFrame()
        
        # 时间特征
        features['year'] = data['ds'].dt.year
        features['month'] = data['ds'].dt.month
        features['day'] = data['ds'].dt.day
        features['dayofweek'] = data['ds'].dt.dayofweek
        features['dayofyear'] = data['ds'].dt.dayofyear
        features['week'] = data['ds'].dt.isocalendar().week
        features['quarter'] = data['ds'].dt.quarter
        
        # 滞后特征
        for lag in [1, 2, 3, 7]:
            if len(data) > lag:
                features[f'lag_{lag}'] = data['y'].shift(lag)
        
        # 移动平均特征
        for window in [3, 7]:
            if len(data) >= window:
                features[f'ma_{window}'] = data['y'].rolling(window=window).mean()
        
        # 趋势特征
        features['trend'] = np.arange(len(data))
        
        # 周期性特征
        features['sin_dayofyear'] = np.sin(2 * np.pi * features['dayofyear'] / 365.25)
        features['cos_dayofyear'] = np.cos(2 * np.pi * features['dayofyear'] / 365.25)
        
        # 添加回归变量
        if regressor_columns:
            for col in regressor_columns:
                if col in data.columns:
                    features[col] = data[col].values
        
        # 填充缺失值
        features = features.fillna(method='bfill').fillna(0)
        
        return features
    
    def optimize_hybrid_model(self, data: pd.DataFrame, 
                            regressor_columns: List[str] = None) -> Dict[str, Any]:
        """优化混合模型参数
        
        Args:
            data: 训练数据
            regressor_columns: 回归变量列名
            
        Returns:
            优化结果
        """
        logger.info("开始优化混合模型参数")
        
        # 优化Prophet参数
        prophet_result = self.optimize_prophet_params(data, 'grid', regressor_columns)
        
        # 优化XGBoost参数
        xgboost_result = self.optimize_xgboost_params(data, 'grid', regressor_columns)
        
        result = {
            'prophet_optimization': prophet_result,
            'xgboost_optimization': xgboost_result,
            'optimization_completed': True
        }
        
        logger.info("混合模型参数优化完成")
        return result
    
    def get_optimization_summary(self, optimization_result: Dict[str, Any]) -> str:
        """获取优化结果摘要"""
        summary = []
        summary.append("=== 超参数优化结果摘要 ===")
        
        if 'prophet_optimization' in optimization_result:
            prophet_result = optimization_result['prophet_optimization']
            summary.append(f"\nProphet模型优化:")
            summary.append(f"  方法: {prophet_result['method']}")
            summary.append(f"  最优{self.scoring_metric}: {prophet_result['best_score']:.4f}")
            summary.append(f"  最优参数: {prophet_result['best_params']}")
        
        if 'xgboost_optimization' in optimization_result:
            xgboost_result = optimization_result['xgboost_optimization']
            summary.append(f"\nXGBoost模型优化:")
            summary.append(f"  方法: {xgboost_result['method']}")
            summary.append(f"  最优{self.scoring_metric}: {xgboost_result['best_score']:.4f}")
            summary.append(f"  最优参数: {xgboost_result['best_params']}")
        
        return "\n".join(summary)