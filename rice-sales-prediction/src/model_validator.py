"""模型验证体系

提供完善的模型验证功能，包括交叉验证、多指标评估、模型比较等
"""

import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, mean_absolute_percentage_error,
    r2_score, median_absolute_error
)
from sklearn.preprocessing import StandardScaler
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Optional
from loguru import logger
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')


class ModelValidator:
    """模型验证器"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化验证器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.validation_config = config.get('validation', {})
        
        # 验证参数
        self.cv_splits = self.validation_config.get('cv_splits', 5)
        self.test_size = self.validation_config.get('test_size', 0.2)
        self.validation_horizon = self.validation_config.get('horizon_days', 30)
        self.initial_training_days = self.validation_config.get('initial_days', 365)
        
        # 评估指标
        self.metrics = [
            'mae', 'rmse', 'mape', 'r2', 'median_ae', 'max_error', 'bias'
        ]
        
        logger.info("模型验证器初始化完成")
    
    def comprehensive_validation(self, model, data: pd.DataFrame, 
                               model_type: str = 'prophet',
                               regressor_columns: List[str] = None) -> Dict[str, Any]:
        """综合模型验证
        
        Args:
            model: 训练好的模型
            data: 验证数据
            model_type: 模型类型 ('prophet', 'xgboost', 'hybrid')
            regressor_columns: 回归变量列名
            
        Returns:
            验证结果字典
        """
        logger.info(f"开始{model_type}模型综合验证")
        
        results = {
            'model_type': model_type,
            'validation_date': datetime.now().isoformat(),
            'data_info': self._get_data_info(data)
        }
        
        # 1. 时间序列交叉验证
        cv_results = self.time_series_cross_validation(model, data, model_type, regressor_columns)
        results['cross_validation'] = cv_results
        
        # 2. 留出验证
        holdout_results = self.holdout_validation(model, data, model_type, regressor_columns)
        results['holdout_validation'] = holdout_results
        
        # 3. 滚动窗口验证
        rolling_results = self.rolling_window_validation(model, data, model_type, regressor_columns)
        results['rolling_validation'] = rolling_results
        
        # 4. 残差分析
        residual_analysis = self.residual_analysis(holdout_results['predictions'], holdout_results['actuals'])
        results['residual_analysis'] = residual_analysis
        
        # 5. 稳定性分析
        stability_analysis = self.stability_analysis(cv_results['fold_metrics'])
        results['stability_analysis'] = stability_analysis
        
        logger.info(f"{model_type}模型综合验证完成")
        return results
    
    def time_series_cross_validation(self, model, data: pd.DataFrame, 
                                   model_type: str = 'prophet',
                                   regressor_columns: List[str] = None) -> Dict[str, Any]:
        """时间序列交叉验证"""
        logger.info("执行时间序列交叉验证")
        
        tscv = TimeSeriesSplit(n_splits=self.cv_splits)
        fold_metrics = []
        all_predictions = []
        all_actuals = []
        
        for fold, (train_idx, val_idx) in enumerate(tscv.split(data)):
            logger.info(f"执行第 {fold + 1}/{self.cv_splits} 折验证")
            
            train_data = data.iloc[train_idx]
            val_data = data.iloc[val_idx]
            
            try:
                # 根据模型类型进行预测
                if model_type == 'prophet':
                    predictions = self._prophet_cv_predict(model, train_data, val_data, regressor_columns)
                elif model_type == 'xgboost':
                    predictions = self._xgboost_cv_predict(model, train_data, val_data, regressor_columns)
                else:
                    raise ValueError(f"不支持的模型类型: {model_type}")
                
                actuals = val_data['y'].values
                
                # 计算指标
                metrics = self._calculate_all_metrics(actuals, predictions)
                metrics['fold'] = fold + 1
                metrics['train_size'] = len(train_data)
                metrics['val_size'] = len(val_data)
                
                fold_metrics.append(metrics)
                all_predictions.extend(predictions)
                all_actuals.extend(actuals)
                
            except Exception as e:
                logger.error(f"第 {fold + 1} 折验证失败: {e}")
                continue
        
        # 计算总体指标
        overall_metrics = self._calculate_all_metrics(np.array(all_actuals), np.array(all_predictions))
        
        return {
            'fold_metrics': fold_metrics,
            'overall_metrics': overall_metrics,
            'cv_splits': self.cv_splits,
            'total_predictions': len(all_predictions)
        }
    
    def holdout_validation(self, model, data: pd.DataFrame, 
                         model_type: str = 'prophet',
                         regressor_columns: List[str] = None) -> Dict[str, Any]:
        """留出验证"""
        logger.info("执行留出验证")
        
        # 分割数据
        split_idx = int(len(data) * (1 - self.test_size))
        train_data = data.iloc[:split_idx]
        test_data = data.iloc[split_idx:]
        
        try:
            # 根据模型类型进行预测
            if model_type == 'prophet':
                predictions = self._prophet_cv_predict(model, train_data, test_data, regressor_columns)
            elif model_type == 'xgboost':
                predictions = self._xgboost_cv_predict(model, train_data, test_data, regressor_columns)
            else:
                raise ValueError(f"不支持的模型类型: {model_type}")
            
            actuals = test_data['y'].values
            
            # 计算指标
            metrics = self._calculate_all_metrics(actuals, predictions)
            
            return {
                'metrics': metrics,
                'predictions': predictions,
                'actuals': actuals,
                'test_dates': test_data['ds'].values,
                'train_size': len(train_data),
                'test_size': len(test_data)
            }
            
        except Exception as e:
            logger.error(f"留出验证失败: {e}")
            return {'error': str(e)}
    
    def rolling_window_validation(self, model, data: pd.DataFrame, 
                                model_type: str = 'prophet',
                                regressor_columns: List[str] = None) -> Dict[str, Any]:
        """滚动窗口验证"""
        logger.info("执行滚动窗口验证")
        
        window_size = self.initial_training_days
        horizon = self.validation_horizon
        
        if len(data) < window_size + horizon:
            logger.warning("数据量不足以进行滚动窗口验证")
            return {'error': '数据量不足'}
        
        window_metrics = []
        all_predictions = []
        all_actuals = []
        
        # 滚动窗口
        start_idx = 0
        while start_idx + window_size + horizon <= len(data):
            train_end = start_idx + window_size
            test_end = train_end + horizon
            
            train_data = data.iloc[start_idx:train_end]
            test_data = data.iloc[train_end:test_end]
            
            try:
                # 根据模型类型进行预测
                if model_type == 'prophet':
                    predictions = self._prophet_cv_predict(model, train_data, test_data, regressor_columns)
                elif model_type == 'xgboost':
                    predictions = self._xgboost_cv_predict(model, train_data, test_data, regressor_columns)
                else:
                    raise ValueError(f"不支持的模型类型: {model_type}")
                
                actuals = test_data['y'].values
                
                # 计算指标
                metrics = self._calculate_all_metrics(actuals, predictions)
                metrics['window_start'] = start_idx
                metrics['window_end'] = train_end
                metrics['test_start'] = train_end
                metrics['test_end'] = test_end
                
                window_metrics.append(metrics)
                all_predictions.extend(predictions)
                all_actuals.extend(actuals)
                
                # 移动窗口
                start_idx += horizon
                
            except Exception as e:
                logger.error(f"滚动窗口验证失败: {e}")
                start_idx += horizon
                continue
        
        # 计算总体指标
        overall_metrics = self._calculate_all_metrics(np.array(all_actuals), np.array(all_predictions))
        
        return {
            'window_metrics': window_metrics,
            'overall_metrics': overall_metrics,
            'num_windows': len(window_metrics),
            'window_size': window_size,
            'horizon': horizon
        }
    
    def residual_analysis(self, predictions: np.ndarray, actuals: np.ndarray) -> Dict[str, Any]:
        """残差分析"""
        logger.info("执行残差分析")
        
        residuals = actuals - predictions
        
        analysis = {
            'residual_stats': {
                'mean': np.mean(residuals),
                'std': np.std(residuals),
                'min': np.min(residuals),
                'max': np.max(residuals),
                'median': np.median(residuals),
                'q25': np.percentile(residuals, 25),
                'q75': np.percentile(residuals, 75)
            },
            'normality_test': self._test_normality(residuals),
            'autocorrelation': self._test_autocorrelation(residuals),
            'heteroscedasticity': self._test_heteroscedasticity(predictions, residuals)
        }
        
        return analysis
    
    def stability_analysis(self, fold_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
        """稳定性分析"""
        logger.info("执行稳定性分析")
        
        if not fold_metrics:
            return {'error': '无折验证指标'}
        
        # 提取各折的指标
        metrics_by_fold = {}
        for metric in self.metrics:
            values = [fold.get(metric, np.nan) for fold in fold_metrics]
            metrics_by_fold[metric] = {
                'mean': np.nanmean(values),
                'std': np.nanstd(values),
                'min': np.nanmin(values),
                'max': np.nanmax(values),
                'cv': np.nanstd(values) / np.nanmean(values) if np.nanmean(values) != 0 else np.inf
            }
        
        # 计算稳定性得分
        stability_score = self._calculate_stability_score(metrics_by_fold)
        
        return {
            'metrics_stability': metrics_by_fold,
            'stability_score': stability_score,
            'interpretation': self._interpret_stability(stability_score)
        }
    
    def _prophet_cv_predict(self, base_model, train_data: pd.DataFrame, 
                          test_data: pd.DataFrame, regressor_columns: List[str] = None) -> np.ndarray:
        """Prophet交叉验证预测"""
        # 创建新的模型实例
        model_params = {
            'growth': base_model.growth,
            'yearly_seasonality': base_model.yearly_seasonality,
            'weekly_seasonality': base_model.weekly_seasonality,
            'daily_seasonality': base_model.daily_seasonality,
            'interval_width': base_model.interval_width
        }
        
        model = Prophet(**model_params)
        
        # 准备训练数据
        prophet_train = train_data[['ds', 'y']].copy()
        prophet_test = test_data[['ds']].copy()
        
        # 添加回归变量
        if regressor_columns:
            for col in regressor_columns:
                if col in train_data.columns:
                    model.add_regressor(col)
                    prophet_train[col] = train_data[col]
                    prophet_test[col] = test_data[col]
        
        # 训练和预测
        model.fit(prophet_train)
        forecast = model.predict(prophet_test)
        
        return forecast['yhat'].values
    
    def _xgboost_cv_predict(self, base_model, train_data: pd.DataFrame, 
                          test_data: pd.DataFrame, regressor_columns: List[str] = None) -> np.ndarray:
        """XGBoost交叉验证预测"""
        # 准备特征
        train_features = self._prepare_xgboost_features(train_data, regressor_columns)
        test_features = self._prepare_xgboost_features(test_data, regressor_columns)
        
        # 特征缩放
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(train_features)
        X_test_scaled = scaler.transform(test_features)
        
        y_train = train_data['y'].values
        
        # 创建新的模型实例
        model_params = base_model.get_params()
        model = xgb.XGBRegressor(**model_params)
        
        # 训练和预测
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
        
        return np.maximum(predictions, 0)  # 确保非负
    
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
        
        # 添加回归变量
        if regressor_columns:
            for col in regressor_columns:
                if col in data.columns:
                    features[col] = data[col].values
        
        # 填充缺失值
        features = features.fillna(method='bfill').fillna(0)
        
        return features
    
    def _calculate_all_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """计算所有评估指标"""
        # 确保预测值非负
        y_pred = np.maximum(y_pred, 0)
        
        metrics = {
            'mae': mean_absolute_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mape': mean_absolute_percentage_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'median_ae': median_absolute_error(y_true, y_pred),
            'max_error': np.max(np.abs(y_true - y_pred)),
            'bias': np.mean(y_pred - y_true)
        }
        
        return metrics
    
    def _get_data_info(self, data: pd.DataFrame) -> Dict[str, Any]:
        """获取数据信息"""
        return {
            'total_samples': len(data),
            'date_range': {
                'start': data['ds'].min().isoformat(),
                'end': data['ds'].max().isoformat()
            },
            'target_stats': {
                'mean': data['y'].mean(),
                'std': data['y'].std(),
                'min': data['y'].min(),
                'max': data['y'].max()
            }
        }
    
    def _test_normality(self, residuals: np.ndarray) -> Dict[str, Any]:
        """正态性检验"""
        try:
            from scipy import stats
            statistic, p_value = stats.jarque_bera(residuals)
            return {
                'test': 'Jarque-Bera',
                'statistic': statistic,
                'p_value': p_value,
                'is_normal': p_value > 0.05
            }
        except ImportError:
            return {'error': 'scipy未安装，无法进行正态性检验'}
    
    def _test_autocorrelation(self, residuals: np.ndarray) -> Dict[str, Any]:
        """自相关检验"""
        try:
            from statsmodels.stats.diagnostic import acorr_ljungbox
            result = acorr_ljungbox(residuals, lags=10, return_df=True)
            return {
                'test': 'Ljung-Box',
                'p_values': result['lb_pvalue'].tolist(),
                'has_autocorrelation': any(result['lb_pvalue'] < 0.05)
            }
        except ImportError:
            # 简单的自相关计算
            autocorr = np.corrcoef(residuals[:-1], residuals[1:])[0, 1]
            return {
                'test': 'Simple Autocorrelation',
                'lag1_correlation': autocorr,
                'has_autocorrelation': abs(autocorr) > 0.1
            }
    
    def _test_heteroscedasticity(self, predictions: np.ndarray, residuals: np.ndarray) -> Dict[str, Any]:
        """异方差检验"""
        try:
            from scipy import stats
            # Breusch-Pagan检验的简化版本
            correlation = np.corrcoef(predictions, np.abs(residuals))[0, 1]
            return {
                'test': 'Correlation with predictions',
                'correlation': correlation,
                'has_heteroscedasticity': abs(correlation) > 0.3
            }
        except Exception:
            return {'error': '异方差检验失败'}
    
    def _calculate_stability_score(self, metrics_by_fold: Dict[str, Dict[str, float]]) -> float:
        """计算稳定性得分"""
        # 基于变异系数计算稳定性得分
        cv_values = []
        for metric, stats in metrics_by_fold.items():
            if metric in ['mape', 'mae', 'rmse'] and not np.isinf(stats['cv']):
                cv_values.append(stats['cv'])
        
        if not cv_values:
            return 0.0
        
        # 稳定性得分：变异系数越小，稳定性越高
        avg_cv = np.mean(cv_values)
        stability_score = max(0, 1 - avg_cv)
        
        return stability_score
    
    def _interpret_stability(self, stability_score: float) -> str:
        """解释稳定性得分"""
        if stability_score >= 0.8:
            return "模型非常稳定"
        elif stability_score >= 0.6:
            return "模型较为稳定"
        elif stability_score >= 0.4:
            return "模型稳定性一般"
        else:
            return "模型不稳定，需要改进"
    
    def compare_models(self, validation_results: List[Dict[str, Any]]) -> Dict[str, Any]:
        """比较多个模型的验证结果"""
        logger.info("比较模型性能")
        
        if len(validation_results) < 2:
            return {'error': '至少需要两个模型进行比较'}
        
        comparison = {
            'models': [],
            'best_model': {},
            'ranking': {}
        }
        
        # 提取各模型的关键指标
        for result in validation_results:
            model_info = {
                'model_type': result['model_type'],
                'metrics': result.get('holdout_validation', {}).get('metrics', {}),
                'stability_score': result.get('stability_analysis', {}).get('stability_score', 0)
            }
            comparison['models'].append(model_info)
        
        # 根据MAPE排名
        models_with_mape = [m for m in comparison['models'] if 'mape' in m['metrics']]
        if models_with_mape:
            best_model = min(models_with_mape, key=lambda x: x['metrics']['mape'])
            comparison['best_model'] = best_model
            
            # 创建排名
            sorted_models = sorted(models_with_mape, key=lambda x: x['metrics']['mape'])
            comparison['ranking'] = {
                f"rank_{i+1}": model['model_type'] 
                for i, model in enumerate(sorted_models)
            }
        
        return comparison
    
    def generate_validation_report(self, validation_result: Dict[str, Any]) -> str:
        """生成验证报告"""
        report = []
        report.append("=== 模型验证报告 ===")
        report.append(f"模型类型: {validation_result['model_type']}")
        report.append(f"验证时间: {validation_result['validation_date']}")
        
        # 数据信息
        data_info = validation_result['data_info']
        report.append(f"\n数据信息:")
        report.append(f"  样本数量: {data_info['total_samples']}")
        report.append(f"  时间范围: {data_info['date_range']['start']} 至 {data_info['date_range']['end']}")
        
        # 留出验证结果
        if 'holdout_validation' in validation_result:
            holdout = validation_result['holdout_validation']
            if 'metrics' in holdout:
                metrics = holdout['metrics']
                report.append(f"\n留出验证结果:")
                report.append(f"  MAE: {metrics.get('mae', 0):.4f}")
                report.append(f"  RMSE: {metrics.get('rmse', 0):.4f}")
                report.append(f"  MAPE: {metrics.get('mape', 0):.4f}")
                report.append(f"  R²: {metrics.get('r2', 0):.4f}")
        
        # 交叉验证结果
        if 'cross_validation' in validation_result:
            cv = validation_result['cross_validation']
            if 'overall_metrics' in cv:
                metrics = cv['overall_metrics']
                report.append(f"\n交叉验证结果:")
                report.append(f"  MAE: {metrics.get('mae', 0):.4f}")
                report.append(f"  RMSE: {metrics.get('rmse', 0):.4f}")
                report.append(f"  MAPE: {metrics.get('mape', 0):.4f}")
                report.append(f"  R²: {metrics.get('r2', 0):.4f}")
        
        # 稳定性分析
        if 'stability_analysis' in validation_result:
            stability = validation_result['stability_analysis']
            report.append(f"\n稳定性分析:")
            report.append(f"  稳定性得分: {stability.get('stability_score', 0):.4f}")
            report.append(f"  稳定性评价: {stability.get('interpretation', '未知')}")
        
        return "\n".join(report)