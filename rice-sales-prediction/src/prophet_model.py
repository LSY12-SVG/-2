"""Prophet销量预测模型

基于Facebook Prophet的时间序列预测模型，用于预测大米销量
"""

import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
from loguru import logger
import pickle
import os
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


class SalesProphetModel:
    """销量预测Prophet模型类"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化Prophet模型
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.prophet_config = config.get('prophet', {})
        self.models = {}  # 存储每个城市的模型
        self.forecasts = {}  # 存储预测结果
        
        # Prophet模型参数
        self.model_params = {
            'growth': self.prophet_config.get('growth', 'linear'),
            'yearly_seasonality': self.prophet_config.get('yearly_seasonality', True),
            'weekly_seasonality': self.prophet_config.get('weekly_seasonality', True),
            'daily_seasonality': self.prophet_config.get('daily_seasonality', False),
            'interval_width': self.prophet_config.get('interval_width', 0.8),
            'changepoint_prior_scale': self.prophet_config.get('changepoint_prior_scale', 0.05),
            'seasonality_prior_scale': self.prophet_config.get('seasonality_prior_scale', 10.0)
        }
        
        self.forecast_days = self.prophet_config.get('forecast_days', 7)
        
    def create_model(self, holidays: Optional[pd.DataFrame] = None) -> Prophet:
        """创建Prophet模型实例
        
        Args:
            holidays: 节假日数据DataFrame
            
        Returns:
            配置好的Prophet模型实例
        """
        model = Prophet(
            growth=self.model_params['growth'],
            yearly_seasonality=self.model_params['yearly_seasonality'],
            weekly_seasonality=self.model_params['weekly_seasonality'],
            daily_seasonality=self.model_params['daily_seasonality'],
            interval_width=self.model_params['interval_width'],
            changepoint_prior_scale=self.model_params['changepoint_prior_scale'],
            seasonality_prior_scale=self.model_params['seasonality_prior_scale']
        )
        
        # 添加节假日
        if holidays is not None and not holidays.empty:
            # 转换节假日数据格式
            prophet_holidays = holidays[['date', 'holiday']].rename(
                columns={'date': 'ds', 'holiday': 'holiday'}
            )
            model.holidays = prophet_holidays
            logger.info(f"添加了 {len(prophet_holidays)} 个节假日")
        
        # 添加自定义季节性
        model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
        
        return model
    
    def train_model(self, data: pd.DataFrame, city: str, 
                   holidays: Optional[pd.DataFrame] = None,
                   additional_regressors: Optional[Dict[str, pd.Series]] = None) -> Prophet:
        """训练指定城市的Prophet模型
        
        Args:
            data: Prophet格式的训练数据 (ds, y列)
            city: 城市名称
            holidays: 节假日数据
            additional_regressors: 额外的回归变量
            
        Returns:
            训练好的Prophet模型
        """
        logger.info(f"开始训练城市 {city} 的Prophet模型")
        
        if data.empty:
            raise ValueError(f"城市 {city} 的训练数据为空")
        
        # 创建模型
        model = self.create_model(holidays)
        
        # 添加额外的回归变量
        if additional_regressors:
            for regressor_name, regressor_data in additional_regressors.items():
                model.add_regressor(regressor_name)
                data[regressor_name] = regressor_data
                logger.info(f"添加回归变量: {regressor_name}")
        
        # 训练模型
        try:
            model.fit(data)
            self.models[city] = model
            logger.info(f"城市 {city} 的模型训练完成")
            return model
            
        except Exception as e:
            logger.error(f"城市 {city} 的模型训练失败: {e}")
            raise
    
    def predict(self, city: str, periods: Optional[int] = None,
               future_regressors: Optional[Dict[str, List]] = None,
               weather_impact: float = 1.0) -> pd.DataFrame:
        """使用训练好的模型进行预测
        
        Args:
            city: 城市名称
            periods: 预测天数，默认使用配置中的值
            future_regressors: 未来时期的回归变量值
            weather_impact: 天气影响系数，默认为1.0（无影响）
            
        Returns:
            预测结果DataFrame
        """
        if city not in self.models:
            raise ValueError(f"城市 {city} 的模型尚未训练")
        
        model = self.models[city]
        periods = periods or self.forecast_days
        
        logger.info(f"开始预测城市 {city} 未来 {periods} 天的销量")
        
        # 创建未来时间框架
        future = model.make_future_dataframe(periods=periods)
        
        # 添加未来的回归变量
        if future_regressors:
            for regressor_name, regressor_values in future_regressors.items():
                if len(regressor_values) >= len(future):
                    future[regressor_name] = regressor_values[:len(future)]
                else:
                    logger.warning(f"回归变量 {regressor_name} 的值不足，使用最后一个值填充")
                    extended_values = regressor_values + [regressor_values[-1]] * (len(future) - len(regressor_values))
                    future[regressor_name] = extended_values
        
        # 进行预测
        try:
            forecast = model.predict(future)
            
            # 只保留未来的预测结果
            future_forecast = forecast.tail(periods).copy()
            
            # 添加城市信息
            future_forecast['city'] = city
            
            # 应用天气影响系数
            if weather_impact != 1.0:
                future_forecast['yhat'] = future_forecast['yhat'] * weather_impact
                future_forecast['yhat_lower'] = future_forecast['yhat_lower'] * weather_impact
                future_forecast['yhat_upper'] = future_forecast['yhat_upper'] * weather_impact
                logger.info(f"应用天气影响系数 {weather_impact:.3f} 到城市 {city} 的预测结果")
            
            # 确保预测值非负
            future_forecast['yhat'] = future_forecast['yhat'].clip(lower=0)
            future_forecast['yhat_lower'] = future_forecast['yhat_lower'].clip(lower=0)
            future_forecast['yhat_upper'] = future_forecast['yhat_upper'].clip(lower=0)
            
            self.forecasts[city] = future_forecast
            
            logger.info(f"城市 {city} 的预测完成，平均预测销量: {future_forecast['yhat'].mean():.2f}")
            return future_forecast
            
        except Exception as e:
            logger.error(f"城市 {city} 的预测失败: {e}")
            raise
    
    def batch_predict(self, cities: List[str], periods: Optional[int] = None) -> Dict[str, pd.DataFrame]:
        """批量预测多个城市的销量
        
        Args:
            cities: 城市列表
            periods: 预测天数
            
        Returns:
            各城市预测结果字典
        """
        results = {}
        
        for city in cities:
            try:
                forecast = self.predict(city, periods)
                results[city] = forecast
            except Exception as e:
                logger.error(f"城市 {city} 预测失败: {e}")
                continue
        
        logger.info(f"批量预测完成，成功预测 {len(results)}/{len(cities)} 个城市")
        return results
    
    def evaluate_model(self, city: str, cv_horizon: str = '7 days', 
                      cv_period: str = '3 days', cv_initial: str = '21 days') -> Dict[str, float]:
        """评估模型性能
        
        Args:
            city: 城市名称
            cv_horizon: 交叉验证预测范围
            cv_period: 交叉验证周期
            cv_initial: 交叉验证初始训练期
            
        Returns:
            模型评估指标字典
        """
        if city not in self.models:
            raise ValueError(f"城市 {city} 的模型尚未训练")
        
        model = self.models[city]
        
        logger.info(f"开始评估城市 {city} 的模型性能")
        
        try:
            # 交叉验证
            df_cv = cross_validation(
                model, 
                horizon=cv_horizon, 
                period=cv_period, 
                initial=cv_initial
            )
            
            # 计算性能指标
            df_p = performance_metrics(df_cv)
            
            # 提取关键指标
            metrics = {
                'mae': df_p['mae'].mean(),
                'mape': df_p['mape'].mean(),
                'rmse': df_p['rmse'].mean(),
                'coverage': df_p['coverage'].mean()
            }
            
            logger.info(f"城市 {city} 模型评估完成: MAE={metrics['mae']:.2f}, MAPE={metrics['mape']:.4f}")
            return metrics
            
        except Exception as e:
            logger.error(f"城市 {city} 模型评估失败: {e}")
            return {}
    
    def save_model(self, city: str, model_dir: str = "models") -> str:
        """保存训练好的模型
        
        Args:
            city: 城市名称
            model_dir: 模型保存目录
            
        Returns:
            模型文件路径
        """
        if city not in self.models:
            raise ValueError(f"城市 {city} 的模型尚未训练")
        
        # 创建模型目录
        Path(model_dir).mkdir(parents=True, exist_ok=True)
        
        # 模型文件路径
        model_path = os.path.join(model_dir, f"prophet_model_{city}.pkl")
        
        try:
            with open(model_path, 'wb') as f:
                pickle.dump(self.models[city], f)
            
            logger.info(f"城市 {city} 的模型已保存到: {model_path}")
            return model_path
            
        except Exception as e:
            logger.error(f"保存城市 {city} 的模型失败: {e}")
            raise
    
    def load_model(self, city: str, model_path: str) -> Prophet:
        """加载已保存的模型
        
        Args:
            city: 城市名称
            model_path: 模型文件路径
            
        Returns:
            加载的Prophet模型
        """
        try:
            with open(model_path, 'rb') as f:
                model = pickle.load(f)
            
            self.models[city] = model
            logger.info(f"城市 {city} 的模型已从 {model_path} 加载")
            return model
            
        except Exception as e:
            logger.error(f"加载城市 {city} 的模型失败: {e}")
            raise
    
    def plot_forecast(self, city: str, save_path: Optional[str] = None) -> None:
        """绘制预测结果图
        
        Args:
            city: 城市名称
            save_path: 图片保存路径
        """
        if city not in self.models or city not in self.forecasts:
            raise ValueError(f"城市 {city} 的模型或预测结果不存在")
        
        model = self.models[city]
        forecast = self.forecasts[city]
        
        # 创建图形
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # 绘制完整预测图
        model.plot(model.predict(model.make_future_dataframe(periods=self.forecast_days)), ax=ax1)
        ax1.set_title(f'{city} - 销量预测 (完整时间序列)', fontsize=14, fontweight='bold')
        ax1.set_xlabel('日期')
        ax1.set_ylabel('销量 (kg)')
        
        # 绘制未来预测详情
        ax2.plot(forecast['ds'], forecast['yhat'], 'b-', linewidth=2, label='预测值')
        ax2.fill_between(forecast['ds'], forecast['yhat_lower'], forecast['yhat_upper'], 
                        alpha=0.3, color='blue', label='置信区间')
        ax2.set_title(f'{city} - 未来{self.forecast_days}天销量预测', fontsize=14, fontweight='bold')
        ax2.set_xlabel('日期')
        ax2.set_ylabel('销量 (kg)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"预测图已保存到: {save_path}")
        
        plt.show()
    
    def plot_components(self, city: str, save_path: Optional[str] = None) -> None:
        """绘制预测组件分解图
        
        Args:
            city: 城市名称
            save_path: 图片保存路径
        """
        if city not in self.models:
            raise ValueError(f"城市 {city} 的模型不存在")
        
        model = self.models[city]
        forecast = model.predict(model.make_future_dataframe(periods=self.forecast_days))
        
        # 绘制组件图
        fig = model.plot_components(forecast, figsize=(12, 8))
        fig.suptitle(f'{city} - 预测组件分解', fontsize=16, fontweight='bold')
        
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.rcParams['axes.unicode_minus'] = False
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"组件图已保存到: {save_path}")
        
        plt.show()
    
    def get_forecast_summary(self, city: str) -> Dict[str, Any]:
        """获取预测结果摘要
        
        Args:
            city: 城市名称
            
        Returns:
            预测摘要字典
        """
        if city not in self.forecasts:
            raise ValueError(f"城市 {city} 的预测结果不存在")
        
        forecast = self.forecasts[city]
        
        summary = {
            'city': city,
            'forecast_period': {
                'start': forecast['ds'].min().strftime('%Y-%m-%d'),
                'end': forecast['ds'].max().strftime('%Y-%m-%d'),
                'days': len(forecast)
            },
            'predicted_sales': {
                'total': forecast['yhat'].sum(),
                'daily_average': forecast['yhat'].mean(),
                'daily_min': forecast['yhat'].min(),
                'daily_max': forecast['yhat'].max(),
                'std': forecast['yhat'].std()
            },
            'confidence_interval': {
                'lower_total': forecast['yhat_lower'].sum(),
                'upper_total': forecast['yhat_upper'].sum(),
                'average_width': (forecast['yhat_upper'] - forecast['yhat_lower']).mean()
            },
            'daily_forecasts': forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].to_dict('records')
        }
        
        return summary
    
    def get_all_forecasts_summary(self) -> Dict[str, Any]:
        """获取所有城市的预测摘要
        
        Returns:
            所有城市预测摘要字典
        """
        if not self.forecasts:
            return {}
        
        all_forecasts = pd.concat(self.forecasts.values(), ignore_index=True)
        
        summary = {
            'total_cities': len(self.forecasts),
            'forecast_period': {
                'start': all_forecasts['ds'].min().strftime('%Y-%m-%d'),
                'end': all_forecasts['ds'].max().strftime('%Y-%m-%d'),
                'days': self.forecast_days
            },
            'total_predicted_sales': all_forecasts['yhat'].sum(),
            'cities_summary': {}
        }
        
        # 各城市摘要
        for city in self.forecasts.keys():
            city_forecast = self.forecasts[city]
            summary['cities_summary'][city] = {
                'total_sales': city_forecast['yhat'].sum(),
                'daily_average': city_forecast['yhat'].mean(),
                'confidence_range': {
                    'lower': city_forecast['yhat_lower'].sum(),
                    'upper': city_forecast['yhat_upper'].sum()
                }
            }
        
        return summary