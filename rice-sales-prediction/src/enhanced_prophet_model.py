"""增强Prophet模型

支持更多业务特征和影响因子的Prophet销量预测模型
"""

import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.diagnostics import cross_validation, performance_metrics
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from loguru import logger
import yaml
import warnings
warnings.filterwarnings('ignore')


class EnhancedProphetModel:
    """增强Prophet模型类"""
    
    def __init__(self, config: Dict):
        """初始化增强Prophet模型
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.prophet_config = config.get('prophet', {})
        self.model = None
        self.city = None
        self.feature_columns = [
            'is_holiday', 'temperature', 'humidity', 'weekday', 
            'month', 'quarter', 'promotion_type'
        ]
        
        # 节假日定义
        self.holidays = self._create_holidays_df()
        
    def _create_holidays_df(self) -> pd.DataFrame:
        """创建节假日DataFrame"""
        holidays_data = [
            {'holiday': '元旦', 'ds': '2023-01-01', 'lower_window': 0, 'upper_window': 0},
            {'holiday': '春节', 'ds': '2023-01-22', 'lower_window': -3, 'upper_window': 3},
            {'holiday': '清明节', 'ds': '2023-04-05', 'lower_window': -1, 'upper_window': 1},
            {'holiday': '劳动节', 'ds': '2023-05-01', 'lower_window': 0, 'upper_window': 2},
            {'holiday': '端午节', 'ds': '2023-06-22', 'lower_window': 0, 'upper_window': 0},
            {'holiday': '中秋节', 'ds': '2023-09-29', 'lower_window': -1, 'upper_window': 1},
            {'holiday': '国庆节', 'ds': '2023-10-01', 'lower_window': 0, 'upper_window': 6},
            
            {'holiday': '元旦', 'ds': '2024-01-01', 'lower_window': 0, 'upper_window': 0},
            {'holiday': '春节', 'ds': '2024-02-10', 'lower_window': -3, 'upper_window': 3},
            {'holiday': '清明节', 'ds': '2024-04-04', 'lower_window': -1, 'upper_window': 1},
            {'holiday': '劳动节', 'ds': '2024-05-01', 'lower_window': 0, 'upper_window': 2},
            {'holiday': '端午节', 'ds': '2024-06-10', 'lower_window': 0, 'upper_window': 0},
            {'holiday': '中秋节', 'ds': '2024-09-15', 'lower_window': -1, 'upper_window': 1},
            {'holiday': '国庆节', 'ds': '2024-10-01', 'lower_window': 0, 'upper_window': 6},
            
            {'holiday': '元旦', 'ds': '2025-01-01', 'lower_window': 0, 'upper_window': 0},
            {'holiday': '春节', 'ds': '2025-01-29', 'lower_window': -3, 'upper_window': 3},
            {'holiday': '清明节', 'ds': '2025-04-05', 'lower_window': -1, 'upper_window': 1},
            {'holiday': '劳动节', 'ds': '2025-05-01', 'lower_window': 0, 'upper_window': 2},
            {'holiday': '端午节', 'ds': '2025-05-31', 'lower_window': 0, 'upper_window': 0},
            {'holiday': '中秋节', 'ds': '2025-10-06', 'lower_window': -1, 'upper_window': 1},
            {'holiday': '国庆节', 'ds': '2025-10-01', 'lower_window': 0, 'upper_window': 6}
        ]
        
        return pd.DataFrame(holidays_data)
    
    def prepare_data(self, data: pd.DataFrame, city: str) -> pd.DataFrame:
        """准备训练数据
        
        Args:
            data: 原始数据
            city: 城市名称
            
        Returns:
            处理后的数据
        """
        self.city = city
        
        # 筛选城市数据
        city_data = data[data['city'] == city].copy()
        
        if len(city_data) == 0:
            raise ValueError(f"未找到城市 {city} 的数据")
        
        # 转换日期格式
        city_data['ds'] = pd.to_datetime(city_data['date'])
        city_data['y'] = city_data['sales']
        
        # 处理促销类型（转换为数值）
        promotion_mapping = {
            '': 0, '满减活动': 1, '买赠活动': 2, 
            '会员日': 3, '限时特价': 4
        }
        city_data['promotion_numeric'] = city_data['promotion_type'].map(promotion_mapping).fillna(0)
        
        # 添加额外特征
        city_data['is_weekend'] = (city_data['weekday'] >= 5).astype(int)
        city_data['is_month_end'] = (city_data['ds'].dt.day >= 28).astype(int)
        city_data['season'] = ((city_data['month'] - 1) // 3 + 1)
        
        # 温度和湿度标准化
        city_data['temp_normalized'] = (city_data['temperature'] - city_data['temperature'].mean()) / city_data['temperature'].std()
        city_data['humidity_normalized'] = (city_data['humidity'] - city_data['humidity'].mean()) / city_data['humidity'].std()
        
        logger.info(f"城市 {city} 数据准备完成: {len(city_data)} 条记录")
        return city_data.sort_values('ds')
    
    def train(self, data: pd.DataFrame, city: str) -> Dict:
        """训练模型
        
        Args:
            data: 训练数据
            city: 城市名称
            
        Returns:
            训练结果字典
        """
        try:
            # 准备数据
            train_data = self.prepare_data(data, city)
            
            if len(train_data) < 30:
                logger.warning(f"城市 {city} 数据量不足({len(train_data)}条)，建议至少30条")
            
            # 创建Prophet模型
            self.model = Prophet(
                growth=self.prophet_config.get('growth', 'linear'),
                seasonality_mode=self.prophet_config.get('seasonality_mode', 'multiplicative'),
                yearly_seasonality=self.prophet_config.get('yearly_seasonality', True),
                weekly_seasonality=self.prophet_config.get('weekly_seasonality', True),
                daily_seasonality=self.prophet_config.get('daily_seasonality', False),
                holidays=self.holidays,
                seasonality_prior_scale=self.prophet_config.get('seasonality_prior_scale', 10.0),
                holidays_prior_scale=self.prophet_config.get('holidays_prior_scale', 10.0),
                changepoint_prior_scale=self.prophet_config.get('changepoint_prior_scale', 0.05),
                interval_width=self.prophet_config.get('interval_width', 0.8)
            )
            
            # 添加额外回归变量
            regressors = [
                ('temperature', 'temp_normalized'),
                ('humidity', 'humidity_normalized'), 
                ('is_weekend', 'is_weekend'),
                ('promotion', 'promotion_numeric'),
                ('is_month_end', 'is_month_end')
            ]
            
            for regressor_name, column_name in regressors:
                if column_name in train_data.columns:
                    self.model.add_regressor(regressor_name)
            
            # 添加自定义季节性
            self.model.add_seasonality(name='monthly', period=30.5, fourier_order=5)
            self.model.add_seasonality(name='quarterly', period=91.25, fourier_order=3)
            
            # 准备训练数据
            model_data = train_data[['ds', 'y']].copy()
            
            # 添加回归变量
            for regressor_name, column_name in regressors:
                if column_name in train_data.columns:
                    model_data[regressor_name] = train_data[column_name]
            
            # 训练模型
            logger.info(f"开始训练城市 {city} 的Prophet模型...")
            self.model.fit(model_data)
            
            # 计算训练指标
            train_predictions = self.model.predict(model_data)
            train_mae = np.mean(np.abs(train_predictions['yhat'] - model_data['y']))
            train_mape = np.mean(np.abs((model_data['y'] - train_predictions['yhat']) / model_data['y'])) * 100
            train_rmse = np.sqrt(np.mean((train_predictions['yhat'] - model_data['y']) ** 2))
            
            result = {
                'city': city,
                'model_type': 'Enhanced Prophet',
                'data_points': len(train_data),
                'date_range': f"{train_data['ds'].min().date()} 到 {train_data['ds'].max().date()}",
                'train_mae': round(train_mae, 2),
                'train_mape': round(train_mape, 2),
                'train_rmse': round(train_rmse, 2),
                'features_used': len(regressors),
                'holidays_count': len(self.holidays),
                'status': 'success'
            }
            
            logger.info(f"城市 {city} 模型训练完成 - MAE: {train_mae:.2f}, MAPE: {train_mape:.2f}%")
            return result
            
        except Exception as e:
            logger.error(f"城市 {city} 模型训练失败: {str(e)}")
            return {
                'city': city,
                'model_type': 'Enhanced Prophet',
                'status': 'failed',
                'error': str(e)
            }
    
    def predict(self, periods: int = 7, include_history: bool = False) -> pd.DataFrame:
        """生成预测
        
        Args:
            periods: 预测天数
            include_history: 是否包含历史数据
            
        Returns:
            预测结果DataFrame
        """
        if self.model is None:
            raise ValueError("模型尚未训练，请先调用train方法")
        
        # 创建未来数据框
        future = self.model.make_future_dataframe(periods=periods, include_history=include_history)
        
        # 为未来数据添加回归变量（使用历史平均值或合理假设）
        if not include_history:
            # 只预测未来，需要为回归变量设置值
            future['temperature'] = 0  # 标准化后的平均值
            future['humidity'] = 0     # 标准化后的平均值
            future['is_weekend'] = (future['ds'].dt.weekday >= 5).astype(int)
            future['promotion'] = 0    # 假设无促销
            future['is_month_end'] = (future['ds'].dt.day >= 28).astype(int)
        
        # 生成预测
        forecast = self.model.predict(future)
        
        # 确保预测值非负
        forecast['yhat'] = forecast['yhat'].clip(lower=0)
        forecast['yhat_lower'] = forecast['yhat_lower'].clip(lower=0)
        forecast['yhat_upper'] = forecast['yhat_upper'].clip(lower=0)
        
        return forecast
    
    def cross_validate_model(self, data: pd.DataFrame, city: str, 
                           initial: str = '365 days', 
                           period: str = '30 days', 
                           horizon: str = '7 days') -> Dict:
        """交叉验证模型
        
        Args:
            data: 验证数据
            city: 城市名称
            initial: 初始训练期
            period: 验证间隔
            horizon: 预测期
            
        Returns:
            验证结果字典
        """
        try:
            # 准备数据
            train_data = self.prepare_data(data, city)
            
            if len(train_data) < 400:  # 至少需要400天数据进行交叉验证
                logger.warning(f"城市 {city} 数据量不足进行交叉验证({len(train_data)}条)")
                return {'city': city, 'status': 'insufficient_data'}
            
            # 先训练模型
            self.train(data, city)
            
            # 准备交叉验证数据
            model_data = train_data[['ds', 'y']].copy()
            
            # 添加回归变量
            regressors = ['temperature', 'humidity', 'is_weekend', 'promotion', 'is_month_end']
            regressor_columns = ['temp_normalized', 'humidity_normalized', 'is_weekend', 'promotion_numeric', 'is_month_end']
            
            for regressor_name, column_name in zip(regressors, regressor_columns):
                if column_name in train_data.columns:
                    model_data[regressor_name] = train_data[column_name]
            
            # 执行交叉验证
            logger.info(f"开始交叉验证城市 {city} 的模型...")
            cv_results = cross_validation(
                self.model, 
                model_data, 
                initial=initial, 
                period=period, 
                horizon=horizon
            )
            
            # 计算性能指标
            performance = performance_metrics(cv_results)
            
            result = {
                'city': city,
                'cv_mae': round(performance['mae'].mean(), 2),
                'cv_mape': round(performance['mape'].mean() * 100, 2),
                'cv_rmse': round(performance['rmse'].mean(), 2),
                'cv_coverage': round(performance['coverage'].mean(), 3),
                'cv_folds': len(performance),
                'status': 'success'
            }
            
            logger.info(f"城市 {city} 交叉验证完成 - CV MAPE: {result['cv_mape']:.2f}%")
            return result
            
        except Exception as e:
            logger.error(f"城市 {city} 交叉验证失败: {str(e)}")
            return {
                'city': city,
                'status': 'failed',
                'error': str(e)
            }
    
    def get_feature_importance(self) -> Dict:
        """获取特征重要性（基于模型组件）
        
        Returns:
            特征重要性字典
        """
        if self.model is None:
            return {}
        
        # 获取模型组件
        components = ['trend', 'yearly', 'weekly', 'holidays']
        importance = {}
        
        # 获取最后一次预测的组件
        if hasattr(self.model, 'history'):
            last_prediction = self.model.predict(self.model.history.tail(1))
            
            for component in components:
                if component in last_prediction.columns:
                    importance[component] = abs(last_prediction[component].iloc[0])
        
        return importance
    
    def save_model(self, filepath: str):
        """保存模型
        
        Args:
            filepath: 保存路径
        """
        if self.model is None:
            raise ValueError("模型尚未训练")
        
        import pickle
        with open(filepath, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'city': self.city,
                'config': self.config,
                'holidays': self.holidays
            }, f)
        
        logger.info(f"模型已保存到: {filepath}")
    
    def load_model(self, filepath: str):
        """加载模型
        
        Args:
            filepath: 模型文件路径
        """
        import pickle
        with open(filepath, 'rb') as f:
            model_data = pickle.load(f)
        
        self.model = model_data['model']
        self.city = model_data['city']
        self.config = model_data['config']
        self.holidays = model_data['holidays']
        
        logger.info(f"模型已从 {filepath} 加载")


def main():
    """测试函数"""
    # 加载配置
    with open('../config.yaml', 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    # 加载增强数据
    data = pd.read_csv('../data/enhanced_sales_data.csv')
    
    # 创建模型
    model = EnhancedProphetModel(config)
    
    # 测试城市
    test_city = '长沙市'
    
    # 训练模型
    train_result = model.train(data, test_city)
    print(f"训练结果: {train_result}")
    
    # 生成预测
    if train_result['status'] == 'success':
        forecast = model.predict(periods=7)
        print(f"\n未来7天预测:")
        future_forecast = forecast.tail(7)[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]
        for _, row in future_forecast.iterrows():
            print(f"{row['ds'].date()}: {row['yhat']:.1f}kg ({row['yhat_lower']:.1f}-{row['yhat_upper']:.1f})")
        
        # 交叉验证
        cv_result = model.cross_validate_model(data, test_city)
        print(f"\n交叉验证结果: {cv_result}")


if __name__ == '__main__':
    main()