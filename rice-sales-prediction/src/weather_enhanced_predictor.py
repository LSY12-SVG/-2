"""天气增强预测器

整合天气数据和Prophet预测模型，为湖南省14个地级市提供
基于天气影响因素的销量预测
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple
from loguru import logger
import yaml
from pathlib import Path

from weather_service import WeatherService
from prophet_model import SalesProphetModel
from enhanced_prophet_model import EnhancedProphetModel


class WeatherEnhancedPredictor:
    """天气增强预测器类
    
    整合天气数据获取和Prophet预测模型，提供基于天气影响的销量预测
    """
    
    def __init__(self, config_path: str = None):
        """初始化天气增强预测器
        
        Args:
            config_path: 配置文件路径
        """
        # 加载配置
        if config_path is None:
            config_path = Path(__file__).parent.parent / 'config.yaml'
        
        with open(config_path, 'r', encoding='utf-8') as f:
            self.config = yaml.safe_load(f)
        
        # 初始化服务
        self.weather_service = WeatherService(self.config)
        self.prophet_model = SalesProphetModel(self.config)
        
        # 湖南省14个地级市列表
        self.cities = [
            '长沙市', '株洲市', '湘潭市', '衡阳市', '邵阳市', '岳阳市', '常德市',
            '张家界市', '益阳市', '郴州市', '永州市', '怀化市', '娄底市', '湘西州'
        ]
        
        # 存储天气数据和预测结果
        self.weather_data = {}
        self.weather_features = {}
        self.predictions = {}
        
        logger.info(f"天气增强预测器初始化完成，支持{len(self.cities)}个城市")
    
    def get_all_cities_weather(self, days: int = 7) -> Dict[str, pd.DataFrame]:
        """获取所有城市的天气数据
        
        Args:
            days: 预测天数
            
        Returns:
            城市天气数据字典
        """
        logger.info(f"开始获取{len(self.cities)}个城市未来{days}天的天气数据")
        
        weather_data = {}
        success_count = 0
        
        for i, city in enumerate(self.cities, 1):
            try:
                logger.info(f"[{i}/{len(self.cities)}] 获取{city}天气数据...")
                
                # 获取天气数据
                city_weather = self.weather_service.get_weather_data(city, days=days)
                
                if city_weather is not None and not city_weather.empty:
                    weather_data[city] = city_weather
                    success_count += 1
                    
                    # 提取天气特征
                    features = self.weather_service.extract_weather_features(city_weather)
                    self.weather_features[city] = features
                    
                    # 计算天气影响系数
                    impact_factor = self.weather_service.calculate_weather_impact(features)
                    self.weather_features[city]['impact_factor'] = impact_factor
                    
                    logger.info(f"{city}天气数据获取成功，影响系数: {impact_factor:.3f}")
                else:
                    logger.warning(f"{city}天气数据获取失败")
                    
                # 添加延迟避免API限制
                if i < len(self.cities):
                    import time
                    time.sleep(0.5)  # 500ms延迟
                    
            except Exception as e:
                logger.error(f"获取{city}天气数据时出错: {e}")
                continue
        
        self.weather_data = weather_data
        logger.info(f"天气数据获取完成，成功获取{success_count}/{len(self.cities)}个城市的数据")
        
        return weather_data
    
    def prepare_weather_regressors(self, city: str, forecast_days: int = 7) -> Dict[str, List[float]]:
        """为Prophet模型准备天气回归变量
        
        Args:
            city: 城市名称
            forecast_days: 预测天数
            
        Returns:
            天气回归变量字典
        """
        if city not in self.weather_data:
            logger.warning(f"{city}没有天气数据，使用默认值")
            return {
                'temperature_normalized': [0.0] * forecast_days,
                'humidity_normalized': [0.0] * forecast_days,
                'rainfall_impact': [1.0] * forecast_days,
                'weather_comfort': [0.7] * forecast_days
            }
        
        weather_df = self.weather_data[city]
        
        # 标准化温度 (基于15-30°C范围)
        temp_normalized = [(temp - 22.5) / 7.5 for temp in weather_df['temperature_avg'][:forecast_days]]
        
        # 标准化湿度 (基于30-90%范围)
        humidity_normalized = [(hum - 60) / 30 for hum in weather_df['humidity'][:forecast_days]]
        
        # 降雨影响 (降雨越多影响越大)
        rainfall_impact = [max(0.5, 1 - rain/20) for rain in weather_df['precipitation'][:forecast_days]]
        
        # 天气舒适度
        weather_comfort = []
        for i in range(min(forecast_days, len(weather_df))):
            row = weather_df.iloc[i]
            temp_comfort = max(0, 1 - abs(row['temperature_avg'] - 20) / 15)
            humidity_comfort = max(0, 1 - abs(row['humidity'] - 55) / 35)
            rain_comfort = max(0.3, 1 - row['precipitation'] / 15)
            comfort = (temp_comfort * 0.4 + humidity_comfort * 0.3 + rain_comfort * 0.3)
            weather_comfort.append(comfort)
        
        # 如果天气数据不足，用最后一个值填充
        while len(temp_normalized) < forecast_days:
            temp_normalized.append(temp_normalized[-1] if temp_normalized else 0.0)
            humidity_normalized.append(humidity_normalized[-1] if humidity_normalized else 0.0)
            rainfall_impact.append(rainfall_impact[-1] if rainfall_impact else 1.0)
            weather_comfort.append(weather_comfort[-1] if weather_comfort else 0.7)
        
        return {
            'temperature_normalized': temp_normalized[:forecast_days],
            'humidity_normalized': humidity_normalized[:forecast_days],
            'rainfall_impact': rainfall_impact[:forecast_days],
            'weather_comfort': weather_comfort[:forecast_days]
        }
    
    def predict_with_weather(self, sales_data: pd.DataFrame, forecast_days: int = 7) -> Dict[str, pd.DataFrame]:
        """使用天气数据进行销量预测
        
        Args:
            sales_data: 历史销量数据
            forecast_days: 预测天数
            
        Returns:
            各城市预测结果字典
        """
        logger.info(f"开始进行{len(self.cities)}个城市的天气增强销量预测")
        
        # 首先获取天气数据
        if not self.weather_data:
            self.get_all_cities_weather(forecast_days)
        
        predictions = {}
        success_count = 0
        
        for i, city in enumerate(self.cities, 1):
            try:
                logger.info(f"[{i}/{len(self.cities)}] 预测{city}销量...")
                
                # 筛选城市数据
                city_data = sales_data[sales_data['city'] == city].copy()
                
                if city_data.empty:
                    logger.warning(f"{city}没有历史销量数据，跳过预测")
                    continue
                
                # 准备Prophet数据格式
                # 检查列名，支持 'sales' 或 'sales_volume'
                sales_col = 'sales_volume' if 'sales_volume' in city_data.columns else 'sales'
                prophet_data = city_data[['date', sales_col]].copy()
                prophet_data.columns = ['ds', 'y']
                prophet_data['ds'] = pd.to_datetime(prophet_data['ds'])
                
                # 准备天气回归变量
                weather_regressors = self.prepare_weather_regressors(city, forecast_days)
                
                # 训练模型
                model = SalesProphetModel(self.config)
                model.create_model()
                
                # 为历史数据添加天气回归变量（使用平均值）
                for regressor_name in weather_regressors.keys():
                    if regressor_name == 'temperature_normalized':
                        prophet_data[regressor_name] = 0.0  # 历史数据使用标准化后的平均值
                    elif regressor_name == 'humidity_normalized':
                        prophet_data[regressor_name] = 0.0
                    elif regressor_name == 'rainfall_impact':
                        prophet_data[regressor_name] = 1.0
                    else:
                        prophet_data[regressor_name] = 0.7
                
                # 训练模型（包含回归变量）
                additional_regressors = {name: prophet_data[name] for name in weather_regressors.keys()}
                trained_model = model.train_model(prophet_data, city, additional_regressors=additional_regressors)
                
                # 进行预测
                weather_impact = self.weather_features.get(city, {}).get('impact_factor', 1.0)
                forecast = model.predict(city, forecast_days, 
                                       future_regressors=weather_regressors,
                                       weather_impact=weather_impact)
                
                # 添加天气信息到预测结果
                if city in self.weather_data:
                    weather_summary = self.weather_service.get_weather_summary(self.weather_data[city])
                    forecast['weather_summary'] = weather_summary
                    forecast['weather_impact_factor'] = weather_impact
                
                predictions[city] = forecast
                success_count += 1
                
                logger.info(f"{city}预测完成，平均预测销量: {forecast['yhat'].mean():.2f}kg")
                
            except Exception as e:
                logger.error(f"{city}预测失败: {e}")
                continue
        
        self.predictions = predictions
        logger.info(f"天气增强预测完成，成功预测{success_count}/{len(self.cities)}个城市")
        
        return predictions
    
    def generate_comprehensive_report(self) -> Dict[str, Any]:
        """生成综合预测报告
        
        Returns:
            综合报告字典
        """
        if not self.predictions:
            return {'error': '没有预测数据'}
        
        report = {
            'report_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'forecast_period': {
                'days': len(next(iter(self.predictions.values()))),
                'start_date': datetime.now().date() + timedelta(days=1),
                'end_date': datetime.now().date() + timedelta(days=7)
            },
            'cities_count': len(self.predictions),
            'weather_enhanced': True,
            'cities_summary': {},
            'total_forecast': {
                'total_sales': 0,
                'daily_average': 0,
                'weather_impact_range': [1.0, 1.0]
            }
        }
        
        total_sales = 0
        impact_factors = []
        
        for city, forecast in self.predictions.items():
            city_total = forecast['yhat'].sum()
            city_avg = forecast['yhat'].mean()
            weather_impact = forecast.get('weather_impact_factor', 1.0)
            # 确保weather_impact是标量值
            if hasattr(weather_impact, 'iloc'):
                weather_impact = weather_impact.iloc[0] if len(weather_impact) > 0 else 1.0
            elif hasattr(weather_impact, '__iter__') and not isinstance(weather_impact, str):
                weather_impact = weather_impact[0] if len(weather_impact) > 0 else 1.0
            
            weather_summary = forecast.get('weather_summary', '天气数据不可用')
            # 确保weather_summary是字符串
            if hasattr(weather_summary, 'iloc'):
                weather_summary = weather_summary.iloc[0] if len(weather_summary) > 0 else '天气数据不可用'
            elif hasattr(weather_summary, '__iter__') and not isinstance(weather_summary, str):
                weather_summary = weather_summary[0] if len(weather_summary) > 0 else '天气数据不可用'
            
            report['cities_summary'][city] = {
                'total_forecast_sales': round(city_total, 2),
                'daily_average_sales': round(city_avg, 2),
                'weather_impact_factor': round(weather_impact, 3),
                'weather_summary': weather_summary,
                'confidence_interval': {
                    'lower': round(forecast['yhat_lower'].sum(), 2),
                    'upper': round(forecast['yhat_upper'].sum(), 2)
                }
            }
            
            total_sales += city_total
            impact_factors.append(weather_impact)
        
        report['total_forecast']['total_sales'] = round(total_sales, 2)
        report['total_forecast']['daily_average'] = round(total_sales / 7, 2)
        if impact_factors:
            report['total_forecast']['weather_impact_range'] = [
                round(min(impact_factors), 3),
                round(max(impact_factors), 3)
            ]
        
        return report
    
    def save_predictions_to_csv(self, output_path: str = None) -> str:
        """保存预测结果到CSV文件
        
        Args:
            output_path: 输出文件路径
            
        Returns:
            保存的文件路径
        """
        if not self.predictions:
            raise ValueError("没有预测数据可保存")
        
        if output_path is None:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            output_path = f"weather_enhanced_predictions_{timestamp}.csv"
        
        # 合并所有城市的预测结果
        all_predictions = []
        
        for city, forecast in self.predictions.items():
            city_pred = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
            city_pred['city'] = city
            city_pred['weather_impact_factor'] = forecast.get('weather_impact_factor', 1.0)
            city_pred['weather_summary'] = forecast.get('weather_summary', '')
            all_predictions.append(city_pred)
        
        combined_df = pd.concat(all_predictions, ignore_index=True)
        
        # 重新排列列顺序
        columns_order = ['city', 'ds', 'yhat', 'yhat_lower', 'yhat_upper', 
                        'weather_impact_factor', 'weather_summary']
        combined_df = combined_df[columns_order]
        
        # 保存到CSV
        combined_df.to_csv(output_path, index=False, encoding='utf-8-sig')
        
        logger.info(f"预测结果已保存到: {output_path}")
        return output_path


def main():
    """主函数 - 演示天气增强预测功能"""
    try:
        # 创建预测器
        predictor = WeatherEnhancedPredictor()
        
        # 加载历史销量数据
        sales_data_path = Path(__file__).parent.parent / 'data' / 'enhanced_sales_data.csv'
        if not sales_data_path.exists():
            sales_data_path = Path(__file__).parent.parent / 'data' / 'sample_sales_data.csv'
        
        sales_data = pd.read_csv(sales_data_path)
        logger.info(f"加载销量数据: {len(sales_data)}条记录")
        
        # 进行天气增强预测
        predictions = predictor.predict_with_weather(sales_data, forecast_days=7)
        
        # 生成综合报告
        report = predictor.generate_comprehensive_report()
        
        # 打印报告摘要
        print("\n=== 天气增强销量预测报告 ===")
        print(f"预测时间: {report['report_time']}")
        print(f"预测城市数: {report['cities_count']}")
        print(f"预测总销量: {report['total_forecast']['total_sales']:.2f}kg")
        print(f"日均销量: {report['total_forecast']['daily_average']:.2f}kg")
        print(f"天气影响系数范围: {report['total_forecast']['weather_impact_range']}")
        
        print("\n=== 各城市预测摘要 ===")
        for city, summary in report['cities_summary'].items():
            print(f"{city}: {summary['total_forecast_sales']:.2f}kg (影响系数: {summary['weather_impact_factor']})")
            print(f"  天气: {summary['weather_summary']}")
        
        # 保存预测结果
        output_file = predictor.save_predictions_to_csv()
        print(f"\n预测结果已保存到: {output_file}")
        
    except Exception as e:
        logger.error(f"天气增强预测失败: {e}")
        raise


if __name__ == '__main__':
    main()