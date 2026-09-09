import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Optional, Any, Union, List
from loguru import logger
import time

# Type aliases for better type checking
from pandas import DataFrame
from numpy import ndarray
from numpy.random import RandomState
try:
    from .monitoring import record_weather_api
except ImportError:
    from src.monitoring import record_weather_api

try:
    from .circuit_breaker import hefeng_breaker
except ImportError:
    from src.circuit_breaker import hefeng_breaker

class WeatherService:
    """天气数据服务类
    
    负责获取天气数据并提取对销量预测有用的特征
    """
    
    # Type annotations for class attributes
    config: Dict[str, Any]
    weather_config: Dict[str, Any]
    api_key: str
    base_url: str
    timeout: int
    city_location_ids: Dict[str, str]
    weather_weights: Dict[str, float]
    
    def __init__(self, config: Dict[str, Any]):
        """初始化天气服务
        
        Args:
            config: 配置字典，包含天气API相关配置
        """
        self.config = config
        self.weather_config = config.get('weather', {})
        self.api_key = self.weather_config.get('api_key', 'YOUR_HEFENG_API_KEY')
        self.base_url = self.weather_config.get('base_url', 'https://me36x7tcn9.re.qweatherapi.com')
        self.timeout = self.weather_config.get('timeout', 10)
        
        # 湖南省各城市的LocationID映射（和风天气城市代码）
        self.city_location_ids = {
            '长沙市': '101250101',
            '株洲市': '101250301', 
            '湘潭市': '101250201',
            '衡阳市': '101250401',
            '邵阳市': '101250501',
            '岳阳市': '101250601',
            '常德市': '101250701',
            '张家界市': '101250801',
            '益阳市': '101250900',
            '郴州市': '101251001',
            '永州市': '101251101',
            '怀化市': '101251201',
            '娄底市': '101251301',
            '湘西州': '101251401'
        }
        
        # 天气对销量影响的权重配置
        self.weather_weights = {
            'temperature': 0.3,  # 温度影响权重
            'humidity': 0.2,     # 湿度影响权重
            'rainfall': 0.4,     # 降雨影响权重
            'pressure': 0.1      # 气压影响权重
        }
        
    def get_weather_data(self, city: str, lat: Optional[float] = None, lon: Optional[float] = None, days: int = 7) -> Optional[DataFrame]:
        """获取指定城市的天气数据
        
        Args:
            city: 城市名称
            lat: 纬度（可选，优先使用城市LocationID）
            lon: 经度（可选，优先使用城市LocationID）
            days: 预测天数
            
        Returns:
            天气数据DataFrame或None（严格模式：不使用任何模拟数据）
        """
        try:
            # 如果API密钥未配置，直接返回None并记录错误
            if self.api_key == 'YOUR_HEFENG_API_KEY' or not self.api_key:
                logger.error(f"和风天气API密钥未配置，无法获取{city}天气数据")
                return None
            
            # 获取城市LocationID
            location_id = self.city_location_ids.get(city)
            if not location_id and lat and lon:
                location_id = f"{lon},{lat}"  # 使用经纬度坐标
            elif not location_id:
                logger.error(f"未找到{city}的LocationID且未提供经纬度，无法获取天气数据")
                return None
            
            # 确定预报天数参数
            if days <= 3:
                forecast_days = '3d'
            elif days <= 7:
                forecast_days = '7d'
            elif days <= 10:
                forecast_days = '10d'
            elif days <= 15:
                forecast_days = '15d'
            else:
                forecast_days = '30d'
            
            # 熔断器：快速失败判定
            if not hefeng_breaker.allow_request():
                logger.warning(f"熔断器打开，快速失败：跳过{city}天气请求")
                try:
                    record_weather_api(city, status='error')
                except Exception:
                    pass
                return None

            # 获取天气预报数据（带重试与指数退避）
            forecast_url = f"{self.base_url}/v7/weather/{forecast_days}"
            forecast_params = {
                'location': location_id,
                'key': self.api_key,
                'lang': 'zh',
                'unit': 'm'  # 公制单位
            }
            retry_cfg: Dict[str, Any] = self.weather_config.get('retry', {})
            max_retries: int = int(retry_cfg.get('max_retries', 2))
            backoff_base: float = float(retry_cfg.get('backoff_base', 0.5))

            attempt = 0
            last_error: Optional[Exception] = None
            while attempt <= max_retries:
                _req_start = time.time()
                try:
                    forecast_response = requests.get(
                        forecast_url, params=forecast_params, timeout=self.timeout)
                    forecast_response.raise_for_status()
                    forecast_data: Dict[str, Any] = forecast_response.json()

                    # 检查API业务响应状态
                    if forecast_data.get('code') != '200':
                        last_error = RuntimeError(
                            f"HeFeng API code={forecast_data.get('code')}")
                        hefeng_breaker.on_failure()
                        record_weather_api(city, status='error', duration_seconds=time.time() - _req_start)
                    else:
                        # 处理天气数据
                        weather_df = self._process_hefeng_weather_data(city, forecast_data, days)
                        logger.info(f"成功获取{city}的和风天气数据")
                        hefeng_breaker.on_success()
                        record_weather_api(city, status='success', duration_seconds=time.time() - _req_start)
                        return weather_df
                except requests.exceptions.RequestException as e:
                    last_error = e
                    logger.warning(f"请求{city}天气数据异常: {e}")
                    hefeng_breaker.on_failure()
                    try:
                        record_weather_api(city, status='error', duration_seconds=time.time() - _req_start)
                    except Exception:
                        pass
                except Exception as e:
                    last_error = e
                    logger.error(f"处理{city}天气数据时出错: {e}")
                    hefeng_breaker.on_failure()
                    try:
                        record_weather_api(city, status='error', duration_seconds=time.time() - _req_start)
                    except Exception:
                        pass

                # 重试控制
                attempt += 1
                if attempt <= max_retries:
                    sleep_s: float = backoff_base * (2 ** (attempt - 1))
                    logger.warning(f"{city}天气请求失败，准备第{attempt}次重试，等待{sleep_s:.2f}s")
                    time.sleep(sleep_s)
                else:
                    break

            logger.error(f"获取{city}天气数据失败，超过重试次数: {last_error}")
            return None
            
        except Exception:
            # 异常已在重试循环中处理，这里兜底不再重复记录
            return None
    
    def _process_hefeng_weather_data(self, city: str, forecast_data: Dict[str, Any], days: int) -> DataFrame:
        """处理和风天气API返回的天气数据
        
        Args:
            city: 城市名称
            forecast_data: 和风天气预报数据
            days: 预测天数
            
        Returns:
            处理后的天气数据DataFrame
        """
        weather_records = []
        
        # 处理预报天气数据
        daily_forecasts: List[Dict[str, Any]] = forecast_data.get('daily', [])
        
        for i, daily_item in enumerate(daily_forecasts[:days]):
            try:
                # 解析日期
                forecast_date = datetime.strptime(daily_item['fxDate'], '%Y-%m-%d').date()
                
                # 计算平均温度
                temp_max = float(daily_item.get('tempMax', 20))
                temp_min = float(daily_item.get('tempMin', 10))
                avg_temperature = (temp_max + temp_min) / 2
                
                # 处理风速（和风天气返回的是km/h，转换为m/s）
                wind_speed_day = float(daily_item.get('windSpeedDay', 0)) / 3.6
                wind_speed_night = float(daily_item.get('windSpeedNight', 0)) / 3.6
                avg_wind_speed = (wind_speed_day + wind_speed_night) / 2
                
                # 处理降水量
                precip = float(daily_item.get('precip', 0))
                
                # 处理其他数据
                humidity = float(daily_item.get('humidity', 60))
                pressure = float(daily_item.get('pressure', 1013))
                visibility = float(daily_item.get('vis', 10))
                cloud = float(daily_item.get('cloud', 50))
                uv_index = float(daily_item.get('uvIndex', 3))
                
                weather_record = {
                    'city': city,
                    'date': forecast_date,
                    'temperature_avg': round(avg_temperature, 1),
                    'temperature_max': temp_max,
                    'temperature_min': temp_min,
                    'humidity': humidity,
                    'pressure': pressure,
                    'wind_speed': round(avg_wind_speed, 1),
                    'wind_dir_day': daily_item.get('windDirDay', ''),
                    'wind_dir_night': daily_item.get('windDirNight', ''),
                    'clouds': cloud,
                    'visibility': visibility,
                    'precipitation': precip,
                    'rain_daily': precip,
                    'snow_daily': 0,  # 和风天气降水量包含雨雪，这里简化处理
                    'pop': 0,  # 和风天气没有直接的降水概率，根据降水量估算
                    'uv_index': uv_index,
                    'text_day': daily_item.get('textDay', ''),
                    'text_night': daily_item.get('textNight', ''),
                    'sunrise': daily_item.get('sunrise', '06:00'),
                    'sunset': daily_item.get('sunset', '18:00'),
                    'moonrise': daily_item.get('moonrise', ''),
                    'moonset': daily_item.get('moonset', ''),
                    'moon_phase': daily_item.get('moonPhase', '')
                }
                
                # 根据降水量估算降水概率
                if precip > 10:
                    weather_record['pop'] = 0.8
                elif precip > 5:
                    weather_record['pop'] = 0.6
                elif precip > 1:
                    weather_record['pop'] = 0.4
                elif precip > 0.1:
                    weather_record['pop'] = 0.2
                else:
                    weather_record['pop'] = 0
                
                weather_records.append(weather_record)
                
            except (ValueError, KeyError) as e:
                logger.warning(f"处理第{i+1}天天气数据时出错: {e}，跳过该天数据")
                continue
        
        return DataFrame(weather_records)
    
    def generate_mock_weather_data(self, city: str, days: int = 7) -> DataFrame:
        """生成模拟天气数据
        
        Args:
            city: 城市名称
            days: 天数
            
        Returns:
            模拟天气数据DataFrame
        """
        np.random.seed(hash(city) % 2**32)  # 基于城市名称设置随机种子，确保一致性
        
        weather_records = []
        base_date = datetime.now().date()
        
        # 根据城市设置基础天气参数（模拟不同地区的气候特点）
        city_climate = self._get_city_climate_base(city)
        
        for i in range(days):
            date = base_date + timedelta(days=i)
            
            # 生成带有季节性变化的天气数据
            day_of_year = date.timetuple().tm_yday
            seasonal_factor: float = np.sin(2 * np.pi * day_of_year / 365)
            
            # 温度：基础温度 + 季节性变化 + 随机波动
            temperature: float = (city_climate['base_temp'] + 
                         seasonal_factor * city_climate['temp_range'] + 
                         np.random.normal(0, 3))
            
            # 湿度：基础湿度 + 随机变化
            humidity: float = np.clip(city_climate['base_humidity'] + np.random.normal(0, 15), 20, 95)
            
            # 气压：基础气压 + 随机变化
            pressure: float = city_climate['base_pressure'] + np.random.normal(0, 10)
            
            # 风速
            wind_speed: float = np.random.exponential(city_climate['avg_wind'])
            
            # 云量
            clouds: float = np.random.uniform(0, 100)
            
            # 能见度
            visibility: float = np.random.uniform(5, 15)
            
            # 降雨量（基于湿度和云量）
            rain_probability: float = (humidity / 100) * (clouds / 100) * 0.3
            rain_daily: float = np.random.exponential(5) if np.random.random() < rain_probability else 0
            
            # 降雪量（冬季且温度低时）
            snow_daily: float = 0
            if temperature < 2 and 11 <= date.month <= 2:  # 冬季
                snow_daily = np.random.exponential(2) if np.random.random() < 0.1 else 0
            
            # 降水概率
            pop: float = rain_probability + (0.1 if snow_daily > 0 else 0)
            
            weather_record = {
                'city': city,
                'date': date,
                'temperature_avg': round(temperature, 1),
                'temperature_max': round(temperature + np.random.uniform(2, 5), 1),
                'temperature_min': round(temperature - np.random.uniform(2, 5), 1),
                'humidity': round(humidity),
                'pressure': round(pressure),
                'wind_speed': round(wind_speed, 1),
                'wind_dir_day': np.random.choice(['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']),
                'wind_dir_night': np.random.choice(['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW']),
                'clouds': round(clouds),
                'visibility': round(visibility, 1),
                'precipitation': round(rain_daily, 6),
                'rain_daily': round(rain_daily, 6),
                'snow_daily': round(snow_daily, 6),
                'pop': round(pop, 6),
                'uv_index': np.random.randint(1, 8)
            }
            weather_records.append(weather_record)
        
        return DataFrame(weather_records)
    
    def _get_city_climate_base(self, city: str) -> Dict[str, float]:
        """获取城市的基础气候参数
        
        Args:
            city: 城市名称
            
        Returns:
            城市气候基础参数字典
        """
        # 湖南省各城市的大致气候特点
        climate_data = {
            '长沙市': {'base_temp': 18, 'temp_range': 12, 'base_humidity': 70, 'base_pressure': 1013, 'avg_wind': 2.5},
            '株洲市': {'base_temp': 18, 'temp_range': 12, 'base_humidity': 72, 'base_pressure': 1012, 'avg_wind': 2.3},
            '湘潭市': {'base_temp': 17, 'temp_range': 12, 'base_humidity': 71, 'base_pressure': 1013, 'avg_wind': 2.4},
            '衡阳市': {'base_temp': 19, 'temp_range': 11, 'base_humidity': 73, 'base_pressure': 1011, 'avg_wind': 2.2},
            '邵阳市': {'base_temp': 17, 'temp_range': 13, 'base_humidity': 69, 'base_pressure': 1014, 'avg_wind': 2.6},
            '岳阳市': {'base_temp': 17, 'temp_range': 13, 'base_humidity': 75, 'base_pressure': 1012, 'avg_wind': 2.8},
            '常德市': {'base_temp': 17, 'temp_range': 12, 'base_humidity': 74, 'base_pressure': 1013, 'avg_wind': 2.4},
            '张家界市': {'base_temp': 16, 'temp_range': 14, 'base_humidity': 68, 'base_pressure': 1015, 'avg_wind': 2.7},
            '益阳市': {'base_temp': 17, 'temp_range': 12, 'base_humidity': 73, 'base_pressure': 1012, 'avg_wind': 2.3},
            '郴州市': {'base_temp': 19, 'temp_range': 11, 'base_humidity': 72, 'base_pressure': 1011, 'avg_wind': 2.1},
            '永州市': {'base_temp': 19, 'temp_range': 11, 'base_humidity': 71, 'base_pressure': 1012, 'avg_wind': 2.2},
            '怀化市': {'base_temp': 17, 'temp_range': 13, 'base_humidity': 70, 'base_pressure': 1014, 'avg_wind': 2.5},
            '娄底市': {'base_temp': 17, 'temp_range': 12, 'base_humidity': 69, 'base_pressure': 1013, 'avg_wind': 2.4},
            '湘西州': {'base_temp': 16, 'temp_range': 14, 'base_humidity': 67, 'base_pressure': 1015, 'avg_wind': 2.8}
        }
        
        return climate_data.get(city, {
            'base_temp': 17, 'temp_range': 12, 'base_humidity': 70, 
            'base_pressure': 1013, 'avg_wind': 2.5
        })
    
    def extract_weather_features(self, weather_data: DataFrame) -> Dict[str, float]:
        """从天气数据中提取对销量预测有用的特征
        
        Args:
            weather_data: 天气数据DataFrame
            
        Returns:
            天气特征字典
        """
        if weather_data is None or weather_data.empty:
            return {}
        
        try:
            features = {}
            
            # 基础统计特征
            features['avg_temperature'] = weather_data['temperature_avg'].mean()  # type: ignore
            features['min_temperature'] = weather_data['temperature_avg'].min()  # type: ignore
            features['max_temperature'] = weather_data['temperature_avg'].max()  # type: ignore
            features['temp_variance'] = weather_data['temperature_avg'].var()  # type: ignore
            
            features['avg_humidity'] = weather_data['humidity'].mean()  # type: ignore
            features['max_humidity'] = weather_data['humidity'].max()  # type: ignore
            
            features['avg_pressure'] = weather_data['pressure'].mean()  # type: ignore
            features['pressure_change'] = weather_data['pressure'].max() - weather_data['pressure'].min()  # type: ignore
            
            # 降水相关特征
            features['total_rainfall'] = weather_data['precipitation'].sum()  # type: ignore
            features['rainy_days'] = (weather_data['precipitation'] > 0).sum()  # type: ignore
            features['max_daily_rain'] = weather_data['precipitation'].max()  # type: ignore
            features['avg_rain_probability'] = weather_data['pop'].mean()  # type: ignore
            
            # 其他天气特征
            features['avg_wind_speed'] = weather_data['wind_speed'].mean()  # type: ignore
            features['avg_clouds'] = weather_data['clouds'].mean()  # type: ignore
            features['avg_visibility'] = weather_data['visibility'].mean()  # type: ignore
            
            # 极端天气天数
            features['hot_days'] = (weather_data['temperature_avg'] > 30).sum()  # type: ignore
            features['cold_days'] = (weather_data['temperature_avg'] < 5).sum()  # type: ignore
            features['high_humidity_days'] = (weather_data['humidity'] > 80).sum()  # type: ignore
            features['heavy_rain_days'] = (weather_data['precipitation'] > 10).sum()  # type: ignore
            
            # 舒适度指数（影响外出购物意愿）
            comfort_scores = []
            for _, row in weather_data.iterrows():
                # 温度舒适度 (15-25°C最舒适)
                temp_comfort = 1 - abs(row['temperature_avg'] - 20) / 20
                temp_comfort = max(0, temp_comfort)
                
                # 湿度舒适度 (40-70%最舒适)
                humidity_comfort = 1 - abs(row['humidity'] - 55) / 55
                humidity_comfort = max(0, humidity_comfort)
                
                # 降雨影响 (无雨最好)
                rain_comfort = 1 - min(row['precipitation'] / 20, 1)
                
                # 综合舒适度
                comfort = (temp_comfort * 0.4 + humidity_comfort * 0.3 + rain_comfort * 0.3)
                comfort_scores.append(comfort)
            
            features['avg_comfort_index'] = np.mean(comfort_scores)
            features['comfortable_days'] = sum(1 for score in comfort_scores if score > 0.7)
            
            return features
            
        except Exception as e:
            logger.error(f"提取天气特征时出错: {e}")
            return {}
    
    def calculate_weather_impact(self, weather_features: Dict[str, float]) -> float:
        """计算天气对销量的影响系数
        
        Args:
            weather_features: 天气特征字典
            
        Returns:
            天气影响系数 (0.5-1.5之间，1.0表示无影响)
        """
        if not weather_features:
            return 1.0  # 无天气数据时返回中性影响
        
        try:
            impact_factors = []
            
            # 温度影响
            avg_temp = weather_features.get('avg_temperature', 20)
            if 15 <= avg_temp <= 25:  # 适宜温度促进销量
                temp_impact = 1.1
            elif avg_temp < 5 or avg_temp > 35:  # 极端温度抑制销量
                temp_impact = 0.8
            else:
                temp_impact = 1.0
            impact_factors.append(temp_impact * self.weather_weights['temperature'])
            
            # 降雨影响
            total_rain = weather_features.get('total_rainfall', 0)
            rainy_days = weather_features.get('rainy_days', 0)
            if rainy_days > 3:  # 多雨天气抑制外出购物
                rain_impact = 0.85
            elif total_rain > 50:  # 大雨影响物流
                rain_impact = 0.9
            else:
                rain_impact = 1.0
            impact_factors.append(rain_impact * self.weather_weights['rainfall'])
            
            # 湿度影响
            avg_humidity = weather_features.get('avg_humidity', 60)
            if avg_humidity > 85:  # 高湿度影响食品保存，可能增加购买
                humidity_impact = 1.05
            elif avg_humidity < 30:  # 低湿度
                humidity_impact = 0.98
            else:
                humidity_impact = 1.0
            impact_factors.append(humidity_impact * self.weather_weights['humidity'])
            
            # 气压影响（气压变化影响人的情绪和购买欲）
            pressure_change = weather_features.get('pressure_change', 0)
            if pressure_change > 20:  # 气压变化大
                pressure_impact = 0.95
            else:
                pressure_impact = 1.0
            impact_factors.append(pressure_impact * self.weather_weights['pressure'])
            
            # 舒适度影响
            comfort_index = weather_features.get('avg_comfort_index', 0.7)
            comfort_impact = 0.8 + comfort_index * 0.4  # 0.8-1.2之间
            
            # 极端天气影响
            extreme_weather_penalty = 1.0
            hot_days = weather_features.get('hot_days', 0)
            cold_days = weather_features.get('cold_days', 0)
            heavy_rain_days = weather_features.get('heavy_rain_days', 0)
            
            if hot_days > 2 or cold_days > 2 or heavy_rain_days > 1:
                extreme_weather_penalty = 0.9
            
            # 综合影响系数
            base_impact = sum(impact_factors) / sum(self.weather_weights.values())
            final_impact = base_impact * comfort_impact * extreme_weather_penalty
            
            # 限制在合理范围内
            final_impact = np.clip(final_impact, 0.5, 1.5)
            
            logger.info(f"天气影响系数: {final_impact:.3f}")
            return final_impact
            
        except Exception as e:
            logger.error(f"计算天气影响时出错: {e}")
            return 1.0
    
    def get_weather_summary(self, weather_data: DataFrame) -> str:
        """生成天气摘要报告
        
        Args:
            weather_data: 天气数据DataFrame
            
        Returns:
            天气摘要字符串
        """
        if weather_data is None or weather_data.empty:
            return "天气数据不可用"
        
        try:
            city = weather_data['city'].iloc[0]
            avg_temp = weather_data['temperature_avg'].mean()
            total_rain = weather_data['precipitation'].sum()
            rainy_days = (weather_data['precipitation'] > 0).sum()
            avg_humidity = weather_data['humidity'].mean()
            
            summary = f"{city}: 平均气温{avg_temp:.1f}°C"
            
            if rainy_days > 0:
                summary += f", {rainy_days}天有雨(总降雨量{total_rain:.1f}mm)"
            else:
                summary += ", 无降雨"
            
            summary += f", 平均湿度{avg_humidity:.0f}%"
            
            # 添加天气趋势描述
            if avg_temp > 25:
                summary += ", 天气较热"
            elif avg_temp < 10:
                summary += ", 天气较冷"
            else:
                summary += ", 天气适宜"
            
            if rainy_days > 3:
                summary += ", 多雨天气可能影响外出购物"
            elif total_rain > 30:
                summary += ", 降雨较多可能影响物流配送"
            
            return summary
            
        except Exception as e:
            logger.error(f"生成天气摘要时出错: {e}")
            return "天气数据处理异常"