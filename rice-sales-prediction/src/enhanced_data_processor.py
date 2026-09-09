"""大米销量预测与调配优化系统 - 增强数据处理模块
集成天气数据和其他外部因素的数据处理
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
from loguru import logger
import yaml
from pathlib import Path
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import SelectKBest, f_regression
import warnings
warnings.filterwarnings('ignore')
class EnhancedDataProcessor:
    """增强的数据处理器类"""
    def __init__(self, config_path: str):
        """初始化增强数据处理器
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.config = self._load_config()
        self.scaler = StandardScaler()
        self.label_encoders = {}
        logger.info("增强数据处理器初始化完成")
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            logger.info(f"配置文件加载成功: {self.config_path}")
            return config
        except Exception as e:
            logger.error(f"配置文件加载失败: {e}")
            return {}
    def create_enhanced_sales_data(self, days: int = 730) -> pd.DataFrame:
        """创建增强的销售数据，包含多维度特征
        
        Args:
            days: 生成数据的天数，默认730天(2年)
            
        Returns:
            增强的销售数据DataFrame
        """
        logger.info(f"创建 {days} 天的增强销售数据")
        # 设置随机种子以确保结果一致性
        np.random.seed(42)
        # 获取城市列表
        cities = self.config.get('cities', [
            {'name': '长沙市', 'tier': 1, 'population': 1000},
            {'name': '株洲市', 'tier': 2, 'population': 400},
            {'name': '湘潭市', 'tier': 2, 'population': 300},
            {'name': '衡阳市', 'tier': 2, 'population': 350},
            {'name': '邵阳市', 'tier': 3, 'population': 250}
        ])
        # 生成日期范围
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days-1)
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        # 生成宏观经济数据
        macro_data = self._generate_macro_economic_data(date_range)
        # 生成销售数据
        data = []
        for city_idx, city_info in enumerate(cities):
            city_name = city_info['name']
            city_tier = city_info.get('tier', 2)
            population = city_info.get('population', 300)
            # 为每个城市设置不同但一致的随机种子
            np.random.seed(42 + city_idx)
            # 基础销量根据城市等级调整
            base_sales = {
                1: np.random.normal(500, 80),   # 一线城市
                2: np.random.normal(350, 60),   # 二线城市
                3: np.random.normal(200, 40)    # 三线城市
            }.get(city_tier, 300)
            for i, date in enumerate(date_range):
                # 获取当日宏观经济数据
                daily_macro = macro_data[macro_data['date'] == date].iloc[0]
                # 生成促销活动数据
                promotion_data = self._generate_promotion_data(date, city_name)
                # 生成竞品数据
                competitor_data = self._generate_competitor_data(date, city_name)
                # 生成供应链数据
                supply_chain_data = self._generate_supply_chain_data(date, city_name)
                # 计算各种影响因子
                weekday_factor = 1.3 if date.weekday() >= 5 else 1.0
                seasonal_factor = 1 + 0.15 * np.sin(2 * np.pi * date.timetuple().tm_yday / 365)
                # 促销影响
                promotion_factor = 1 + promotion_data['discount_rate'] * 0.5
                # 竞品影响
                competitor_factor = 1 - (competitor_data['competitor_price_advantage'] * 0.2)
                # 宏观经济影响
                cpi_factor = 1 + (daily_macro['cpi_index'] - 100) * 0.01
                income_factor = 1 + (daily_macro['income_index'] - 100) * 0.005
                # 供应链影响
                supply_factor = 1 + (supply_chain_data['delivery_efficiency'] - 0.8) * 0.3
                # 随机噪声
                noise_factor = np.random.normal(1, 0.1)
                # 计算最终销量
                daily_sales = (base_sales * weekday_factor * seasonal_factor * 
                             promotion_factor * competitor_factor * cpi_factor * 
                             income_factor * supply_factor * noise_factor)
                daily_sales = max(0, daily_sales)
                # 构建完整记录
                record = {
                    'date': date,
                    'city': city_name,
                    'city_tier': city_tier,
                    'population': population,
                    'sales_volume': round(daily_sales, 2),
                    'product': '正大5kg大米',
                    'base_price': 28.5,
                    # 促销特征
                    'has_promotion': promotion_data['has_promotion'],
                    'promotion_type': promotion_data['promotion_type'],
                    'discount_rate': promotion_data['discount_rate'],
                    'promotion_duration': promotion_data['duration'],
                    # 竞品特征
                    'competitor_count': competitor_data['competitor_count'],
                    'avg_competitor_price': competitor_data['avg_competitor_price'],
                    'competitor_price_advantage': competitor_data['competitor_price_advantage'],
                    'market_share': competitor_data['market_share'],
                    # 宏观经济特征
                    'cpi_index': daily_macro['cpi_index'],
                    'income_index': daily_macro['income_index'],
                    'unemployment_rate': daily_macro['unemployment_rate'],
                    # 供应链特征
                    'inventory_turnover': supply_chain_data['inventory_turnover'],
                    'delivery_efficiency': supply_chain_data['delivery_efficiency'],
                    'supply_stability': supply_chain_data['supply_stability'],
                    # 时间特征
                    'is_weekend': 1 if date.weekday() >= 5 else 0,
                    'is_holiday': self._is_holiday(date),
                    'month': date.month,
                    'quarter': (date.month - 1) // 3 + 1,
                    'day_of_year': date.timetuple().tm_yday
                }
                data.append(record)
        df = pd.DataFrame(data)
        logger.info(f"成功创建增强销售数据，共 {len(df)} 条记录，包含 {len(df.columns)} 个特征")
        return df
    def _generate_macro_economic_data(self, date_range: pd.DatetimeIndex) -> pd.DataFrame:
        """生成宏观经济数据"""
        macro_data = []
        for date in date_range:
            # 模拟CPI指数（基准100，有季节性波动）
            cpi_base = 102 + 2 * np.sin(2 * np.pi * date.timetuple().tm_yday / 365)
            cpi_noise = np.random.normal(0, 0.5)
            cpi_index = cpi_base + cpi_noise
            # 模拟收入指数
            income_base = 105 + 3 * np.sin(2 * np.pi * date.timetuple().tm_yday / 365 + np.pi/4)
            income_noise = np.random.normal(0, 1)
            income_index = income_base + income_noise
            # 模拟失业率
            unemployment_base = 4.5 - 0.5 * np.sin(2 * np.pi * date.timetuple().tm_yday / 365)
            unemployment_noise = np.random.normal(0, 0.2)
            unemployment_rate = max(2, unemployment_base + unemployment_noise)
            macro_data.append({
                'date': date,
                'cpi_index': round(cpi_index, 2),
                'income_index': round(income_index, 2),
                'unemployment_rate': round(unemployment_rate, 2)
            })
        return pd.DataFrame(macro_data)
    def _generate_promotion_data(self, date: pd.Timestamp, city: str) -> Dict:
        """生成促销活动数据"""
        # 促销概率（周末和节假日更高）
        base_prob = 0.15
        if date.weekday() >= 5:  # 周末
            base_prob = 0.25
        if self._is_holiday(date):  # 节假日
            base_prob = 0.4
        has_promotion = np.random.random() < base_prob
        if has_promotion:
            promotion_types = ['折扣', '买赠', '满减', '积分']
            promotion_type = np.random.choice(promotion_types)
            # 不同促销类型的折扣率
            discount_rates = {
                '折扣': np.random.uniform(0.1, 0.3),
                '买赠': np.random.uniform(0.15, 0.25),
                '满减': np.random.uniform(0.05, 0.15),
                '积分': np.random.uniform(0.02, 0.08)
            }
            discount_rate = discount_rates[promotion_type]
            duration = np.random.randint(1, 8)  # 促销持续天数
        else:
            promotion_type = '无'
            discount_rate = 0.0
            duration = 0
        return {
            'has_promotion': 1 if has_promotion else 0,
            'promotion_type': promotion_type,
            'discount_rate': round(discount_rate, 3),
            'duration': duration
        }
    def _generate_competitor_data(self, date: pd.Timestamp, city: str) -> Dict:
        """生成竞品数据"""
        # 竞品数量（城市规模影响）
        competitor_count = np.random.randint(2, 8)
        # 竞品平均价格
        base_competitor_price = 28.5
        price_variation = np.random.normal(0, 2)
        avg_competitor_price = base_competitor_price + price_variation
        # 价格优势（正值表示我们更便宜）
        competitor_price_advantage = (avg_competitor_price - 28.5) / 28.5
        # 市场份额
        market_share = np.random.uniform(0.15, 0.35)
        return {
            'competitor_count': competitor_count,
            'avg_competitor_price': round(avg_competitor_price, 2),
            'competitor_price_advantage': round(competitor_price_advantage, 3),
            'market_share': round(market_share, 3)
        }
    def _generate_supply_chain_data(self, date: pd.Timestamp, city: str) -> Dict:
        """生成供应链数据"""
        # 库存周转率
        inventory_turnover = np.random.uniform(8, 15)
        # 配送效率
        delivery_efficiency = np.random.uniform(0.75, 0.95)
        # 供应稳定性
        supply_stability = np.random.uniform(0.8, 0.98)
        return {
            'inventory_turnover': round(inventory_turnover, 2),
            'delivery_efficiency': round(delivery_efficiency, 3),
            'supply_stability': round(supply_stability, 3)
        }
    def _is_holiday(self, date: pd.Timestamp) -> int:
        """判断是否为节假日"""
        # 简化的节假日判断
        holidays = [
            (1, 1), (2, 10), (2, 11), (2, 12), (2, 13), (2, 14), (2, 15), (2, 16), (2, 17),
            (4, 4), (4, 5), (4, 6), (5, 1), (5, 2), (5, 3), (6, 10),
            (9, 15), (9, 16), (9, 17), (10, 1), (10, 2), (10, 3), (10, 4), (10, 5), (10, 6), (10, 7)
        ]
        return 1 if (date.month, date.day) in holidays else 0
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """特征工程
        
        Args:
            df: 原始数据DataFrame
            
        Returns:
            特征工程后的DataFrame
        """
        logger.info("开始特征工程")
        df_engineered = df.copy()
        # 滞后特征
        for city in df_engineered['city'].unique():
            city_mask = df_engineered['city'] == city
            city_data = df_engineered[city_mask].sort_values('date')
            # 1-7天滞后销量
            for lag in range(1, 8):
                df_engineered.loc[city_mask, f'sales_lag_{lag}'] = city_data['sales_volume'].shift(lag)
            # 移动平均特征
            for window in [3, 7, 14, 30]:
                df_engineered.loc[city_mask, f'sales_ma_{window}'] = city_data['sales_volume'].rolling(window=window).mean()
                df_engineered.loc[city_mask, f'sales_std_{window}'] = city_data['sales_volume'].rolling(window=window).std()
        # 价格弹性特征
        df_engineered['price_elasticity'] = (df_engineered['avg_competitor_price'] - df_engineered['base_price']) / df_engineered['base_price']
        # 促销效果特征
        df_engineered['promotion_intensity'] = df_engineered['discount_rate'] * df_engineered['promotion_duration']
        # 竞争强度特征
        df_engineered['competition_intensity'] = df_engineered['competitor_count'] * (1 - df_engineered['market_share'])
        # 供应链综合指标
        df_engineered['supply_chain_score'] = (df_engineered['delivery_efficiency'] + 
                                             df_engineered['supply_stability']) / 2
        # 宏观经济综合指标
        df_engineered['economic_health'] = (df_engineered['income_index'] / df_engineered['cpi_index']) * (1 - df_engineered['unemployment_rate'] / 100)
        logger.info(f"特征工程完成，新增 {len(df_engineered.columns) - len(df.columns)} 个特征")
        return df_engineered
    def validate_enhanced_data_quality(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """增强的数据质量验证
        
        Args:
            df: 数据DataFrame
            
        Returns:
            数据质量问题字典
        """
        issues = {'errors': [], 'warnings': [], 'info': []}
        if df.empty:
            issues['errors'].append('数据为空')
            return issues
        # 基础数据完整性检查
        required_columns = ['date', 'city', 'sales_volume']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            issues['errors'].append(f'缺少必要列: {missing_columns}')
        # 数据类型检查
        if 'sales_volume' in df.columns:
            if not pd.api.types.is_numeric_dtype(df['sales_volume']):
                issues['errors'].append('销量数据类型不正确')
            # 异常值检查
            Q1 = df['sales_volume'].quantile(0.25)
            Q3 = df['sales_volume'].quantile(0.75)
            IQR = Q3 - Q1
            outliers = df[(df['sales_volume'] < Q1 - 1.5 * IQR) | (df['sales_volume'] > Q3 + 1.5 * IQR)]
            if len(outliers) > 0:
                issues['warnings'].append(f'发现 {len(outliers)} 个销量异常值')
        # 特征质量检查
        feature_columns = ['cpi_index', 'income_index', 'market_share', 'delivery_efficiency']
        for col in feature_columns:
            if col in df.columns:
                if df[col].isnull().sum() > len(df) * 0.1:
                    issues['warnings'].append(f'特征 {col} 缺失值过多 ({df[col].isnull().sum()}/{len(df)})')
        # 数据分布检查
        for city in df['city'].unique():
            city_data = df[df['city'] == city]
            if len(city_data) < 30:
                issues['warnings'].append(f'城市 {city} 数据量不足 ({len(city_data)} 条)')
        # 时间序列连续性检查
        if 'date' in df.columns:
            date_gaps = df.groupby('city')['date'].apply(lambda x: x.sort_values().diff().dt.days.max())
            max_gap = date_gaps.max()
            if max_gap > 7:
                issues['warnings'].append(f'存在超过7天的数据缺口，最大缺口: {max_gap} 天')
        issues['info'].append(f'数据质量检查完成: {len(df)} 条记录, {len(df.columns)} 个特征')
        return issues
    def prepare_prophet_data_enhanced(self, df: pd.DataFrame, city: str = None, 
                                    include_regressors: bool = True) -> Tuple[pd.DataFrame, List[str]]:
        """为Prophet模型准备增强数据
        
        Args:
            df: 增强的销售数据DataFrame
            city: 城市名称
            include_regressors: 是否包含额外回归变量
            
        Returns:
            Prophet格式的数据和回归变量列表
        """
        # 筛选城市数据
        if city:
            city_data = df[df['city'] == city].copy()
        else:
            city_data = df.copy()
        if city_data.empty:
            return pd.DataFrame(), []
        # 按日期聚合
        agg_dict = {'sales': 'sum'}
        # 添加回归变量
        regressor_columns = []
        if include_regressors:
            regressor_columns = [
                'has_promotion', 'discount_rate', 'competitor_count', 'avg_competitor_price',
                'cpi_index', 'income_index', 'inventory_turnover', 'delivery_efficiency',
                'is_weekend', 'is_holiday'
            ]
            for col in regressor_columns:
                if col in city_data.columns:
                    agg_dict[col] = 'mean'
        prophet_data = city_data.groupby('date').agg(agg_dict).reset_index()
        prophet_data = prophet_data.rename(columns={'date': 'ds', 'sales': 'y'})
        # 确保日期列为datetime类型
        prophet_data['ds'] = pd.to_datetime(prophet_data['ds'])
        # 填充缺失日期
        prophet_data = self._fill_missing_dates_enhanced(prophet_data, regressor_columns)
        logger.info(f"为城市 {city} 准备了增强Prophet数据: {len(prophet_data)} 天, {len(regressor_columns)} 个回归变量")
        return prophet_data, regressor_columns
    def _fill_missing_dates_enhanced(self, df: pd.DataFrame, regressor_columns: List[str]) -> pd.DataFrame:
        """填充缺失日期（增强版）"""
        if df.empty:
            return df
        # 创建完整日期范围
        start_date = pd.to_datetime(df['ds'].min())
        end_date = pd.to_datetime(df['ds'].max())
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        full_df = pd.DataFrame({'ds': date_range})
        # 确保df中的ds列也是datetime类型
        df = df.copy()
        df['ds'] = pd.to_datetime(df['ds'])
        result = full_df.merge(df, on='ds', how='left')
        # 销量缺失值用0填充
        result['y'] = result['y'].fillna(0)
        # 回归变量缺失值用前向填充
        for col in regressor_columns:
            if col in result.columns:
                result[col] = result[col].fillna(method='ffill').fillna(method='bfill')
        return result