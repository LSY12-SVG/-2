"""大米销量预测与调配优化系统 - 数据处理模块

处理销售历史数据、库存数据和节假日数据
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
from loguru import logger
import yaml
from pathlib import Path


class DataProcessor:
    """数据处理器类"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """初始化数据处理器
        
        Args:
            config_path: 配置文件路径
        """
        self.config = self._load_config(config_path)
        self.data_config = self.config.get('data', {})
        
    def _load_config(self, config_path: str) -> Dict:
        """加载配置文件"""
        try:
            with open(config_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f)
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            return {}
    
    def load_sales_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """加载销售历史数据
        
        Args:
            file_path: 销售数据文件路径，如果为None则使用配置文件中的路径
            
        Returns:
            处理后的销售数据DataFrame
        """
        if file_path is None:
            file_path = self.data_config.get('sales_data_path', 'data/sales_history.csv')
        
        try:
            logger.info(f"加载销售数据: {file_path}")
            df = pd.read_csv(file_path)
            
            # 数据清洗和预处理
            df = self._clean_sales_data(df)
            
            logger.info(f"成功加载销售数据，共 {len(df)} 条记录")
            return df
            
        except Exception as e:
            logger.error(f"加载销售数据失败: {e}")
            return pd.DataFrame()
    
    def _clean_sales_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗销售数据"""
        # 列名映射
        if 'quantity' in df.columns and 'sales_volume' not in df.columns:
            df = df.rename(columns={'quantity': 'sales_volume'})
        elif 'sales' in df.columns and 'sales_volume' not in df.columns:
            df = df.rename(columns={'sales': 'sales_volume'})
        
        # 确保必要的列存在
        required_columns = ['date', 'city', 'sales_volume']
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"销售数据缺少必要列: {col}")
        
        # 转换日期格式
        df['date'] = pd.to_datetime(df['date'])
        
        # 确保销量为数值类型
        df['sales_volume'] = pd.to_numeric(df['sales_volume'], errors='coerce')
        
        # 删除空值
        df = df.dropna(subset=['date', 'city', 'sales_volume'])
        
        # 删除销量为负数的记录
        df = df[df['sales_volume'] >= 0]
        
        # 按日期和城市排序
        df = df.sort_values(['city', 'date']).reset_index(drop=True)
        
        return df
    
    def load_inventory_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """加载库存数据
        
        Args:
            file_path: 库存数据文件路径
            
        Returns:
            库存数据DataFrame
        """
        if file_path is None:
            file_path = self.data_config.get('inventory_data_path', 'data/inventory.csv')
        
        try:
            logger.info(f"加载库存数据: {file_path}")
            df = pd.read_csv(file_path)
            
            # 数据清洗
            df = self._clean_inventory_data(df)
            
            logger.info(f"成功加载库存数据，共 {len(df)} 个城市")
            return df
            
        except Exception as e:
            logger.error(f"加载库存数据失败: {e}")
            return pd.DataFrame()
    
    def _clean_inventory_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗库存数据"""
        # 列名映射
        if 'current_inventory' in df.columns and 'current_stock' not in df.columns:
            df = df.rename(columns={'current_inventory': 'current_stock'})
        if 'max_capacity' in df.columns and 'warehouse_capacity' not in df.columns:
            df = df.rename(columns={'max_capacity': 'warehouse_capacity'})
        
        required_columns = ['city', 'current_stock', 'warehouse_capacity']
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"库存数据缺少必要列: {col}")
        
        # 确保数值类型
        df['current_stock'] = pd.to_numeric(df['current_stock'], errors='coerce')
        df['warehouse_capacity'] = pd.to_numeric(df['warehouse_capacity'], errors='coerce')
        
        # 删除空值
        df = df.dropna(subset=['city', 'current_stock', 'warehouse_capacity'])
        
        # 确保库存和容量为非负数
        df = df[(df['current_stock'] >= 0) & (df['warehouse_capacity'] > 0)]
        
        # 确保当前库存不超过仓库容量
        df.loc[df['current_stock'] > df['warehouse_capacity'], 'current_stock'] = df['warehouse_capacity']
        
        return df
    
    def load_cities_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """加载城市信息数据
        
        Args:
            file_path: 城市数据文件路径
            
        Returns:
            城市信息DataFrame
        """
        if file_path is None:
            file_path = self.data_config.get('cities_data_path', 'data/hunan_cities.csv')
        
        try:
            logger.info(f"加载城市数据: {file_path}")
            
            # 如果文件不存在，从配置文件创建
            if not Path(file_path).exists():
                cities_data = self.config.get('cities', [])
                df = pd.DataFrame(cities_data)
                df.to_csv(file_path, index=False, encoding='utf-8')
                logger.info(f"从配置文件创建城市数据: {file_path}")
            else:
                df = pd.read_csv(file_path)
            
            logger.info(f"成功加载城市数据，共 {len(df)} 个城市")
            return df
            
        except Exception as e:
            logger.error(f"加载城市数据失败: {e}")
            return pd.DataFrame()
    
    def load_holidays_data(self, file_path: Optional[str] = None) -> pd.DataFrame:
        """加载节假日数据
        
        Args:
            file_path: 节假日数据文件路径
            
        Returns:
            节假日数据DataFrame
        """
        if file_path is None:
            file_path = self.data_config.get('holidays_data_path', 'data/holidays.csv')
        
        try:
            logger.info(f"加载节假日数据: {file_path}")
            
            # 如果文件不存在，创建默认的节假日数据
            if not Path(file_path).exists():
                df = self._create_default_holidays()
                df.to_csv(file_path, index=False, encoding='utf-8')
                logger.info(f"创建默认节假日数据: {file_path}")
            else:
                df = pd.read_csv(file_path)
                df['date'] = pd.to_datetime(df['date'])
            
            logger.info(f"成功加载节假日数据，共 {len(df)} 个节假日")
            return df
            
        except Exception as e:
            logger.error(f"加载节假日数据失败: {e}")
            return pd.DataFrame()
    
    def _create_default_holidays(self) -> pd.DataFrame:
        """创建默认的节假日数据"""
        holidays = [
            {'date': '2024-01-01', 'holiday': '元旦', 'type': 'national'},
            {'date': '2024-02-10', 'holiday': '春节', 'type': 'national'},
            {'date': '2024-02-11', 'holiday': '春节', 'type': 'national'},
            {'date': '2024-02-12', 'holiday': '春节', 'type': 'national'},
            {'date': '2024-02-13', 'holiday': '春节', 'type': 'national'},
            {'date': '2024-02-14', 'holiday': '春节', 'type': 'national'},
            {'date': '2024-02-15', 'holiday': '春节', 'type': 'national'},
            {'date': '2024-02-16', 'holiday': '春节', 'type': 'national'},
            {'date': '2024-02-17', 'holiday': '春节', 'type': 'national'},
            {'date': '2024-04-04', 'holiday': '清明节', 'type': 'national'},
            {'date': '2024-04-05', 'holiday': '清明节', 'type': 'national'},
            {'date': '2024-04-06', 'holiday': '清明节', 'type': 'national'},
            {'date': '2024-05-01', 'holiday': '劳动节', 'type': 'national'},
            {'date': '2024-05-02', 'holiday': '劳动节', 'type': 'national'},
            {'date': '2024-05-03', 'holiday': '劳动节', 'type': 'national'},
            {'date': '2024-06-10', 'holiday': '端午节', 'type': 'national'},
            {'date': '2024-09-15', 'holiday': '中秋节', 'type': 'national'},
            {'date': '2024-09-16', 'holiday': '中秋节', 'type': 'national'},
            {'date': '2024-09-17', 'holiday': '中秋节', 'type': 'national'},
            {'date': '2024-10-01', 'holiday': '国庆节', 'type': 'national'},
            {'date': '2024-10-02', 'holiday': '国庆节', 'type': 'national'},
            {'date': '2024-10-03', 'holiday': '国庆节', 'type': 'national'},
            {'date': '2024-10-04', 'holiday': '国庆节', 'type': 'national'},
            {'date': '2024-10-05', 'holiday': '国庆节', 'type': 'national'},
            {'date': '2024-10-06', 'holiday': '国庆节', 'type': 'national'},
            {'date': '2024-10-07', 'holiday': '国庆节', 'type': 'national'},
        ]
        
        df = pd.DataFrame(holidays)
        df['date'] = pd.to_datetime(df['date'])
        return df
    
    def prepare_prophet_data(self, sales_df: pd.DataFrame, city: str = None) -> pd.DataFrame:
        """为Prophet模型准备数据
        
        Args:
            sales_df: 销售数据DataFrame
            city: 城市名称，如果为None则使用所有城市的数据
            
        Returns:
            Prophet格式的数据DataFrame (ds, y列)
        """
        # 筛选指定城市的数据或使用所有数据
        if city is None:
            city_data = sales_df.copy()
        else:
            city_data = sales_df[sales_df['city'] == city].copy()
        
        if city_data.empty:
            logger.warning(f"城市 {city} 没有销售数据")
            return pd.DataFrame()
        
        # 按日期聚合（如果同一天有多条记录）
        city_data = city_data.groupby('date')['sales_volume'].sum().reset_index()
        
        # 重命名列以符合Prophet要求
        prophet_data = city_data.rename(columns={'date': 'ds', 'sales_volume': 'y'})
        
        # 确保日期连续性，填充缺失日期
        prophet_data = self._fill_missing_dates(prophet_data)
        
        logger.info(f"为城市 {city} 准备了 {len(prophet_data)} 天的Prophet数据")
        return prophet_data
    
    def _fill_missing_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        """填充缺失的日期"""
        if df.empty:
            return df
        
        # 创建完整的日期范围
        start_date = df['ds'].min()
        end_date = df['ds'].max()
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # 创建完整的DataFrame
        full_df = pd.DataFrame({'ds': date_range})
        
        # 合并数据，缺失值用0填充
        result = full_df.merge(df, on='ds', how='left')
        result['y'] = result['y'].fillna(0)
        
        return result
    
    def get_data_summary(self, sales_df: pd.DataFrame) -> Dict:
        """获取数据摘要信息
        
        Args:
            sales_df: 销售数据DataFrame
            
        Returns:
            数据摘要字典
        """
        if sales_df.empty:
            return {}
        
        summary = {
            'total_records': len(sales_df),
            'date_range': {
                'start': sales_df['date'].min().strftime('%Y-%m-%d'),
                'end': sales_df['date'].max().strftime('%Y-%m-%d'),
                'days': (sales_df['date'].max() - sales_df['date'].min()).days + 1
            },
            'cities': {
                'count': sales_df['city'].nunique(),
                'list': sales_df['city'].unique().tolist()
            },
            'sales_volume': {
                'total': sales_df['sales_volume'].sum(),
                'mean': sales_df['sales_volume'].mean(),
                'std': sales_df['sales_volume'].std(),
                'min': sales_df['sales_volume'].min(),
                'max': sales_df['sales_volume'].max()
            }
        }
        
        return summary
    
    def validate_data_quality(self, sales_df: pd.DataFrame) -> Dict[str, List[str]]:
        """验证数据质量
        
        Args:
            sales_df: 销售数据DataFrame
            
        Returns:
            数据质量问题字典
        """
        issues = {
            'errors': [],
            'warnings': []
        }
        
        if sales_df.empty:
            issues['errors'].append('销售数据为空')
            return issues
    
    def create_sample_sales_data(self, days: int = 90) -> pd.DataFrame:
        """创建示例销售数据
        
        Args:
            days: 生成数据的天数，默认90天
            
        Returns:
            示例销售数据DataFrame
        """
        logger.info(f"创建 {days} 天的示例销售数据")
        
        # 设置随机种子以确保结果一致性
        np.random.seed(42)
        
        # 获取城市列表
        cities = self.config.get('cities', [
            {'name': '长沙市'},
            {'name': '株洲市'},
            {'name': '湘潭市'},
            {'name': '衡阳市'},
            {'name': '邵阳市'}
        ])
        
        # 生成日期范围
        end_date = datetime.now().date()
        start_date = end_date - timedelta(days=days-1)
        date_range = pd.date_range(start=start_date, end=end_date, freq='D')
        
        # 生成销售数据
        data = []
        for i, city_info in enumerate(cities):
            city_name = city_info['name'] if isinstance(city_info, dict) else str(city_info)
            
            # 为每个城市设置不同的随机种子，但保持一致性
            np.random.seed(42 + i)
            
            # 为每个城市生成基础销量（不同城市有不同的基础销量）
            base_sales = np.random.normal(400, 50)  # 基础日销量
            
            for date in date_range:
                # 添加周期性变化（周末销量更高）
                weekday_factor = 1.2 if date.weekday() >= 5 else 1.0
                
                # 添加季节性变化
                day_of_year = date.timetuple().tm_yday
                seasonal_factor = 1 + 0.1 * np.sin(2 * np.pi * day_of_year / 365)
                
                # 添加随机噪声
                noise_factor = np.random.normal(1, 0.15)
                
                # 计算最终销量
                daily_sales = base_sales * weekday_factor * seasonal_factor * noise_factor
                daily_sales = max(0, daily_sales)  # 确保销量非负
                
                data.append({
                    'date': date,
                    'city': city_name,
                    'sales_volume': round(daily_sales, 2),
                    'product': '正大5kg大米'
                })
        
        df = pd.DataFrame(data)
        logger.info(f"成功创建示例销售数据，共 {len(df)} 条记录")
        return df
        
        # 检查数据完整性
        if sales_df['date'].isnull().any():
            issues['errors'].append('存在空的日期值')
        
        if sales_df['city'].isnull().any():
            issues['errors'].append('存在空的城市值')
        
        if sales_df['sales_volume'].isnull().any():
            issues['errors'].append('存在空的销量值')
        
        # 检查数据范围
        date_range_days = (sales_df['date'].max() - sales_df['date'].min()).days + 1
        if date_range_days < 30:
            issues['warnings'].append(f'历史数据时间跨度较短（{date_range_days}天），建议至少30天')
        
        # 检查城市数据完整性
        for city in sales_df['city'].unique():
            city_data = sales_df[sales_df['city'] == city]
            city_days = city_data['date'].nunique()
            if city_days < date_range_days * 0.8:  # 如果某城市的数据天数少于总天数的80%
                issues['warnings'].append(f'城市 {city} 的数据不完整（{city_days}/{date_range_days}天）')
        
        return issues