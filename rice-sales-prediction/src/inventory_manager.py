"""库存管理模块

负责管理各城市仓库的库存情况，包括库存查询、更新、预警等功能
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any
from loguru import logger
import json
from pathlib import Path


class InventoryManager:
    """库存管理器类"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化库存管理器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.optimization_config = config.get('optimization', {})
        
        # 库存相关参数
        self.min_inventory_days = self.optimization_config.get('min_inventory_days', 2)
        self.max_inventory_days = self.optimization_config.get('max_inventory_days', 15)
        self.holding_cost_per_kg_day = self.optimization_config.get('holding_cost_per_kg_day', 0.05)
        self.shortage_cost_per_kg = self.optimization_config.get('shortage_cost_per_kg', 5.0)
        
        # 库存数据
        self.inventory_data = pd.DataFrame()
        self.inventory_history = []
        
    def load_inventory_data(self, file_path: str) -> pd.DataFrame:
        """加载库存数据
        
        Args:
            file_path: 库存数据文件路径
            
        Returns:
            库存数据DataFrame
        """
        try:
            logger.info(f"加载库存数据: {file_path}")
            
            if not Path(file_path).exists():
                raise FileNotFoundError(f"库存数据文件不存在: {file_path}")
            
            self.inventory_data = pd.read_csv(file_path)
            
            # 数据清洗和验证
            self.inventory_data = self._clean_inventory_data(self.inventory_data)
            
            logger.info(f"成功加载库存数据，共 {len(self.inventory_data)} 个城市")
            return self.inventory_data
            
        except Exception as e:
            logger.error(f"加载库存数据失败: {e}")
            return pd.DataFrame()
    
    def _create_sample_inventory_data(self) -> pd.DataFrame:
        """创建示例库存数据"""
        cities = self.config.get('cities', [])
        
        inventory_data = []
        for city_info in cities:
            city_name = city_info['name']
            
            # 基于城市规模模拟库存数据
            if '长沙' in city_name:
                capacity = 15000
                current_stock = np.random.randint(8000, 12000)
            elif city_name in ['株洲市', '湘潭市', '衡阳市']:
                capacity = 10000
                current_stock = np.random.randint(5000, 8000)
            elif city_name in ['岳阳市', '常德市', '邵阳市']:
                capacity = 8000
                current_stock = np.random.randint(4000, 6000)
            else:
                capacity = 6000
                current_stock = np.random.randint(2000, 4000)
            
            inventory_data.append({
                'city': city_name,
                'current_inventory': current_stock,
                'warehouse_capacity': capacity,
                'safety_stock': int(capacity * 0.1),  # 安全库存为容量的10%
                'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'warehouse_location': f"{city_name}仓库",
                'manager_contact': f"manager_{city_info.get('code', 'unknown')}@cp.com"
            })
        
        return pd.DataFrame(inventory_data)
    
    def create_sample_inventory_data(self) -> pd.DataFrame:
        """创建示例库存数据（公共方法）
        
        Returns:
            示例库存数据DataFrame
        """
        logger.info("创建示例库存数据")
        return self._create_sample_inventory_data()
    
    def _clean_inventory_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """清洗库存数据"""
        # 列名映射 - 保持current_inventory字段名不变
        # if 'current_inventory' in df.columns and 'current_stock' not in df.columns:
        #     df = df.rename(columns={'current_inventory': 'current_stock'})
        if 'max_capacity' in df.columns and 'warehouse_capacity' not in df.columns:
            df = df.rename(columns={'max_capacity': 'warehouse_capacity'})
        
        required_columns = ['city', 'current_inventory', 'warehouse_capacity']
        
        # 检查必要列
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"库存数据缺少必要列: {col}")
        
        # 数据类型转换
        df['current_inventory'] = pd.to_numeric(df['current_inventory'], errors='coerce')
        df['warehouse_capacity'] = pd.to_numeric(df['warehouse_capacity'], errors='coerce')
        
        # 添加缺失的列
        if 'safety_stock' not in df.columns:
            df['safety_stock'] = (df['warehouse_capacity'] * 0.1).astype(int)
        
        if 'last_updated' not in df.columns:
            df['last_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        
        # 数据验证
        df = df.dropna(subset=required_columns)
        df = df[df['current_inventory'] >= 0]
        df = df[df['warehouse_capacity'] > 0]
        
        # 确保当前库存不超过仓库容量
        df.loc[df['current_inventory'] > df['warehouse_capacity'], 'current_inventory'] = df['warehouse_capacity']
        
        return df
    
    def get_inventory_status(self, city: Optional[str] = None) -> Dict[str, Any]:
        """获取库存状态
        
        Args:
            city: 城市名称，如果为None则返回所有城市
            
        Returns:
            库存状态字典
        """
        if self.inventory_data.empty:
            return {}
        
        if city:
            city_data = self.inventory_data[self.inventory_data['city'] == city]
            if city_data.empty:
                return {}
            
            row = city_data.iloc[0]
            status = {
                'city': city,
                'current_inventory': int(row['current_inventory']),
                'warehouse_capacity': int(row['warehouse_capacity']),
                'safety_stock': int(row.get('safety_stock', 0)),
                'available_capacity': int(row['warehouse_capacity'] - row['current_inventory']),
                'stock_ratio': round(row['current_inventory'] / row['warehouse_capacity'], 3),
                'last_updated': row.get('last_updated', 'Unknown')
            }
            
            # 库存状态评估
            if row['current_inventory'] <= row.get('safety_stock', 0):
                status['status'] = 'critical'
                status['status_description'] = '库存严重不足'
            elif row['current_inventory'] <= row.get('safety_stock', 0) * 2:
                status['status'] = 'low'
                status['status_description'] = '库存偏低'
            elif row['current_inventory'] >= row['warehouse_capacity'] * 0.9:
                status['status'] = 'high'
                status['status_description'] = '库存充足'
            else:
                status['status'] = 'normal'
                status['status_description'] = '库存正常'
            
            return status
        
        else:
            # 返回所有城市的库存状态
            all_status = {}
            for _, row in self.inventory_data.iterrows():
                city_status = self.get_inventory_status(row['city'])
                all_status[row['city']] = city_status
            
            return all_status
    
    def calculate_inventory_needs(self, forecast_data: Dict[str, pd.DataFrame]) -> Dict[str, Dict]:
        """根据预测数据计算库存需求
        
        Args:
            forecast_data: 各城市的预测数据字典
            
        Returns:
            各城市库存需求字典
        """
        inventory_needs = {}
        
        for city, forecast_df in forecast_data.items():
            if forecast_df.empty:
                continue
            
            # 获取当前库存状态
            current_status = self.get_inventory_status(city)
            if not current_status:
                continue
            
            current_stock = current_status['current_inventory']
            safety_stock = current_status['safety_stock']
            
            # 计算预测期间的总需求
            total_forecast_demand = forecast_df['yhat'].sum()
            daily_avg_demand = forecast_df['yhat'].mean()
            
            # 计算所需库存
            min_required_stock = daily_avg_demand * self.min_inventory_days
            max_desired_stock = daily_avg_demand * self.max_inventory_days
            
            # 计算库存缺口或过剩
            shortage = max(0, min_required_stock - current_stock)
            excess = max(0, current_stock - max_desired_stock)
            
            # 预测期末库存
            end_stock = current_stock - total_forecast_demand
            
            inventory_needs[city] = {
                'current_inventory': current_stock,
                'safety_stock': safety_stock,
                'total_forecast_demand': round(total_forecast_demand, 2),
                'daily_avg_demand': round(daily_avg_demand, 2),
                'min_required_stock': round(min_required_stock, 2),
                'max_desired_stock': round(max_desired_stock, 2),
                'shortage': round(shortage, 2),
                'excess': round(excess, 2),
                'predicted_end_stock': round(end_stock, 2),
                'days_of_stock': round(current_stock / daily_avg_demand if daily_avg_demand > 0 else 0, 1),
                'reorder_needed': shortage > 0 or end_stock < safety_stock,
                'reorder_quantity': round(max(shortage, safety_stock - end_stock, 0), 2)
            }
        
        return inventory_needs
    
    def generate_inventory_alerts(self, inventory_needs: Dict[str, Dict]) -> List[Dict]:
        """生成库存预警
        
        Args:
            inventory_needs: 库存需求数据
            
        Returns:
            预警信息列表
        """
        alerts = []
        
        for city, needs in inventory_needs.items():
            # 库存不足预警
            if needs['shortage'] > 0:
                alerts.append({
                    'city': city,
                    'type': 'shortage',
                    'severity': 'high' if needs['shortage'] > needs['daily_avg_demand'] * 3 else 'medium',
                    'message': f"库存不足 {needs['shortage']:.0f}kg，建议补货",
                    'recommended_action': f"建议补货 {needs['reorder_quantity']:.0f}kg"
                })
            
            # 库存过剩预警
            if needs['excess'] > needs['daily_avg_demand'] * 10:
                alerts.append({
                    'city': city,
                    'type': 'excess',
                    'severity': 'low',
                    'message': f"库存过剩 {needs['excess']:.0f}kg",
                    'recommended_action': "考虑调配到其他城市"
                })
            
            # 预测期末库存不足预警
            if needs['predicted_end_stock'] < needs['safety_stock']:
                alerts.append({
                    'city': city,
                    'type': 'future_shortage',
                    'severity': 'medium',
                    'message': f"预测期末库存 {needs['predicted_end_stock']:.0f}kg 低于安全库存",
                    'recommended_action': f"建议提前补货 {needs['reorder_quantity']:.0f}kg"
                })
            
            # 库存天数不足预警
            if needs['days_of_stock'] < self.min_inventory_days:
                alerts.append({
                    'city': city,
                    'type': 'low_days_stock',
                    'severity': 'high',
                    'message': f"当前库存仅够 {needs['days_of_stock']:.1f} 天销售",
                    'recommended_action': "紧急补货"
                })
        
        # 按严重程度排序
        severity_order = {'high': 3, 'medium': 2, 'low': 1}
        alerts.sort(key=lambda x: severity_order.get(x['severity'], 0), reverse=True)
        
        return alerts
    
    def update_inventory(self, city: str, quantity_change: float, 
                        operation_type: str = 'adjustment', notes: str = '') -> bool:
        """更新库存数量
        
        Args:
            city: 城市名称
            quantity_change: 库存变化量（正数为增加，负数为减少）
            operation_type: 操作类型（adjustment, sale, restock, transfer_in, transfer_out）
            notes: 备注信息
            
        Returns:
            更新是否成功
        """
        try:
            city_idx = self.inventory_data[self.inventory_data['city'] == city].index
            
            if len(city_idx) == 0:
                logger.error(f"城市 {city} 不存在于库存数据中")
                return False
            
            idx = city_idx[0]
            current_stock = self.inventory_data.loc[idx, 'current_inventory']
            new_stock = current_stock + quantity_change
            
            # 检查库存不能为负
            if new_stock < 0:
                logger.error(f"库存更新失败：{city} 库存不足，当前库存 {current_stock}，尝试减少 {abs(quantity_change)}")
                return False
            
            # 检查不能超过仓库容量
            warehouse_capacity = self.inventory_data.loc[idx, 'warehouse_capacity']
            if new_stock > warehouse_capacity:
                logger.warning(f"库存更新：{city} 新库存 {new_stock} 超过仓库容量 {warehouse_capacity}，调整为容量上限")
                new_stock = warehouse_capacity
            
            # 更新库存
            self.inventory_data.loc[idx, 'current_inventory'] = new_stock
            self.inventory_data.loc[idx, 'last_updated'] = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            # 记录库存变更历史
            history_record = {
                'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'city': city,
                'operation_type': operation_type,
                'quantity_change': quantity_change,
                'old_stock': current_stock,
                'new_stock': new_stock,
                'notes': notes
            }
            self.inventory_history.append(history_record)
            
            logger.info(f"库存更新成功：{city} {operation_type} {quantity_change:+.0f}kg，当前库存 {new_stock:.0f}kg")
            return True
            
        except Exception as e:
            logger.error(f"库存更新失败：{e}")
            return False
    
    def save_inventory_data(self, file_path: str) -> bool:
        """保存库存数据到文件
        
        Args:
            file_path: 保存路径
            
        Returns:
            保存是否成功
        """
        try:
            self.inventory_data.to_csv(file_path, index=False, encoding='utf-8')
            logger.info(f"库存数据已保存到: {file_path}")
            return True
        except Exception as e:
            logger.error(f"保存库存数据失败: {e}")
            return False
    
    def save_inventory_history(self, file_path: str) -> bool:
        """保存库存变更历史
        
        Args:
            file_path: 保存路径
            
        Returns:
            保存是否成功
        """
        try:
            if self.inventory_history:
                history_df = pd.DataFrame(self.inventory_history)
                history_df.to_csv(file_path, index=False, encoding='utf-8')
                logger.info(f"库存历史已保存到: {file_path}")
            return True
        except Exception as e:
            logger.error(f"保存库存历史失败: {e}")
            return False
    
    def get_inventory_summary(self) -> Dict[str, Any]:
        """获取库存总体摘要
        
        Returns:
            库存摘要字典
        """
        if self.inventory_data.empty:
            return {}
        
        total_stock = self.inventory_data['current_inventory'].sum()
        total_capacity = self.inventory_data['warehouse_capacity'].sum()
        avg_utilization = self.inventory_data['current_inventory'].sum() / self.inventory_data['warehouse_capacity'].sum()
        
        # 统计各状态的城市数量
        status_counts = {'critical': 0, 'low': 0, 'normal': 0, 'high': 0}
        
        for _, row in self.inventory_data.iterrows():
            city_status = self.get_inventory_status(row['city'])
            if city_status:
                status = city_status.get('status', 'unknown')
                if status in status_counts:
                    status_counts[status] += 1
        
        summary = {
            'total_cities': len(self.inventory_data),
            'total_stock': int(total_stock),
            'total_capacity': int(total_capacity),
            'available_capacity': int(total_capacity - total_stock),
            'average_utilization': round(avg_utilization, 3),
            'status_distribution': status_counts,
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }
        
        return summary
    
    def calculate_holding_costs(self, inventory_needs: Dict[str, Dict]) -> Dict[str, float]:
        """计算库存持有成本
        
        Args:
            inventory_needs: 库存需求数据
            
        Returns:
            各城市库存持有成本字典
        """
        holding_costs = {}
        
        for city, needs in inventory_needs.items():
            current_stock = needs['current_inventory']
            daily_cost = current_stock * self.holding_cost_per_kg_day
            weekly_cost = daily_cost * 7
            
            holding_costs[city] = {
                'daily_holding_cost': round(daily_cost, 2),
                'weekly_holding_cost': round(weekly_cost, 2),
                'cost_per_kg_per_day': self.holding_cost_per_kg_day
            }
        
        return holding_costs
    
    def calculate_shortage_costs(self, inventory_needs: Dict[str, Dict]) -> Dict[str, float]:
        """计算缺货成本
        
        Args:
            inventory_needs: 库存需求数据
            
        Returns:
            各城市缺货成本字典
        """
        shortage_costs = {}
        
        for city, needs in inventory_needs.items():
            shortage_quantity = needs['shortage']
            predicted_shortage = max(0, -needs['predicted_end_stock'])
            
            current_shortage_cost = shortage_quantity * self.shortage_cost_per_kg
            predicted_shortage_cost = predicted_shortage * self.shortage_cost_per_kg
            
            shortage_costs[city] = {
                'current_shortage_cost': round(current_shortage_cost, 2),
                'predicted_shortage_cost': round(predicted_shortage_cost, 2),
                'total_shortage_cost': round(current_shortage_cost + predicted_shortage_cost, 2),
                'cost_per_kg': self.shortage_cost_per_kg
            }
        
        return shortage_costs