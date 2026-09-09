"""大米销量预测与调配优化系统 - 调配优化模块

使用线性规划优化大米调配方案
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from loguru import logger
import pulp
from datetime import datetime, timedelta
import math


class AllocationOptimizer:
    """调配优化器类"""
    
    def __init__(self, config: Dict[str, Any]):
        """初始化调配优化器
        
        Args:
            config: 配置字典
        """
        self.config = config
        self.optimization_config = config.get('optimization', {})
        
        # 成本参数
        self.transport_cost_per_kg_km = self.optimization_config.get('transport_cost_per_kg_km', 0.1)
        self.holding_cost_per_kg_day = self.optimization_config.get('holding_cost_per_kg_day', 0.05)
        self.shortage_cost_per_kg = self.optimization_config.get('shortage_cost_per_kg', 5.0)
        
        # 约束参数
        self.min_inventory_days = self.optimization_config.get('min_inventory_days', 2)
        self.max_inventory_days = self.optimization_config.get('max_inventory_days', 15)
        self.transport_capacity = self.optimization_config.get('transport_capacity', 10000)
        
        # 城市距离矩阵（简化版，实际应用中可以使用地理API）
        self.distance_matrix = self._create_distance_matrix()
        
    def _create_distance_matrix(self) -> Dict[Tuple[str, str], float]:
        """创建城市间距离矩阵（简化版）
        
        Returns:
            距离矩阵字典
        """
        cities = self.config.get('cities', [])
        distance_matrix = {}
        
        for i, city1 in enumerate(cities):
            for j, city2 in enumerate(cities):
                if i == j:
                    distance_matrix[(city1['name'], city2['name'])] = 0
                else:
                    # 使用经纬度计算大致距离（简化版）
                    lat1, lon1 = city1['lat'], city1['lon']
                    lat2, lon2 = city2['lat'], city2['lon']
                    
                    # 使用哈弗辛公式计算距离
                    distance = self._calculate_distance(lat1, lon1, lat2, lon2)
                    
                    # 添加道路系数（实际道路距离通常比直线距离长20-30%）
                    distance_matrix[(city1['name'], city2['name'])] = distance * 1.25
        
        return distance_matrix
    
    def _calculate_distance(self, lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """使用哈弗辛公式计算两点间距离
        
        Args:
            lat1, lon1: 第一个点的经纬度
            lat2, lon2: 第二个点的经纬度
            
        Returns:
            距离（公里）
        """
        R = 6371  # 地球半径（公里）
        
        lat1_rad = math.radians(lat1)
        lon1_rad = math.radians(lon1)
        lat2_rad = math.radians(lat2)
        lon2_rad = math.radians(lon2)
        
        dlat = lat2_rad - lat1_rad
        dlon = lon2_rad - lon1_rad
        
        a = math.sin(dlat/2)**2 + math.cos(lat1_rad) * math.cos(lat2_rad) * math.sin(dlon/2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        
        return R * c
    
    def optimize_allocation(self, 
                          current_inventory: Dict[str, float],
                          forecast_demand: Dict[str, float],
                          warehouse_capacity: Dict[str, float],
                          days: int = 7) -> Dict[str, Any]:
        """优化调配方案
        
        Args:
            current_inventory: 当前库存字典 {city: stock}
            forecast_demand: 预测需求字典 {city: demand}
            warehouse_capacity: 仓库容量字典 {city: capacity}
            days: 优化天数
            
        Returns:
            优化结果字典
        """
        logger.info("开始优化调配方案")
        
        cities = list(current_inventory.keys())
        
        # 创建线性规划问题
        prob = pulp.LpProblem("Rice_Allocation_Optimization", pulp.LpMinimize)
        
        # 决策变量
        # x[i][j] = 从城市i运输到城市j的数量
        x = {}
        for i in cities:
            x[i] = {}
            for j in cities:
                if i != j:
                    x[i][j] = pulp.LpVariable(f"transport_{i}_to_{j}", lowBound=0, cat='Continuous')
                else:
                    x[i][j] = 0
        
        # 库存变量
        inventory = {}
        for city in cities:
            inventory[city] = pulp.LpVariable(f"inventory_{city}", lowBound=0, cat='Continuous')
        
        # 缺货变量
        shortage = {}
        for city in cities:
            shortage[city] = pulp.LpVariable(f"shortage_{city}", lowBound=0, cat='Continuous')
        
        # 目标函数：最小化总成本
        transport_cost = 0
        holding_cost = 0
        shortage_cost = 0
        
        # 运输成本
        for i in cities:
            for j in cities:
                if i != j:
                    distance = self.distance_matrix.get((i, j), 100)  # 默认100公里
                    transport_cost += x[i][j] * distance * self.transport_cost_per_kg_km
        
        # 库存持有成本（对库存充足的城市降低持有成本以鼓励调出）
        for city in cities:
            if current_inventory[city] > forecast_demand[city] * 1.5:  # 库存超过需求1.5倍
                # 降低持有成本以鼓励调出
                holding_cost += inventory[city] * self.holding_cost_per_kg_day * days * 0.5
            else:
                holding_cost += inventory[city] * self.holding_cost_per_kg_day * days
        
        # 缺货成本
        for city in cities:
            shortage_cost += shortage[city] * self.shortage_cost_per_kg
        
        # 设置目标函数
        prob += transport_cost + holding_cost + shortage_cost, "Total_Cost"
        
        # 约束条件
        
        # 1. 库存平衡约束
        for city in cities:
            inflow = sum(x[i][city] for i in cities if i != city)
            outflow = sum(x[city][j] for j in cities if j != city)
            
            prob += (inventory[city] == 
                    current_inventory[city] + inflow - outflow - forecast_demand[city] + shortage[city],
                    f"Inventory_Balance_{city}")
        
        # 2. 仓库容量约束
        for city in cities:
            prob += inventory[city] <= warehouse_capacity[city], f"Capacity_Constraint_{city}"
        
        # 3. 最小库存约束
        for city in cities:
            min_stock = forecast_demand[city] / days * self.min_inventory_days
            prob += inventory[city] >= min_stock - shortage[city], f"Min_Inventory_{city}"
        
        # 4. 运输容量约束（每条路线）
        for i in cities:
            for j in cities:
                if i != j:
                    prob += x[i][j] <= self.transport_capacity, f"Transport_Capacity_{i}_to_{j}"
        
        # 5. 总供应约束（不能运出超过现有库存的货物）
        for city in cities:
            total_outflow = sum(x[city][j] for j in cities if j != city)
            prob += total_outflow <= current_inventory[city], f"Supply_Constraint_{city}"
        
        # 6. 强制满足需求约束（进一步降低强制程度以处理极端供需不平衡）
        total_inventory = sum(current_inventory.values())
        total_demand = sum(forecast_demand.values())
        
        # 如果总库存严重不足（不足总需求的70%），则大幅放宽约束
        if total_inventory < total_demand * 0.7:
            supply_ratio = 0.2  # 只要求满足20%的缺口
            max_shortage_ratio = 0.8  # 允许80%的缺货
            logger.warning(f"检测到严重供需不平衡：总库存{total_inventory:.1f}kg vs 总需求{total_demand:.1f}kg，放宽约束条件")
        else:
            supply_ratio = 0.5  # 正常情况下要求满足50%的缺口
            max_shortage_ratio = 0.5  # 允许50%的缺货
        
        for city in cities:
            # 如果某城市库存不足，尝试从其他城市调配
            if current_inventory[city] < forecast_demand[city]:
                min_inflow = forecast_demand[city] - current_inventory[city]
                inflow = sum(x[i][city] for i in cities if i != city)
                prob += inflow >= min_inflow * supply_ratio, f"Force_Supply_{city}"
        
        # 7. 限制缺货上限（根据供需情况动态调整）
        for city in cities:
            # 缺货不能超过需求的指定比例
            prob += shortage[city] <= forecast_demand[city] * max_shortage_ratio, f"Max_Shortage_{city}"
        
        # 求解问题
        try:
            prob.solve(pulp.PULP_CBC_CMD(msg=0))
            
            if prob.status == pulp.LpStatusOptimal:
                logger.info("优化求解成功")
                
                # 提取解
                allocation_plan = self._extract_solution(prob, x, inventory, shortage, cities)
                
                # 计算成本分解
                cost_breakdown = self._calculate_cost_breakdown(
                    allocation_plan, forecast_demand, days
                )
                
                result = {
                    'status': 'optimal',
                    'total_cost': pulp.value(prob.objective),
                    'allocation_plan': allocation_plan,
                    'cost_breakdown': cost_breakdown,
                    'optimization_summary': self._create_optimization_summary(
                        allocation_plan, current_inventory, forecast_demand
                    )
                }
                
                return result
                
            else:
                logger.error(f"优化求解失败，状态: {pulp.LpStatus[prob.status]}")
                return {
                    'status': 'failed',
                    'message': f"优化求解失败: {pulp.LpStatus[prob.status]}",
                    'allocation_plan': {},
                    'cost_breakdown': {},
                    'optimization_summary': {}
                }
                
        except Exception as e:
            logger.error(f"优化过程中发生错误: {e}")
            return {
                'status': 'error',
                'message': f"优化错误: {str(e)}",
                'allocation_plan': {},
                'cost_breakdown': {},
                'optimization_summary': {}
            }
    
    def _extract_solution(self, prob, x, inventory, shortage, cities) -> Dict[str, Any]:
        """提取优化解"""
        allocation_plan = {
            'transfers': [],
            'final_inventory': {},
            'shortages': {}
        }
        
        # 提取运输方案
        for i in cities:
            for j in cities:
                if i != j and pulp.value(x[i][j]) > 0.01:  # 忽略很小的值
                    transfer = {
                        'from_city': i,
                        'to_city': j,
                        'quantity': round(pulp.value(x[i][j]), 2),
                        'distance': self.distance_matrix.get((i, j), 0),
                        'transport_cost': round(
                            pulp.value(x[i][j]) * 
                            self.distance_matrix.get((i, j), 0) * 
                            self.transport_cost_per_kg_km, 2
                        )
                    }
                    allocation_plan['transfers'].append(transfer)
        
        # 提取最终库存
        for city in cities:
            allocation_plan['final_inventory'][city] = round(pulp.value(inventory[city]), 2)
        
        # 提取缺货情况
        for city in cities:
            shortage_value = pulp.value(shortage[city])
            if shortage_value > 0.01:
                allocation_plan['shortages'][city] = round(shortage_value, 2)
        
        return allocation_plan
    
    def _calculate_cost_breakdown(self, allocation_plan: Dict, forecast_demand: Dict, days: int) -> Dict:
        """计算成本分解"""
        cost_breakdown = {
            'transport_cost': 0,
            'holding_cost': 0,
            'shortage_cost': 0,
            'total_cost': 0
        }
        
        # 运输成本
        for transfer in allocation_plan['transfers']:
            cost_breakdown['transport_cost'] += transfer['transport_cost']
        
        # 库存持有成本
        for city, inventory_level in allocation_plan['final_inventory'].items():
            cost_breakdown['holding_cost'] += inventory_level * self.holding_cost_per_kg_day * days
        
        # 缺货成本
        for city, shortage_amount in allocation_plan['shortages'].items():
            cost_breakdown['shortage_cost'] += shortage_amount * self.shortage_cost_per_kg
        
        # 总成本
        cost_breakdown['total_cost'] = (
            cost_breakdown['transport_cost'] + 
            cost_breakdown['holding_cost'] + 
            cost_breakdown['shortage_cost']
        )
        
        # 四舍五入
        for key in cost_breakdown:
            cost_breakdown[key] = round(cost_breakdown[key], 2)
        
        return cost_breakdown
    
    def _create_optimization_summary(self, allocation_plan: Dict, 
                                   current_inventory: Dict, 
                                   forecast_demand: Dict) -> Dict:
        """创建优化摘要"""
        summary = {
            'total_transfers': len(allocation_plan['transfers']),
            'total_transfer_quantity': sum(t['quantity'] for t in allocation_plan['transfers']),
            'cities_with_shortage': len(allocation_plan['shortages']),
            'total_shortage': sum(allocation_plan['shortages'].values()),
            'inventory_changes': {},
            'demand_fulfillment': {}
        }
        
        # 库存变化
        for city in current_inventory:
            current = current_inventory[city]
            final = allocation_plan['final_inventory'].get(city, 0)
            summary['inventory_changes'][city] = {
                'current': current,
                'final': final,
                'change': round(final - current, 2)
            }
        
        # 需求满足情况
        for city in forecast_demand:
            demand = forecast_demand[city]
            shortage = allocation_plan['shortages'].get(city, 0)
            fulfillment_rate = (demand - shortage) / demand if demand > 0 else 1.0
            
            summary['demand_fulfillment'][city] = {
                'demand': demand,
                'shortage': shortage,
                'fulfillment_rate': round(fulfillment_rate, 3)
            }
        
        return summary
    
    def create_allocation_report(self, optimization_result: Dict) -> str:
        """创建调配报告
        
        Args:
            optimization_result: 优化结果
            
        Returns:
            调配报告字符串
        """
        if optimization_result['status'] != 'optimal':
            return f"优化失败: {optimization_result.get('message', '未知错误')}"
        
        report = []
        report.append("=" * 60)
        report.append("正大集团5kg大米调配优化报告")
        report.append("=" * 60)
        report.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append("")
        
        # 成本摘要
        cost_breakdown = optimization_result['cost_breakdown']
        report.append("成本分析:")
        report.append(f"  运输成本: ¥{cost_breakdown['transport_cost']:,.2f}")
        report.append(f"  库存成本: ¥{cost_breakdown['holding_cost']:,.2f}")
        report.append(f"  缺货成本: ¥{cost_breakdown['shortage_cost']:,.2f}")
        report.append(f"  总成本:   ¥{cost_breakdown['total_cost']:,.2f}")
        report.append("")
        
        # 调配方案
        allocation_plan = optimization_result['allocation_plan']
        if allocation_plan['transfers']:
            report.append("调配方案:")
            for i, transfer in enumerate(allocation_plan['transfers'], 1):
                report.append(
                    f"  {i}. {transfer['from_city']} → {transfer['to_city']}: "
                    f"{transfer['quantity']:,.0f}kg "
                    f"(距离: {transfer['distance']:.0f}km, "
                    f"成本: ¥{transfer['transport_cost']:,.2f})"
                )
            report.append("")
        else:
            report.append("调配方案: 无需调配")
            report.append("")
        
        # 库存状态
        report.append("优化后库存状态:")
        summary = optimization_result['optimization_summary']
        for city, change in summary['inventory_changes'].items():
            report.append(
                f"  {city}: {change['current']:,.0f}kg → {change['final']:,.0f}kg "
                f"({change['change']:+,.0f}kg)"
            )
        report.append("")
        
        # 缺货情况
        if allocation_plan['shortages']:
            report.append("缺货预警:")
            for city, shortage in allocation_plan['shortages'].items():
                report.append(f"  {city}: 缺货 {shortage:,.0f}kg")
            report.append("")
        
        # 需求满足率
        report.append("需求满足情况:")
        for city, fulfillment in summary['demand_fulfillment'].items():
            rate = fulfillment['fulfillment_rate'] * 100
            report.append(
                f"  {city}: {rate:.1f}% "
                f"(需求: {fulfillment['demand']:,.0f}kg, "
                f"缺货: {fulfillment['shortage']:,.0f}kg)"
            )
        report.append("")
        
        # 优化摘要
        report.append("优化摘要:")
        report.append(f"  总调配次数: {summary['total_transfers']}")
        report.append(f"  总调配数量: {summary['total_transfer_quantity']:,.0f}kg")
        report.append(f"  缺货城市数: {summary['cities_with_shortage']}")
        report.append(f"  总缺货量: {summary['total_shortage']:,.0f}kg")
        
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def save_allocation_plan(self, optimization_result: Dict, file_path: str) -> bool:
        """保存调配方案到文件
        
        Args:
            optimization_result: 优化结果
            file_path: 保存路径
            
        Returns:
            保存是否成功
        """
        try:
            if optimization_result['status'] != 'optimal':
                logger.error("无法保存非最优解")
                return False
            
            # 创建调配方案DataFrame
            transfers = optimization_result['allocation_plan']['transfers']
            if transfers:
                df = pd.DataFrame(transfers)
                df.to_csv(file_path, index=False, encoding='utf-8')
                logger.info(f"调配方案已保存到: {file_path}")
            else:
                # 如果没有调配，创建空文件说明
                with open(file_path, 'w', encoding='utf-8') as f:
                    f.write("无需调配\n")
                    f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                logger.info(f"无调配方案说明已保存到: {file_path}")
            
            return True
            
        except Exception as e:
            logger.error(f"保存调配方案失败: {e}")
            return False
    
    def validate_allocation_plan(self, allocation_plan: Dict, 
                               current_inventory: Dict, 
                               warehouse_capacity: Dict) -> List[str]:
        """验证调配方案的可行性
        
        Args:
            allocation_plan: 调配方案
            current_inventory: 当前库存
            warehouse_capacity: 仓库容量
            
        Returns:
            验证问题列表
        """
        issues = []
        
        # 检查运输量是否超过库存
        outflow = {city: 0 for city in current_inventory}
        inflow = {city: 0 for city in current_inventory}
        
        for transfer in allocation_plan['transfers']:
            from_city = transfer['from_city']
            to_city = transfer['to_city']
            quantity = transfer['quantity']
            
            outflow[from_city] += quantity
            inflow[to_city] += quantity
        
        for city, out_qty in outflow.items():
            if out_qty > current_inventory[city]:
                issues.append(f"{city}: 运出量 {out_qty:.0f}kg 超过当前库存 {current_inventory[city]:.0f}kg")
        
        # 检查最终库存是否超过容量
        for city in current_inventory:
            final_inventory = allocation_plan['final_inventory'].get(city, 0)
            if final_inventory > warehouse_capacity[city]:
                issues.append(f"{city}: 最终库存 {final_inventory:.0f}kg 超过仓库容量 {warehouse_capacity[city]:.0f}kg")
        
        return issues