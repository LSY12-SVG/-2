import pandas as pd
import numpy as np

# 读取库存数据
inventory_df = pd.read_csv('data/cleaned_inventory_data_20250914_105924.csv')
print('=== 当前库存情况 ===')
print(inventory_df[['city', 'current_inventory', 'max_capacity']].to_string(index=False))
print(f'\n总库存: {inventory_df["current_inventory"].sum():.1f} kg')
print(f'总容量: {inventory_df["max_capacity"].sum():.1f} kg')

# 读取预测数据
pred_df = pd.read_csv('weather_enhanced_predictions_20250915_113424.csv')
# 计算每个城市7天的总需求
city_demand = pred_df.groupby('city')['yhat'].sum().reset_index()
city_demand.columns = ['city', 'total_demand_7days']
print('\n=== 7天预测需求 ===')
print(city_demand.to_string(index=False))
print(f'\n总需求(7天): {city_demand["total_demand_7days"].sum():.1f} kg')

# 合并数据进行对比
comparison = pd.merge(inventory_df[['city', 'current_inventory']], city_demand, on='city')
comparison['deficit'] = comparison['total_demand_7days'] - comparison['current_inventory']
comparison['deficit_positive'] = comparison['deficit'].apply(lambda x: max(0, x))
print('\n=== 库存vs需求对比 ===')
print(comparison[['city', 'current_inventory', 'total_demand_7days', 'deficit']].to_string(index=False))
print(f'\n总缺口: {comparison["deficit_positive"].sum():.1f} kg')
print(f'总盈余: {-comparison["deficit"].apply(lambda x: min(0, x)).sum():.1f} kg')

# 分析约束条件
print('\n=== 约束条件分析 ===')
for _, row in comparison.iterrows():
    city = row['city']
    current_inv = row['current_inventory']
    demand = row['total_demand_7days']
    deficit = row['deficit']
    
    if deficit > 0:
        print(f'{city}: 缺货 {deficit:.1f} kg (库存{current_inv:.1f}, 需求{demand:.1f})')
    else:
        print(f'{city}: 盈余 {-deficit:.1f} kg (库存{current_inv:.1f}, 需求{demand:.1f})')

# 检查是否总体供需平衡
total_inventory = inventory_df['current_inventory'].sum()
total_demand = city_demand['total_demand_7days'].sum()
print(f'\n=== 总体供需平衡检查 ===')
print(f'总库存: {total_inventory:.1f} kg')
print(f'总需求: {total_demand:.1f} kg')
print(f'总体差额: {total_inventory - total_demand:.1f} kg')

if total_inventory < total_demand:
    print('❌ 总库存不足以满足总需求，这是导致Infeasible的主要原因！')
else:
    print('✅ 总库存充足，问题可能在于运输约束或其他约束条件')