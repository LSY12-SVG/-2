#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
天气增强销量预测系统 - 主运行脚本

为湖南省14个地级市获取未来7天天气数据，并进行基于天气影响的销量预测
"""

import sys
import os
from pathlib import Path

# 添加src目录到Python路径
sys.path.insert(0, str(Path(__file__).parent / 'src'))

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from loguru import logger
import json

from src.weather_enhanced_predictor import WeatherEnhancedPredictor


def setup_logging():
    """配置日志系统"""
    logger.remove()
    
    # 控制台输出
    logger.add(
        sys.stdout,
        level="INFO",
        format="<green>{time:HH:mm:ss}</green> | <level>{level}</level> | {message}",
        colorize=True
    )
    
    # 文件输出
    log_file = f"logs/weather_forecast_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    os.makedirs('logs', exist_ok=True)
    logger.add(
        log_file,
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} | {message}",
        rotation="10 MB"
    )
    
    return log_file


def load_sales_data():
    """加载历史销量数据"""
    logger.info("加载历史销量数据...")
    
    # 尝试加载不同的数据文件
    data_files = [
        'data/enhanced_sales_data.csv',
        'data/sample_sales_data.csv',
        'data/cleaned_sales_data_20250914_105924.csv'
    ]
    
    for data_file in data_files:
        if os.path.exists(data_file):
            try:
                sales_data = pd.read_csv(data_file)
                logger.info(f"成功加载销量数据: {data_file} ({len(sales_data)}条记录)")
                
                # 检查必要的列
                required_columns = ['city', 'date', 'sales_volume']
                if all(col in sales_data.columns for col in required_columns):
                    return sales_data
                else:
                    logger.warning(f"数据文件{data_file}缺少必要列: {required_columns}")
                    
            except Exception as e:
                logger.warning(f"加载数据文件{data_file}失败: {e}")
                continue
    
    # 如果没有找到合适的数据文件，生成模拟数据
    logger.warning("未找到合适的销量数据文件，生成模拟数据")
    return generate_mock_sales_data()


def generate_mock_sales_data():
    """生成模拟销量数据"""
    logger.info("生成模拟销量数据...")
    
    cities = [
        '长沙市', '株洲市', '湘潭市', '衡阳市', '邵阳市', '岳阳市', '常德市',
        '张家界市', '益阳市', '郴州市', '永州市', '怀化市', '娄底市', '湘西州'
    ]
    
    # 生成过去一年的数据
    start_date = datetime.now().date() - timedelta(days=365)
    end_date = datetime.now().date() - timedelta(days=1)
    dates = pd.date_range(start=start_date, end=end_date, freq='D')
    
    mock_data = []
    
    for city in cities:
        # 为每个城市设置不同的基础销量
        base_sales = {
            '长沙市': 1200, '株洲市': 800, '湘潭市': 700, '衡阳市': 900,
            '邵阳市': 600, '岳阳市': 750, '常德市': 650, '张家界市': 400,
            '益阳市': 500, '郴州市': 550, '永州市': 480, '怀化市': 420,
            '娄底市': 380, '湘西州': 300
        }.get(city, 500)
        
        np.random.seed(hash(city) % 2**32)  # 确保每个城市的数据一致
        
        for date in dates:
            # 添加季节性变化
            day_of_year = date.timetuple().tm_yday
            seasonal_factor = 1 + 0.3 * np.sin(2 * np.pi * day_of_year / 365)
            
            # 添加周末效应
            weekend_factor = 1.2 if date.weekday() >= 5 else 1.0
            
            # 添加随机波动
            random_factor = np.random.normal(1.0, 0.15)
            
            # 计算最终销量
            daily_sales = base_sales * seasonal_factor * weekend_factor * random_factor
            daily_sales = max(0, daily_sales)  # 确保非负
            
            mock_data.append({
                'city': city,
                'date': date,
                'sales_volume': round(daily_sales, 2)
            })
    
    sales_df = pd.DataFrame(mock_data)
    logger.info(f"生成模拟销量数据完成: {len(sales_df)}条记录")
    
    return sales_df


def print_weather_summary(weather_data):
    """打印天气数据摘要"""
    if not weather_data:
        logger.warning("没有天气数据可显示")
        return
    
    print("\n=== 天气数据摘要 ===")
    for city, data in weather_data.items():
        if not data.empty:
            avg_temp = data['temperature_avg'].mean()
            total_rain = data['precipitation'].sum()
            avg_humidity = data['humidity'].mean()
            print(f"{city}: 平均气温{avg_temp:.1f}°C, 总降雨{total_rain:.1f}mm, 平均湿度{avg_humidity:.0f}%")


def save_detailed_results(predictor, output_dir='output'):
    """保存详细的预测结果"""
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 保存预测结果CSV
    csv_file = predictor.save_predictions_to_csv(f"{output_dir}/weather_enhanced_forecast_{timestamp}.csv")
    
    # 保存综合报告JSON
    report = predictor.generate_comprehensive_report()
    json_file = f"{output_dir}/weather_enhanced_report_{timestamp}.json"
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)
    
    # 保存天气数据
    if predictor.weather_data:
        weather_file = f"{output_dir}/weather_data_{timestamp}.json"
        weather_summary = {}
        for city, data in predictor.weather_data.items():
            weather_summary[city] = data.to_dict('records')
        
        with open(weather_file, 'w', encoding='utf-8') as f:
            json.dump(weather_summary, f, ensure_ascii=False, indent=2, default=str)
    
    return csv_file, json_file


def main():
    """主函数"""
    print("🌤️  天气增强销量预测系统启动")
    print("=" * 50)
    
    # 设置日志
    log_file = setup_logging()
    logger.info("天气增强销量预测系统启动")
    
    try:
        # 1. 初始化预测器
        logger.info("初始化天气增强预测器...")
        predictor = WeatherEnhancedPredictor()
        
        # 2. 加载销量数据
        sales_data = load_sales_data()
        logger.info(f"销量数据加载完成: {len(sales_data)}条记录，覆盖{sales_data['city'].nunique()}个城市")
        
        # 3. 获取天气数据
        print("\n📡 获取天气数据...")
        weather_data = predictor.get_all_cities_weather(days=7)
        print_weather_summary(weather_data)
        
        # 4. 进行预测
        print("\n🔮 进行天气增强销量预测...")
        predictions = predictor.predict_with_weather(sales_data, forecast_days=7)
        
        # 5. 生成报告
        print("\n📊 生成预测报告...")
        report = predictor.generate_comprehensive_report()
        
        # 6. 显示结果
        print("\n" + "=" * 60)
        print("🎯 天气增强销量预测报告")
        print("=" * 60)
        print(f"📅 预测时间: {report['report_time']}")
        print(f"🏙️  预测城市: {report['cities_count']}个")
        print(f"📈 预测总销量: {report['total_forecast']['total_sales']:,.2f}kg")
        print(f"📊 日均销量: {report['total_forecast']['daily_average']:,.2f}kg")
        
        if 'weather_impact_range' in report['total_forecast']:
            impact_range = report['total_forecast']['weather_impact_range']
            print(f"🌤️  天气影响系数范围: {impact_range[0]:.3f} - {impact_range[1]:.3f}")
        
        print("\n📋 各城市预测详情:")
        print("-" * 80)
        print(f"{'城市':<8} {'总销量(kg)':<12} {'日均(kg)':<10} {'天气影响':<8} {'天气摘要':<20}")
        print("-" * 80)
        
        for city, summary in report['cities_summary'].items():
            total_sales = summary['total_forecast_sales']
            daily_avg = summary['daily_average_sales']
            weather_impact = summary['weather_impact_factor']
            weather_desc = summary['weather_summary'][:18] + '...' if len(summary['weather_summary']) > 18 else summary['weather_summary']
            
            print(f"{city:<8} {total_sales:>10,.2f} {daily_avg:>8,.2f} {weather_impact:>6.3f}   {weather_desc:<20}")
        
        # 7. 保存结果
        print("\n💾 保存预测结果...")
        csv_file, json_file = save_detailed_results(predictor)
        
        print(f"\n✅ 预测完成！结果已保存:")
        print(f"   📄 CSV文件: {csv_file}")
        print(f"   📋 报告文件: {json_file}")
        print(f"   📝 日志文件: {log_file}")
        
        # 8. 提供下一步建议
        print("\n💡 下一步建议:")
        print("   1. 查看详细的CSV预测结果")
        print("   2. 根据天气影响调整库存策略")
        print("   3. 关注天气变化，及时更新预测")
        
        logger.info("天气增强销量预测系统运行完成")
        return True
        
    except KeyboardInterrupt:
        print("\n⚠️  用户中断操作")
        logger.info("用户中断操作")
        return False
        
    except Exception as e:
        print(f"\n❌ 系统运行出错: {e}")
        logger.error(f"系统运行出错: {e}", exc_info=True)
        return False


if __name__ == '__main__':
    success = main()
    
    if success:
        print("\n🎉 天气增强销量预测系统运行成功！")
    else:
        print("\n💥 天气增强销量预测系统运行失败！")
    
    sys.exit(0 if success else 1)