"""大米销量预测与调配优化主程序

整合数据处理、Prophet预测、天气服务、库存管理和调配优化功能
"""

import os
import sys
import yaml
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from loguru import logger
import argparse
import json

# 添加src目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_processor import DataProcessor
from prophet_model import SalesProphetModel
from weather_service import WeatherService
from inventory_manager import InventoryManager
from optimizer import AllocationOptimizer
from optimized_model_loader import OptimizedModelLoader
import time
from monitoring import (
    start_metrics_server,
    inc_pipeline_run,
    observe_prediction,
    observe_optimization,
    system_health,
    inc_shortage,
)
try:
    from storage import save_full_result
except Exception:
    save_full_result = None


class RiceSalesPredictionSystem:
    """大米销量预测与调配系统"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """初始化系统
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.config = self._load_config()
        
        # 配置日志
        self._setup_logging()
        
        # 初始化各个模块
        self.data_processor = DataProcessor(self.config_path)
        self.prophet_model = SalesProphetModel(self.config)
        self.weather_service = WeatherService(self.config)
        self.inventory_manager = InventoryManager(self.config)
        self.optimizer = AllocationOptimizer(self.config)
        
        # 初始化优化模型加载器
        self.optimized_loader = OptimizedModelLoader(config=self.config)
        
        # 天气数据使用控制
        self.use_weather = True

        # 启动Prometheus指标服务（默认端口8001）
        try:
            start_metrics_server(port=8001)
            system_health.set(1)
        except Exception as _:
            # 指标服务失败不影响主流程
            pass

        logger.info("大米销量预测与调配系统初始化完成")
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            return config
        except Exception as e:
            logger.error(f"加载配置文件失败: {e}")
            # 返回默认配置
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """获取默认配置"""
        return {
            'project': {
                'name': '正大集团5kg大米销量预测系统',
                'version': '1.0.0'
            },
            'data': {
                'sales_file': 'data/sales_data.csv',
                'inventory_file': 'data/inventory_data.csv'
            },
            'prophet': {
                'seasonality_mode': 'multiplicative',
                'yearly_seasonality': True,
                'weekly_seasonality': True,
                'daily_seasonality': False
            },
            'cities': [
                {'name': '长沙市', 'lat': 28.2282, 'lon': 112.9388},
                {'name': '株洲市', 'lat': 27.8274, 'lon': 113.1513},
                {'name': '湘潭市', 'lat': 27.8294, 'lon': 112.9441}
            ],
            'logging': {
                'level': 'INFO',
                'file': 'logs/system.log'
            }
        }
    
    def _setup_logging(self):
        """设置日志配置"""
        log_config = self.config.get('logging', {})
        log_level = log_config.get('level', 'INFO')
        log_file = log_config.get('file', 'logs/system.log')
        
        # 确保日志目录存在
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        
        # 配置loguru
        logger.remove()  # 移除默认处理器
        logger.add(
            sys.stderr,
            level=log_level,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
        )
        logger.add(
            log_file,
            level=log_level,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="30 days"
        )
    
    def run_full_prediction_and_optimization(self, 
                                           sales_data_path: Optional[str] = None,
                                           inventory_data_path: Optional[str] = None,
                                           forecast_days: int = 7) -> Dict[str, Any]:
        """运行完整的预测和优化流程
        
        Args:
            sales_data_path: 销售数据文件路径
            inventory_data_path: 库存数据文件路径
            forecast_days: 预测天数
            
        Returns:
            完整结果字典
        """
        logger.info("开始运行完整的预测和优化流程")
        
        try:
            # 1. 数据加载和预处理
            logger.info("步骤1: 数据加载和预处理")
            
            # 强制要求真实销售数据路径
            if not sales_data_path:
                sales_data_path = self.data_processor.data_config.get('sales_data_path')
            if not sales_data_path:
                raise ValueError("未配置销售数据路径，请在config.yaml的data.sales_data_path中设置或在参数中提供。")
            sales_data = self.data_processor.load_sales_data(sales_data_path)
            if sales_data.empty:
                raise ValueError(f"销售数据加载失败或为空: {sales_data_path}，请提供真实数据文件。")
            
            # 强制要求真实库存数据路径
            if not inventory_data_path:
                inventory_data_path = self.data_processor.data_config.get('inventory_data_path')
            if not inventory_data_path:
                raise ValueError("未配置库存数据路径，请在config.yaml的data.inventory_data_path中设置或在参数中提供。")
            inventory_data = self.inventory_manager.load_inventory_data(inventory_data_path)
            if inventory_data.empty:
                raise ValueError(f"库存数据加载失败或为空: {inventory_data_path}，请提供真实数据文件。")
            
            # 2. 获取天气数据
            logger.info("步骤2: 获取天气数据")
            cities = [city['name'] for city in self.config.get('cities', [])]
            weather_data = {}
            
            if self.use_weather:
                for city in cities:
                    try:
                        # 获取城市坐标
                        city_info = next((c for c in self.config.get('cities', []) if c['name'] == city), None)
                        if city_info:
                            lat, lon = city_info['lat'], city_info['lon']
                            weather_data[city] = self.weather_service.get_weather_data(city, lat, lon, forecast_days)
                        else:
                            logger.error(f"未找到{city}的坐标信息，天气数据不可用")
                            weather_data[city] = None
                        logger.info(f"{city}天气数据获取状态: {'可用' if weather_data[city] is not None else '不可用'}")
                    except Exception as e:
                        logger.warning(f"获取{city}天气数据失败: {e}")
                        weather_data[city] = None
            else:
                logger.info("天气数据功能已禁用，跳过天气数据获取")
                for city in cities:
                    weather_data[city] = None
            
            # 3. 销量预测
            logger.info("步骤3: 销量预测")
            predictions = {}
            
            for city in cities:
                try:
                    # 准备该城市的数据
                    city_data = self.data_processor.prepare_prophet_data(sales_data, city)
                    
                    if len(city_data) < 10:  # 如果数据不足，使用全部数据
                        # 准备所有城市的数据作为备用
                        all_cities_data = self.data_processor.prepare_prophet_data(sales_data, None)
                        city_data = all_cities_data.copy()
                        logger.warning(f"{city}数据不足，使用全部数据进行预测")
                    
                    # 为混合模型准备增强数据（包含回归变量）
                    enhanced_city_data = None
                    regressor_columns = []
                    try:
                        from .enhanced_data_processor import EnhancedDataProcessor
                        enhanced_processor = EnhancedDataProcessor(self.config_path)
                        # 生成增强数据
                        enhanced_sales_data = enhanced_processor.create_enhanced_sales_data(
                            days=len(city_data)
                        )
                        enhanced_city_data, regressor_columns = enhanced_processor.prepare_prophet_data_enhanced(
                            enhanced_sales_data, city, include_regressors=True
                        )
                        logger.info(f"为城市 {city} 准备了增强数据，包含回归变量: {regressor_columns}")
                    except Exception as e:
                        logger.warning(f"增强数据处理失败: {e}，使用标准数据")
                    
                    # 添加天气特征
                    weather_features = {}
                    weather_impact = 1.0
                    if self.use_weather and city in weather_data and weather_data[city] is not None:
                        weather_features = self.weather_service.extract_weather_features(weather_data[city])
                        weather_impact = self.weather_service.calculate_weather_impact(weather_features)
                        logger.info(f"{city}天气影响系数: {weather_impact:.3f}")
                    else:
                        logger.info(f"{city}未使用天气数据，影响系数设为1.0")
                    
                    # 优先使用优化模型
                    optimized_prediction = None
                    if self.optimized_loader.is_available():
                        try:
                            # 准备特征数据
                            features_data = None
                            if enhanced_city_data is not None and len(enhanced_city_data) > 0:
                                features_data = enhanced_city_data
                            
                            # 使用优化模型进行预测
                            optimized_prediction = self.optimized_loader.predict_city(city, forecast_days, features_data)
                            
                            if optimized_prediction and 'forecast' in optimized_prediction:
                                forecast_df = optimized_prediction['forecast']
                                logger.info(f"成功使用优化模型预测城市 {city}")
                            else:
                                optimized_prediction = None
                                
                        except Exception as e:
                            logger.warning(f"优化模型预测失败 {city}: {e}，回退到传统模型")
                            optimized_prediction = None
                    
                    # 如果优化模型不可用或预测失败，使用传统模型
                    if optimized_prediction is None:
                        try:
                            _pred_start = time.time()
                            from hybrid_model import HybridProphetXGBoostModel
                            hybrid_model = HybridProphetXGBoostModel(self.config)
                            
                            # 尝试加载预训练模型
                            model_loaded = hybrid_model.load_models(city, "models")
                            
                            if model_loaded and enhanced_city_data is not None and len(enhanced_city_data) > 0:
                                logger.info(f"成功加载城市 {city} 的预训练混合模型")
                                # 使用预训练模型进行预测，传入增强数据
                                forecast_result = hybrid_model.predict_hybrid(city, forecast_days, enhanced_city_data)
                                forecast_df = forecast_result[['ds', 'yhat_hybrid']].rename(columns={'yhat_hybrid': 'yhat'})
                            else:
                                if not model_loaded:
                                    logger.warning(f"城市 {city} 的预训练模型不存在，使用传统Prophet模型")
                                else:
                                    logger.warning(f"城市 {city} 增强数据准备失败，使用传统Prophet模型")
                                # 回退到传统Prophet模型
                                model = SalesProphetModel(self.config)
                                model.create_model()
                                model.train_model(city_data, city)
                                # 获取天气影响系数
                                weather_impact = weather_features.get(city, {}).get('impact_factor', 1.0)
                                forecast_df = model.predict(city, forecast_days, weather_impact=weather_impact)
                            observe_prediction(city, time.time() - _pred_start)
                            
                        except Exception as model_error:
                            logger.warning(f"混合模型加载失败: {model_error}，使用传统Prophet模型")
                            # 回退到传统Prophet模型
                            _pred_start = time.time()
                            model = SalesProphetModel(self.config)
                            model.create_model()
                            model.train_model(city_data, city)
                            # 获取天气影响系数
                            weather_impact = weather_features.get(city, {}).get('impact_factor', 1.0)
                            forecast_df = model.predict(city, forecast_days, weather_impact=weather_impact)
                            observe_prediction(city, time.time() - _pred_start)
                    total_forecast = forecast_df['yhat'].sum()
                    daily_average = forecast_df['yhat'].mean()
                    
                    predictions[city] = {
                        'forecast': forecast_df,
                        'total_forecast': total_forecast,
                        'daily_average': daily_average
                    }
                    
                    logger.info(f"{city}预测完成，未来{forecast_days}天预计销量: {total_forecast:.0f}kg")
                    
                except Exception as e:
                    logger.error(f"{city}预测失败: {e}")
                    # 使用简单的平均值作为备用预测
                    city_sales_data = sales_data[sales_data['city'] == city]['sales_volume']
                    avg_daily_sales = city_sales_data.mean() if not city_sales_data.empty else sales_data['sales_volume'].mean()
                    
                    predictions[city] = {
                        'forecast': pd.DataFrame({
                            'ds': pd.date_range(start=datetime.now().date() + timedelta(days=1), periods=forecast_days),
                            'yhat': [avg_daily_sales] * forecast_days
                        }),
                        'total_forecast': avg_daily_sales * forecast_days,
                        'daily_average': avg_daily_sales
                    }
            
            # 4. 库存分析
            logger.info("步骤4: 库存分析")
            current_inventory = {}
            warehouse_capacity = {}
            
            missing_inventory_cities = []
            for city in cities:
                city_inventory = inventory_data[inventory_data['city'] == city]
                if not city_inventory.empty:
                    current_inventory[city] = city_inventory['current_inventory'].iloc[0]
                    warehouse_capacity[city] = city_inventory['warehouse_capacity'].iloc[0]
                else:
                    missing_inventory_cities.append(city)

            if missing_inventory_cities:
                raise ValueError(
                    f"库存数据缺少以下城市: {', '.join(missing_inventory_cities)}。请在库存数据文件中补充对应城市的current_inventory与warehouse_capacity。"
                )
            
            # 5. 调配优化
            logger.info("步骤5: 调配优化")
            forecast_demand = {city: pred['total_forecast'] for city, pred in predictions.items()}
            _opt_start = time.time()
            optimization_result = self.optimizer.optimize_allocation(
                current_inventory=current_inventory,
                forecast_demand=forecast_demand,
                warehouse_capacity=warehouse_capacity,
                days=forecast_days
            )
            observe_optimization(time.time() - _opt_start)
            # 记录缺货告警
            try:
                shortages = optimization_result.get('allocation_plan', {}).get('shortages', {})
                for s_city in shortages.keys():
                    inc_shortage(s_city, severity='critical')
            except Exception:
                pass
            
            # 6. 生成综合报告
            logger.info("步骤6: 生成综合报告")
            comprehensive_report = self._generate_comprehensive_report(
                predictions=predictions,
                current_inventory=current_inventory,
                optimization_result=optimization_result,
                weather_data=weather_data,
                forecast_days=forecast_days
            )
            
            # 7. 保存结果
            self._save_results(
                predictions=predictions,
                optimization_result=optimization_result,
                comprehensive_report=comprehensive_report,
                forecast_days=forecast_days,
                sales_data_path=sales_data_path,
                inventory_data_path=inventory_data_path,
            )
            
            logger.info("完整预测和优化流程执行完成")
            inc_pipeline_run('success')
            system_health.set(1)
            
            return {
                'status': 'success',
                'predictions': predictions,
                'current_inventory': current_inventory,
                'optimization_result': optimization_result,
                'comprehensive_report': comprehensive_report,
                'weather_data': weather_data
            }
            
        except Exception as e:
            logger.error(f"预测和优化流程执行失败: {e}")
            inc_pipeline_run('error')
            system_health.set(0)
            return {
                'status': 'error',
                'message': str(e),
                'predictions': {},
                'optimization_result': {},
                'comprehensive_report': ''
            }
    
    def _generate_comprehensive_report(self, 
                                     predictions: Dict,
                                     current_inventory: Dict,
                                     optimization_result: Dict,
                                     weather_data: Dict,
                                     forecast_days: int) -> str:
        """生成综合报告"""
        report = []
        report.append("=" * 80)
        report.append("正大集团5kg大米销量预测与调配优化综合报告")
        report.append("=" * 80)
        report.append(f"报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"预测周期: 未来{forecast_days}天")
        report.append("")
        
        # 销量预测摘要
        report.append("一、销量预测摘要")
        report.append("-" * 40)
        total_forecast = 0
        for city, pred in predictions.items():
            if pred and 'total_forecast' in pred:
                forecast_amount = pred['total_forecast']
                daily_avg = pred['daily_average']
                total_forecast += forecast_amount
                report.append(f"{city:8s}: {forecast_amount:8.0f}kg (日均: {daily_avg:6.0f}kg)")
            else:
                report.append(f"{city:8s}: 预测失败")
        
        report.append(f"{'总计':8s}: {total_forecast:8.0f}kg")
        report.append("")
        
        # 库存状态
        report.append("二、当前库存状态")
        report.append("-" * 40)
        total_inventory = 0
        for city, stock in current_inventory.items():
            total_inventory += stock
            if city in predictions and predictions[city] and 'total_forecast' in predictions[city]:
                forecast_amount = predictions[city]['total_forecast']
                coverage_days = stock / (forecast_amount / forecast_days) if forecast_amount > 0 else float('inf')
                report.append(f"{city:8s}: {stock:8.0f}kg (可覆盖: {coverage_days:4.1f}天)")
            else:
                report.append(f"{city:8s}: {stock:8.0f}kg (预测数据缺失)")
        
        report.append(f"{'总计':8s}: {total_inventory:8.0f}kg")
        report.append("")
        
        # 调配优化结果
        if optimization_result['status'] == 'optimal':
            report.append("三、调配优化方案")
            report.append("-" * 40)
            
            allocation_plan = optimization_result['allocation_plan']
            if allocation_plan['transfers']:
                report.append("调配计划:")
                for i, transfer in enumerate(allocation_plan['transfers'], 1):
                    report.append(
                        f"  {i}. {transfer['from_city']} → {transfer['to_city']}: "
                        f"{transfer['quantity']:,.0f}kg "
                        f"(成本: ¥{transfer['transport_cost']:,.2f})"
                    )
            else:
                report.append("无需调配")
            
            report.append("")
            report.append("成本分析:")
            cost_breakdown = optimization_result['cost_breakdown']
            report.append(f"  运输成本: ¥{cost_breakdown['transport_cost']:,.2f}")
            report.append(f"  库存成本: ¥{cost_breakdown['holding_cost']:,.2f}")
            report.append(f"  缺货成本: ¥{cost_breakdown['shortage_cost']:,.2f}")
            report.append(f"  总成本:   ¥{cost_breakdown['total_cost']:,.2f}")
            
            if allocation_plan['shortages']:
                report.append("")
                report.append("缺货预警:")
                for city, shortage in allocation_plan['shortages'].items():
                    report.append(f"  {city}: 缺货 {shortage:,.0f}kg")
        else:
            report.append("三、调配优化失败")
            report.append("-" * 40)
            report.append(f"失败原因: {optimization_result.get('message', '未知错误')}")
        
        report.append("")
        
        # 天气影响分析
        report.append("四、天气影响分析")
        report.append("-" * 40)
        for city, weather in weather_data.items():
            if weather is not None and isinstance(weather, dict) and len(weather) > 0:
                # 如果weather是非空字典，尝试处理
                avg_temp = weather.get('temperature', [25.0])
                if isinstance(avg_temp, list) and len(avg_temp) > 0:
                    avg_temp = sum(avg_temp) / len(avg_temp)
                else:
                    avg_temp = 25.0
                humidity = weather.get('humidity', [])
                rain_days = len([h for h in humidity if h > 80]) if isinstance(humidity, list) else 0
                report.append(f"{city}: 平均气温 {avg_temp:.1f}°C, 高湿度天数 {rain_days}天")
            else:
                report.append(f"{city}: 天气数据不可用")
        
        report.append("")
        
        # 建议和注意事项
        report.append("五、建议和注意事项")
        report.append("-" * 40)
        
        # 基于结果生成建议
        suggestions = self._generate_suggestions(predictions, current_inventory, optimization_result)
        for suggestion in suggestions:
            report.append(f"• {suggestion}")
        
        report.append("")
        report.append("=" * 80)
        
        return "\n".join(report)
    
    def _generate_suggestions(self, predictions: Dict, current_inventory: Dict, optimization_result: Dict) -> List[str]:
        """生成建议"""
        suggestions = []
        
        # 检查库存覆盖天数
        for city, stock in current_inventory.items():
            if city in predictions and predictions[city] and 'total_forecast' in predictions[city]:
                forecast_amount = predictions[city]['total_forecast']
                if forecast_amount > 0:
                    coverage_days = stock / (forecast_amount / 7)
                    if coverage_days < 3:
                        suggestions.append(f"{city}库存不足，建议紧急补货")
                    elif coverage_days > 10:
                        suggestions.append(f"{city}库存充足，可考虑向其他城市调配")
        
        # 检查调配成本
        if optimization_result['status'] == 'optimal':
            cost_breakdown = optimization_result['cost_breakdown']
            if cost_breakdown['shortage_cost'] > cost_breakdown['transport_cost']:
                suggestions.append("缺货成本较高，建议增加调配以减少缺货")
            
            if cost_breakdown['transport_cost'] > 1000:
                suggestions.append("运输成本较高，建议优化调配路线或增加区域库存")
        
        # 检查缺货情况
        if optimization_result['status'] == 'optimal':
            shortages = optimization_result['allocation_plan']['shortages']
            if shortages:
                suggestions.append("存在缺货风险，建议提前采购或从其他区域紧急调配")
        
        if not suggestions:
            suggestions.append("当前库存和调配方案合理，建议按计划执行")
        
        return suggestions
    
    def _save_results(self, predictions: Dict, optimization_result: Dict, comprehensive_report: str,
                      forecast_days: Optional[int] = None,
                      sales_data_path: Optional[str] = None,
                      inventory_data_path: Optional[str] = None):
        """保存结果到文件"""
        try:
            # 确保输出目录存在
            os.makedirs('output', exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # 保存预测结果
            predictions_file = f'output/predictions_{timestamp}.json'
            with open(predictions_file, 'w', encoding='utf-8') as f:
                # 转换DataFrame为可序列化格式
                serializable_predictions = {}
                for city, pred in predictions.items():
                    serializable_predictions[city] = {
                        'total_forecast': pred['total_forecast'],
                        'daily_average': pred['daily_average'],
                        'forecast_data': pred['forecast'][['ds', 'yhat']].to_dict('records')
                    }
                json.dump(serializable_predictions, f, ensure_ascii=False, indent=2, default=str)
            
            # 保存调配方案
            if optimization_result['status'] == 'optimal':
                allocation_file = f'output/allocation_plan_{timestamp}.csv'
                self.optimizer.save_allocation_plan(optimization_result, allocation_file)
            
            # 保存综合报告
            report_file = f'output/comprehensive_report_{timestamp}.txt'
            with open(report_file, 'w', encoding='utf-8') as f:
                f.write(comprehensive_report)
            
            # 写入数据库（若启用且存储模块可用）
            try:
                if save_full_result:
                    run_id = save_full_result(
                        self.config,
                        predictions=predictions,
                        optimization_result=optimization_result,
                        sales_data_path=sales_data_path,
                        inventory_data_path=inventory_data_path,
                        forecast_days=forecast_days,
                    )
                    if run_id:
                        logger.info(f"结果已写入数据库，run_id={run_id}")
                else:
                    logger.debug("存储模块未加载，跳过数据库写入")
            except Exception as _db_err:
                logger.warning(f"数据库写入失败，已忽略：{_db_err}")

            logger.info(f"结果已保存到output目录，时间戳: {timestamp}")
            
        except Exception as e:
            logger.error(f"保存结果失败: {e}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='正大集团5kg大米销量预测与调配优化系统')
    parser.add_argument('--config', '-c', default='config.yaml', help='配置文件路径')
    parser.add_argument('--sales-data', '-s', help='销售数据文件路径')
    parser.add_argument('--inventory-data', '-i', help='库存数据文件路径')
    parser.add_argument('--forecast-days', '-d', type=int, default=7, help='预测天数')
    parser.add_argument('--output-dir', '-o', default='output', help='输出目录')
    
    args = parser.parse_args()
    
    try:
        # 初始化系统
        system = RiceSalesPredictionSystem(args.config)
        
        # 运行预测和优化
        result = system.run_full_prediction_and_optimization(
            sales_data_path=args.sales_data,
            inventory_data_path=args.inventory_data,
            forecast_days=args.forecast_days
        )
        
        if result['status'] == 'success':
            print("\n" + "=" * 60)
            print("预测和优化完成！")
            print("=" * 60)
            print(result['comprehensive_report'])
            print("\n详细结果已保存到output目录")
        else:
            print(f"执行失败: {result['message']}")
            return 1
            
    except Exception as e:
        print(f"系统执行错误: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())