# -*- coding: utf-8 -*-
"""增强的销量预测流水线

整合所有改进功能：
- 增强数据处理器
- Prophet+XGBoost混合模型
- 自适应超参数调优
- 完善的模型验证体系
"""

import pandas as pd
import numpy as np
import yaml
import os
import json
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Any, Optional
from loguru import logger
import warnings
warnings.filterwarnings('ignore')

# 导入自定义模块
from enhanced_data_processor import EnhancedDataProcessor
from hybrid_model import HybridProphetXGBoostModel
from advanced_hybrid_model import AdvancedHybridModel
from meta_learner import MetaLearner
from hyperparameter_optimizer import HyperparameterOptimizer
from model_validator import ModelValidator


class EnhancedSalesPredictionPipeline:
    """增强的销量预测流水线"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """初始化流水线
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.config = self._load_config()
        
        # 初始化各个组件
        self.data_processor = EnhancedDataProcessor(self.config)
        self.hybrid_model = HybridProphetXGBoostModel(self.config)
        self.advanced_hybrid_model = AdvancedHybridModel(self.config)
        self.meta_learner = MetaLearner(self.config)
        self.optimizer = HyperparameterOptimizer(self.config)
        self.validator = ModelValidator(self.config)
        
        # 多层次集成学习配置
        self.ensemble_config = self.config.get('advanced_ensemble', {})
        self.ensemble_enabled = self.ensemble_config.get('enabled', False)
        self.ensemble_strategy = self.ensemble_config.get('strategy', 'stacking')
        
        # 流水线状态
        self.pipeline_state = {
            'data_prepared': False,
            'hyperparams_optimized': False,
            'models_trained': False,
            'models_validated': False,
            'predictions_generated': False,
            'ensemble_trained': False,
            'ensemble_predictions_generated': False
        }
        
        logger.info(f"增强销量预测流水线初始化完成")
        logger.info(f"多层次集成学习: {'启用' if self.ensemble_enabled else '禁用'}")
        if self.ensemble_enabled:
            logger.info(f"集成策略: {self.ensemble_strategy}")
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            logger.info(f"配置文件加载成功: {self.config_path}")
            return config
        except Exception as e:
            logger.error(f"配置文件加载失败: {e}")
            # 返回默认配置
            return {
                'data': {
                    'sales_file': 'data/enhanced_sales_data.csv',
                    'inventory_file': 'data/enhanced_inventory_data.csv'
                },
                'prophet': {
                    'seasonality_mode': 'multiplicative',
                    'yearly_seasonality': True,
                    'weekly_seasonality': True,
                    'daily_seasonality': False
                },
                'cities': ['长沙市', '株洲市', '湘潭市', '衡阳市', '邵阳市']
            }
    
    def run_full_pipeline(self, 
                         cities: List[str] = None,
                         enable_optimization: bool = True,
                         enable_validation: bool = True,
                         forecast_days: int = 30) -> Dict[str, Any]:
        """运行完整的预测流水线
        
        Args:
            cities: 要处理的城市列表，None表示处理所有城市
            enable_optimization: 是否启用超参数优化
            enable_validation: 是否启用模型验证
            forecast_days: 预测天数
            
        Returns:
            包含所有结果的字典
        """
        start_time = datetime.now()
        logger.info("开始运行增强销量预测流水线")
        
        try:
            # 步骤1: 数据准备
            logger.info("步骤1: 数据准备")
            data_results = self._prepare_data(cities)
            self.pipeline_state['data_prepared'] = True
            
            # 步骤2: 超参数优化（可选）
            optimization_results = None
            if enable_optimization:
                logger.info("步骤2: 超参数优化")
                optimization_results = self._optimize_hyperparameters(
                    data_results, cities
                )
                self.pipeline_state['hyperparams_optimized'] = True
            
            # 步骤3: 模型训练
            logger.info("步骤3: 模型训练")
            if self.ensemble_enabled:
                # 使用多层次集成学习
                training_results = self._train_advanced_ensemble(
                    data_results, cities
                )
                self.pipeline_state['ensemble_trained'] = True
            else:
                # 使用传统混合模型
                training_results = self._train_models(
                    data_results, cities, optimization_results
                )
                self.pipeline_state['models_trained'] = True
            
            # 步骤4: 模型验证（可选）
            validation_results = None
            if enable_validation:
                logger.info("步骤4: 模型验证")
                validation_results = self._validate_models(
                    data_results, training_results, cities
                )
                self.pipeline_state['models_validated'] = True
            
            # 步骤5: 预测生成
            logger.info("步骤5: 预测生成")
            if self.ensemble_enabled:
                # 使用高级集成预测
                prediction_results = self._generate_advanced_predictions(
                    data_results, training_results, cities, forecast_days
                )
                self.pipeline_state['ensemble_predictions_generated'] = True
            else:
                # 使用传统预测
                prediction_results = self._generate_predictions(
                    data_results, training_results, cities, forecast_days
                )
                self.pipeline_state['predictions_generated'] = True
            
            # 步骤6: 结果保存和报告
            logger.info("步骤6: 结果保存和报告")
            report_results = self._save_results_and_generate_report(
                data_results, optimization_results, training_results,
                validation_results, prediction_results
            )
            
            # 汇总所有结果
            pipeline_results = {
                'data_results': data_results,
                'optimization_results': optimization_results,
                'training_results': training_results,
                'validation_results': validation_results,
                'prediction_results': prediction_results,
                'report_results': report_results,
                'pipeline_state': self.pipeline_state,
                'execution_time': (datetime.now() - start_time).total_seconds()
            }
            
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            
            logger.info(f"流水线运行完成，总耗时: {execution_time:.2f}秒")
            logger.info(f"处理城市数量: {len(cities) if cities else len(self.config.get('cities', []))}")
            logger.info(f"超参数优化: {'启用' if enable_optimization else '禁用'}")
            logger.info(f"模型验证: {'启用' if enable_validation else '禁用'}")
            logger.info(f"多层次集成学习: {'启用' if self.ensemble_enabled else '禁用'}")
            
            return pipeline_results
            
        except Exception as e:
            logger.error(f"流水线运行失败: {e}")
            raise
    
    def _prepare_data(self, cities: List[str] = None) -> Dict[str, Any]:
        """准备数据"""
        logger.info("开始数据准备")
        
        try:
            # 加载和处理数据
            raw_data = self.data_processor.create_enhanced_sales_data()
            
            # 按城市组织数据
            processed_data = {}
            available_cities = raw_data['city'].unique()
            
            # 筛选指定城市
            target_cities = cities if cities else available_cities
            
            for city in target_cities:
                if city in available_cities:
                    city_data = raw_data[raw_data['city'] == city].copy()
                    prophet_data, regressor_columns = self.data_processor.prepare_prophet_data_enhanced(
                        city_data, city=city, include_regressors=True
                    )
                    processed_data[city] = {
                        'raw_data': city_data,
                        'prophet_data': prophet_data,
                        'regressor_columns': regressor_columns
                    }
                else:
                    logger.warning(f"城市 {city} 不在数据中")
            
            logger.info(f"数据准备完成，包含 {len(processed_data)} 个城市")
            
            return {
                'processed_data': processed_data,
                'data_summary': self._generate_data_summary(processed_data)
            }
            
        except Exception as e:
            logger.error(f"数据准备失败: {e}")
            raise
    
    def _optimize_hyperparameters(self, 
                                data_results: Dict[str, Any],
                                cities: List[str] = None) -> Dict[str, Any]:
        """超参数优化"""
        logger.info("开始超参数优化")
        
        processed_data = data_results['processed_data']
        target_cities = cities or list(processed_data.keys())
        
        # 限制优化的城市数量以节省时间
        if len(target_cities) > 3:
            target_cities = target_cities[:3]
            logger.info(f"为节省时间，仅对前3个城市进行超参数优化: {target_cities}")
        
        optimization_results = {}
        
        for city in target_cities:
            logger.info(f"优化城市 {city} 的超参数")
            
            city_data = processed_data[city]['prophet_data']
            regressor_columns = processed_data[city]['regressor_columns']
            
            try:
                best_params = self.optimizer.optimize_prophet_params(
                    city_data, city, regressor_columns
                )
                optimization_results[city] = best_params
                logger.info(f"城市 {city} 超参数优化完成")
                
            except Exception as e:
                logger.error(f"城市 {city} 超参数优化失败: {e}")
                optimization_results[city] = None
        
        logger.info(f"超参数优化完成，优化了 {len([r for r in optimization_results.values() if r])} 个城市")
        return optimization_results
    
    def _train_models(self, 
                     data_results: Dict[str, Any],
                     cities: List[str] = None,
                     optimization_results: Dict[str, Any] = None) -> Dict[str, Any]:
        """训练混合模型"""
        logger.info("开始训练混合模型")
        
        processed_data = data_results['processed_data']
        target_cities = cities or list(processed_data.keys())
        training_results = {}
        for city in target_cities:
            logger.info(f"训练城市 {city} 的混合模型")
            city_data = processed_data[city]['prophet_data']
            regressor_columns = ['promotion_intensity', 'competitor_price_ratio', 
                               'economic_index', 'supply_chain_efficiency']
            optimized_params = None
            if optimization_results and city in optimization_results:
                optimized_params = optimization_results[city]
            try:
                model_result = self.hybrid_model.train_hybrid_model(
                    city_data, city, regressor_columns, 0.2, optimized_params
                )
                training_results[city] = model_result
                model_dir = "models"
                logger.info(f"开始保存城市 {city} 的模型")
                logger.info(f"Prophet模型存在: {city in self.hybrid_model.prophet_models}")
                logger.info(f"XGBoost模型存在: {city in self.hybrid_model.xgboost_models}")
                saved_files = self.hybrid_model.save_models(city, model_dir)
                training_results[city]['saved_files'] = saved_files
                logger.info(f"城市 {city} 模型保存完成: {saved_files}")
                logger.info(f"城市 {city} 混合模型训练完成")
            except Exception as e:
                logger.error(f"城市 {city} 混合模型训练失败: {e}")
                training_results[city] = None
        logger.info(f"混合模型训练完成，训练了 {len([r for r in training_results.values() if r])} 个城市")
        return training_results
    
    def _validate_models(self, 
                        data_results: Dict[str, Any],
                        training_results: Dict[str, Any],
                        cities: List[str] = None) -> Dict[str, Any]:
        """模型验证"""
        logger.info("开始模型验证")
        processed_data = data_results['processed_data']
        target_cities = cities or list(processed_data.keys())
        validation_results = {}
        for city in target_cities:
            if city not in training_results or not training_results[city]:
                logger.warning(f"城市 {city} 没有训练结果，跳过验证")
                continue
            logger.info(f"验证城市 {city} 的模型")
            city_data = processed_data[city]['prophet_data']
            try:
                validation_result = self.validator.validate_model(
                    self.hybrid_model, city_data, city
                )
                validation_results[city] = validation_result
                logger.info(f"城市 {city} 模型验证完成")
            except Exception as e:
                logger.error(f"城市 {city} 模型验证失败: {e}")
                validation_results[city] = None
        logger.info(f"模型验证完成，验证了 {len([r for r in validation_results.values() if r])} 个城市")
        return validation_results
    
    def _generate_predictions(self, 
                            data_results: Dict[str, Any],
                            training_results: Dict[str, Any],
                            cities: List[str] = None,
                            forecast_days: int = 30) -> Dict[str, Any]:
        """生成预测"""
        logger.info(f"开始生成 {forecast_days} 天的预测")
        processed_data = data_results['processed_data']
        target_cities = cities or list(processed_data.keys())
        prediction_results = {}
        for city in target_cities:
            if city not in training_results or not training_results[city]:
                logger.warning(f"城市 {city} 没有训练结果，跳过预测")
                continue
            logger.info(f"生成城市 {city} 的预测")
            try:
                predictions = self.hybrid_model.predict_hybrid(
                    city, forecast_days
                )
                prediction_results[city] = predictions
                logger.info(f"城市 {city} 预测生成完成")
            except Exception as e:
                logger.error(f"城市 {city} 预测生成失败: {e}")
                prediction_results[city] = None
        logger.info(f"预测生成完成，生成了 {len([r for r in prediction_results.values() if r is not None])} 个城市的预测")
        return prediction_results
    
    def _save_results_and_generate_report(self, 
                                        data_results: Dict[str, Any],
                                        optimization_results: Dict[str, Any],
                                        training_results: Dict[str, Any],
                                        validation_results: Dict[str, Any],
                                        prediction_results: Dict[str, Any]) -> Dict[str, Any]:
        """保存结果并生成报告"""
        logger.info("开始保存结果并生成报告")
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        try:
            os.makedirs('output', exist_ok=True)
            predictions_file = f'output/enhanced_predictions_{timestamp}.json'
            with open(predictions_file, 'w', encoding='utf-8') as f:
                json.dump(prediction_results, f, ensure_ascii=False, indent=2, default=str)
            training_file = f'output/enhanced_training_results_{timestamp}.json'
            with open(training_file, 'w', encoding='utf-8') as f:
                json.dump(training_results, f, ensure_ascii=False, indent=2, default=str)
            report_file = f'output/enhanced_report_{timestamp}.txt'
            self._generate_comprehensive_report(
                report_file, data_results, optimization_results,
                training_results, validation_results, prediction_results
            )
            logger.info(f"结果保存完成: {predictions_file}, {training_file}, {report_file}")
            return {
                'predictions_file': predictions_file,
                'training_file': training_file,
                'report_file': report_file,
                'timestamp': timestamp
            }
        except Exception as e:
            logger.error(f"结果保存失败: {e}")
            raise
    
    def _generate_comprehensive_report(self, 
                                     report_file: str,
                                     data_results: Dict[str, Any],
                                     optimization_results: Dict[str, Any],
                                     training_results: Dict[str, Any],
                                     validation_results: Dict[str, Any],
                                     prediction_results: Dict[str, Any]):
        """生成综合报告"""
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write("增强销量预测系统 - 综合报告\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write("数据概况:\n")
            f.write("-" * 20 + "\n")
            processed_data = data_results['processed_data']
            f.write(f"处理城市数量: {len(processed_data)}\n")
            f.write(f"城市列表: {', '.join(processed_data.keys())}\n\n")
            if optimization_results:
                f.write("超参数优化结果:\n")
                f.write("-" * 20 + "\n")
                for city, params in optimization_results.items():
                    if params:
                        f.write(f"{city}: 优化成功\n")
                    else:
                        f.write(f"{city}: 优化失败\n")
                f.write("\n")
            f.write("模型训练结果:\n")
            f.write("-" * 20 + "\n")
            for city, result in training_results.items():
                if result:
                    f.write(f"{city}: 训练成功\n")
                else:
                    f.write(f"{city}: 训练失败\n")
            f.write("\n")
            if validation_results:
                f.write("模型验证结果:\n")
                f.write("-" * 20 + "\n")
                for city, result in validation_results.items():
                    if result:
                        f.write(f"{city}: 验证成功 (MAPE: {result.get('mape', 'N/A'):.2f}%)\n")
                    else:
                        f.write(f"{city}: 验证失败\n")
                f.write("\n")
            f.write("预测结果概况:\n")
            f.write("-" * 20 + "\n")
            for city, predictions in prediction_results.items():
                if predictions:
                    f.write(f"{city}: 预测成功 (预测天数: {len(predictions)})\n")
                else:
                    f.write(f"{city}: 预测失败\n")
            f.write("\n")
    
    def _generate_data_summary(self, processed_data: Dict[str, Any]) -> Dict[str, Any]:
        """生成数据摘要"""
        summary = {}
        for city, data in processed_data.items():
            prophet_data = data['prophet_data']
            summary[city] = {
                'data_points': len(prophet_data),
                'date_range': {
                    'start': prophet_data['ds'].min().strftime('%Y-%m-%d'),
                    'end': prophet_data['ds'].max().strftime('%Y-%m-%d')
                },
                'sales_stats': {
                    'mean': float(prophet_data['y'].mean()),
                    'std': float(prophet_data['y'].std()),
                    'min': float(prophet_data['y'].min()),
                    'max': float(prophet_data['y'].max())
                }
            }
        return summary
    
    def _train_advanced_ensemble(self, 
                               data_results: Dict[str, Any],
                               cities: List[str] = None) -> Dict[str, Any]:
        """训练高级集成模型"""
        logger.info("开始训练高级集成模型")
        processed_data = data_results['processed_data']
        target_cities = cities or list(processed_data.keys())
        training_results = {}
        for city in target_cities:
            logger.info(f"训练城市 {city} 的高级集成模型")
            city_data = processed_data[city]['prophet_data']
            regressor_columns = processed_data[city]['regressor_columns']
            try:
                if self.ensemble_strategy == 'stacking':
                    model_result = self.advanced_hybrid_model.train_stacking_ensemble(
                        city_data, city, regressor_columns
                    )
                elif self.ensemble_strategy == 'meta_learning':
                    model_result = self.meta_learner.train_meta_model(
                        city_data, city, regressor_columns
                    )
                else:
                    raise ValueError(f"不支持的集成策略: {self.ensemble_strategy}")
                training_results[city] = model_result
                logger.info(f"城市 {city} 高级集成模型训练完成")
            except Exception as e:
                logger.error(f"城市 {city} 高级集成模型训练失败: {e}")
                training_results[city] = None
        logger.info(f"高级集成模型训练完成，训练了 {len([r for r in training_results.values() if r])} 个城市")
        return training_results
    
    def _generate_advanced_predictions(self, 
                                     data_results: Dict[str, Any],
                                     training_results: Dict[str, Any],
                                     cities: List[str] = None,
                                     forecast_days: int = 30) -> Dict[str, Any]:
        """生成高级集成预测"""
        logger.info(f"开始生成高级集成预测 ({forecast_days} 天)")
        processed_data = data_results['processed_data']
        target_cities = cities or list(processed_data.keys())
        prediction_results = {}
        for city in target_cities:
            if city not in training_results or not training_results[city]:
                logger.warning(f"城市 {city} 没有训练结果，跳过预测")
                continue
            logger.info(f"生成城市 {city} 的高级集成预测")
            try:
                if self.ensemble_strategy == 'stacking':
                    predictions = self.advanced_hybrid_model.predict_stacking(
                        city, forecast_days
                    )
                elif self.ensemble_strategy == 'meta_learning':
                    predictions = self.meta_learner.predict_meta(
                        city, forecast_days
                    )
                else:
                    raise ValueError(f"不支持的集成策略: {self.ensemble_strategy}")
                prediction_results[city] = predictions
                logger.info(f"城市 {city} 高级集成预测生成完成")
            except Exception as e:
                logger.error(f"城市 {city} 高级集成预测生成失败: {e}")
                prediction_results[city] = None
        logger.info(f"高级集成预测生成完成，生成了 {len([r for r in prediction_results.values() if r is not None])} 个城市的预测")
        return prediction_results
    
    def get_pipeline_status(self) -> Dict[str, Any]:
        """获取流水线状态"""
        return {
            'pipeline_state': self.pipeline_state.copy(),
            'ensemble_enabled': self.ensemble_enabled,
            'ensemble_strategy': self.ensemble_strategy if self.ensemble_enabled else None,
            'config_loaded': bool(self.config),
            'components_initialized': {
                'data_processor': self.data_processor is not None,
                'hybrid_model': self.hybrid_model is not None,
                'advanced_hybrid_model': self.advanced_hybrid_model is not None,
                'meta_learner': self.meta_learner is not None,
                'optimizer': self.optimizer is not None,
                'validator': self.validator is not None
            }
        }
    def reset_pipeline_state(self):
        """重置流水线状态"""
        self.pipeline_state = {
            'data_prepared': False,
            'hyperparams_optimized': False,
            'models_trained': False,
            'models_validated': False,
            'predictions_generated': False,
            'ensemble_trained': False,
            'ensemble_predictions_generated': False
        }
        logger.info("流水线状态已重置")
if __name__ == "__main__":
    pipeline = EnhancedSalesPredictionPipeline()
    cities = ['长沙市', '株洲市', '湘潭市']
    results = pipeline.run_full_pipeline(
        cities=cities,
        enable_optimization=True,
        enable_validation=True,
        forecast_days=30
    )
    print("流水线运行完成！")
    print(f"处理城市: {cities}")
    print(f"执行时间: {results['execution_time']:.2f}秒")