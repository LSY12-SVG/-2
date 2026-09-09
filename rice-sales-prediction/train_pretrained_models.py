#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
预训练混合模型训练脚本

为湖南省14个城市训练预训练的Prophet+XGBoost混合模型
"""

import os
import sys
import yaml
import json
import pandas as pd
from datetime import datetime
from loguru import logger
from typing import List, Dict, Any

# 添加src目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from enhanced_data_processor import EnhancedDataProcessor
from hybrid_model import HybridProphetXGBoostModel
from src.hyperparameter_optimizer import HyperparameterOptimizer


class PretrainedModelTrainer:
    """预训练模型训练器"""
    
    def __init__(self, config_path: str = "config.yaml"):
        """初始化训练器
        
        Args:
            config_path: 配置文件路径
        """
        self.config_path = config_path
        self.config = self._load_config()
        
        # 初始化组件
        self.data_processor = EnhancedDataProcessor(self.config_path)
        self.hybrid_model = HybridProphetXGBoostModel(self.config)
        self.optimizer = HyperparameterOptimizer(self.config)
        
        # 获取城市列表
        self.cities = [city['name'] for city in self.config.get('cities', [])]
        
        logger.info(f"预训练模型训练器初始化完成，将为 {len(self.cities)} 个城市训练模型")
        logger.info(f"城市列表: {', '.join(self.cities)}")
    
    def _load_config(self) -> Dict[str, Any]:
        """加载配置文件"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            logger.info(f"配置文件加载成功: {self.config_path}")
            return config
        except Exception as e:
            logger.error(f"配置文件加载失败: {e}")
            raise
    
    def prepare_training_data(self) -> Dict[str, pd.DataFrame]:
        """准备所有城市的训练数据
        
        Returns:
            城市训练数据字典
        """
        logger.info("开始准备训练数据")
        
        # 加载原始数据
        data_path = "data/enhanced_sales_data.csv"  # 使用固定路径
        logger.info(f"加载数据文件: {data_path}")
        
        try:
            raw_data = pd.read_csv(data_path)
            logger.info(f"原始数据形状: {raw_data.shape}")
            logger.info(f"数据列: {list(raw_data.columns)}")
            
            # 处理增强数据
            training_data = {}
            for city in self.cities:
                # 筛选城市数据
                city_raw_data = raw_data[raw_data['city'] == city].copy()
                if city_raw_data.empty:
                    logger.warning(f"城市 {city} 没有原始数据")
                    continue
                
                # 准备Prophet格式数据
                prophet_data, regressor_columns = self.data_processor.prepare_prophet_data_enhanced(
                    city_raw_data, city=city, include_regressors=True
                )
                
                if not prophet_data.empty:
                    training_data[city] = prophet_data
                    logger.info(f"城市 {city} 训练数据准备完成，数据量: {len(training_data[city])}")
                else:
                    logger.warning(f"城市 {city} 没有可用的训练数据")
            
            logger.info(f"训练数据准备完成，共 {len(training_data)} 个城市")
            return training_data
            
        except Exception as e:
            logger.error(f"训练数据准备失败: {e}")
            raise
    
    def optimize_hyperparameters(self, training_data: Dict[str, pd.DataFrame], 
                               enable_optimization: bool = True) -> Dict[str, Any]:
        """优化超参数
        
        Args:
            training_data: 训练数据
            enable_optimization: 是否启用优化
            
        Returns:
            优化结果
        """
        if not enable_optimization:
            logger.info("跳过超参数优化")
            return {}
        
        logger.info("开始超参数优化")
        optimization_results = {}
        
        regressor_columns = ['promotion_intensity', 'competitor_price_ratio', 
                           'economic_index', 'supply_chain_efficiency']
        
        for city in self.cities:
            if city not in training_data:
                logger.warning(f"城市 {city} 没有训练数据，跳过优化")
                continue
            
            logger.info(f"优化城市 {city} 的超参数")
            try:
                city_data = training_data[city]
                result = self.optimizer.optimize_hybrid_model(
                    city_data, regressor_columns
                )
                optimization_results[city] = result
                logger.info(f"城市 {city} 超参数优化完成")
                
            except Exception as e:
                logger.error(f"城市 {city} 超参数优化失败: {e}")
                optimization_results[city] = None
        
        logger.info(f"超参数优化完成，成功优化 {len([r for r in optimization_results.values() if r])} 个城市")
        return optimization_results
    
    def train_all_models(self, training_data: Dict[str, pd.DataFrame],
                        optimization_results: Dict[str, Any] = None) -> Dict[str, Any]:
        """训练所有城市的混合模型
        
        Args:
            training_data: 训练数据
            optimization_results: 优化结果
            
        Returns:
            训练结果
        """
        logger.info("开始训练所有城市的混合模型")
        
        training_results = {}
        regressor_columns = ['promotion_intensity', 'competitor_price_ratio', 
                           'economic_index', 'supply_chain_efficiency']
        
        for city in self.cities:
            if city not in training_data:
                logger.warning(f"城市 {city} 没有训练数据，跳过训练")
                training_results[city] = None
                continue
            
            logger.info(f"训练城市 {city} 的混合模型")
            try:
                city_data = training_data[city]
                
                # 获取优化后的参数
                optimized_params = None
                if optimization_results and city in optimization_results:
                    optimized_params = optimization_results[city]
                
                # 训练混合模型
                result = self.hybrid_model.train_hybrid_model(
                    city_data, city, regressor_columns, 0.2, optimized_params
                )
                
                # 保存模型
                model_dir = "models"
                os.makedirs(model_dir, exist_ok=True)
                
                logger.info(f"保存城市 {city} 的模型")
                saved_files = self.hybrid_model.save_models(city, model_dir)
                result['saved_files'] = saved_files
                
                training_results[city] = result
                logger.info(f"城市 {city} 混合模型训练和保存完成")
                
                # 打印训练结果摘要
                if 'hybrid_metrics' in result:
                    metrics = result['hybrid_metrics']
                    logger.info(f"城市 {city} 训练结果 - MAPE: {metrics.get('mape', 0):.4f}, "
                              f"MAE: {metrics.get('mae', 0):.2f}, RMSE: {metrics.get('rmse', 0):.2f}")
                
            except Exception as e:
                logger.error(f"城市 {city} 混合模型训练失败: {e}")
                import traceback
                logger.error(f"错误堆栈: {traceback.format_exc()}")
                training_results[city] = {'error': str(e), 'training_failed': True}
        
        # 统计训练结果
        successful_cities = [city for city, result in training_results.items() 
                           if result and not result.get('training_failed', False)]
        failed_cities = [city for city, result in training_results.items() 
                        if not result or result.get('training_failed', False)]
        
        logger.info(f"混合模型训练完成")
        logger.info(f"成功训练: {len(successful_cities)} 个城市 - {', '.join(successful_cities)}")
        if failed_cities:
            logger.warning(f"训练失败: {len(failed_cities)} 个城市 - {', '.join(failed_cities)}")
        
        return training_results
    
    def validate_models(self, training_results: Dict[str, Any]) -> Dict[str, Any]:
        """验证训练的模型
        
        Args:
            training_results: 训练结果
            
        Returns:
            验证结果
        """
        logger.info("开始验证训练的模型")
        
        validation_results = {}
        model_dir = "models"
        
        for city in self.cities:
            if city not in training_results or not training_results[city]:
                logger.warning(f"城市 {city} 没有训练结果，跳过验证")
                continue
            
            if training_results[city].get('training_failed', False):
                logger.warning(f"城市 {city} 训练失败，跳过验证")
                continue
            
            logger.info(f"验证城市 {city} 的模型")
            try:
                # 检查模型文件是否存在
                expected_files = [
                    f"prophet_{city}.pkl",
                    f"xgboost_{city}.pkl",
                    f"scaler_{city}.pkl",
                    f"ensemble_weights_{city}.pkl",
                    f"feature_names_{city}.pkl"
                ]
                
                missing_files = []
                existing_files = []
                
                for file_name in expected_files:
                    file_path = os.path.join(model_dir, file_name)
                    if os.path.exists(file_path):
                        existing_files.append(file_name)
                        logger.debug(f"模型文件存在: {file_path}")
                    else:
                        missing_files.append(file_name)
                        logger.warning(f"模型文件缺失: {file_path}")
                
                validation_results[city] = {
                    'model_files_complete': len(missing_files) == 0,
                    'existing_files': existing_files,
                    'missing_files': missing_files,
                    'training_metrics': training_results[city].get('hybrid_metrics', {})
                }
                
                if len(missing_files) == 0:
                    logger.info(f"城市 {city} 模型验证通过，所有文件完整")
                else:
                    logger.error(f"城市 {city} 模型验证失败，缺失文件: {missing_files}")
                
            except Exception as e:
                logger.error(f"城市 {city} 模型验证失败: {e}")
                validation_results[city] = {'validation_failed': True, 'error': str(e)}
        
        # 统计验证结果
        valid_models = [city for city, result in validation_results.items() 
                       if result.get('model_files_complete', False)]
        invalid_models = [city for city, result in validation_results.items() 
                         if not result.get('model_files_complete', False)]
        
        logger.info(f"模型验证完成")
        logger.info(f"验证通过: {len(valid_models)} 个城市 - {', '.join(valid_models)}")
        if invalid_models:
            logger.warning(f"验证失败: {len(invalid_models)} 个城市 - {', '.join(invalid_models)}")
        
        return validation_results
    
    def run_training_pipeline(self, enable_optimization: bool = True, 
                            enable_validation: bool = True) -> Dict[str, Any]:
        """运行完整的训练流水线
        
        Args:
            enable_optimization: 是否启用超参数优化
            enable_validation: 是否启用模型验证
            
        Returns:
            完整的训练结果
        """
        start_time = datetime.now()
        logger.info("开始运行预训练模型训练流水线")
        logger.info(f"超参数优化: {'启用' if enable_optimization else '禁用'}")
        logger.info(f"模型验证: {'启用' if enable_validation else '禁用'}")
        
        try:
            # 步骤1: 准备训练数据
            logger.info("步骤1: 准备训练数据")
            training_data = self.prepare_training_data()
            
            # 步骤2: 超参数优化（可选）
            optimization_results = None
            if enable_optimization:
                logger.info("步骤2: 超参数优化")
                optimization_results = self.optimize_hyperparameters(
                    training_data, enable_optimization
                )
            
            # 步骤3: 训练模型
            logger.info("步骤3: 训练混合模型")
            training_results = self.train_all_models(
                training_data, optimization_results
            )
            
            # 步骤4: 验证模型（可选）
            validation_results = None
            if enable_validation:
                logger.info("步骤4: 验证模型")
                validation_results = self.validate_models(training_results)
            
            # 汇总结果
            pipeline_results = {
                'training_data': training_data,
                'optimization_results': optimization_results,
                'training_results': training_results,
                'validation_results': validation_results,
                'execution_time': (datetime.now() - start_time).total_seconds()
            }
            
            end_time = datetime.now()
            execution_time = (end_time - start_time).total_seconds()
            
            logger.info(f"预训练模型训练流水线完成，总耗时: {execution_time:.2f}秒")
            
            # 打印最终统计
            successful_cities = [city for city, result in training_results.items() 
                               if result and not result.get('training_failed', False)]
            logger.info(f"最终结果: 成功为 {len(successful_cities)}/{len(self.cities)} 个城市训练了预训练模型")
            
            # 保存训练报告
            self._save_training_report(pipeline_results)
            
            return pipeline_results
            
        except Exception as e:
            logger.error(f"训练流水线执行失败: {e}")
            import traceback
            logger.error(f"错误堆栈: {traceback.format_exc()}")
            raise
    
    def _save_training_report(self, pipeline_results: Dict[str, Any]):
        """保存训练报告
        
        Args:
            pipeline_results: 训练流水线结果
        """
        try:
            # 确保输出目录存在
            os.makedirs('output', exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            report_file = f'output/training_report_{timestamp}.json'
            
            # 构建报告数据
            report_data = {
                'timestamp': timestamp,
                'execution_time': pipeline_results.get('execution_time', 0),
                'total_cities': len(self.cities),
                'results': {}
            }
            
            # 添加每个城市的训练结果
            training_results = pipeline_results.get('training_results', {})
            for city in self.cities:
                if city in training_results and training_results[city]:
                    city_result = training_results[city]
                    if not city_result.get('training_failed', False):
                        # 提取关键指标
                        metrics = city_result.get('hybrid_metrics', {})
                        report_data['results'][city] = {
                            'mape': metrics.get('mape', 0),
                            'mae': metrics.get('mae', 0),
                            'rmse': metrics.get('rmse', 0),
                            'r2': metrics.get('r2', 0),
                            'prophet_weight': city_result.get('ensemble_weights', {}).get('prophet', 0),
                            'xgboost_weight': city_result.get('ensemble_weights', {}).get('xgboost', 0),
                            'training_samples': city_result.get('training_samples', 0),
                            'validation_samples': city_result.get('validation_samples', 0),
                            'prophet_metrics': city_result.get('prophet_metrics', {}),
                            'xgboost_metrics': city_result.get('xgboost_metrics', {})
                        }
            
            # 保存报告
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, ensure_ascii=False, indent=2, default=str)
            
            logger.info(f"训练报告已保存: {report_file}")
            logger.info(f"报告包含 {len(report_data['results'])} 个城市的训练结果")
            
        except Exception as e:
            logger.error(f"保存训练报告失败: {e}")
            import traceback
            logger.error(f"错误堆栈: {traceback.format_exc()}")


def main():
    """主函数"""
    # 配置日志
    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level="INFO"
    )
    logger.add(
        "logs/pretrained_training_{time}.log",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        level="DEBUG",
        rotation="10 MB"
    )
    
    try:
        # 创建训练器
        trainer = PretrainedModelTrainer()
        
        # 运行训练流水线
        results = trainer.run_training_pipeline(
            enable_optimization=True,  # 启用超参数优化
            enable_validation=True     # 启用模型验证
        )
        
        logger.info("预训练模型训练完成！")
        logger.info("可以在models目录中找到训练好的模型文件")
        
    except Exception as e:
        logger.error(f"训练过程发生错误: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()