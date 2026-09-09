#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
大米销量预测与调配优化系统 - GUI启动脚本

启动图形用户界面

使用方法:
    python run_gui.py

功能特性:
- 工业风格的现代化界面设计
- 实时销量预测和库存优化
- 交互式图表和数据可视化
- 详细的分析报告生成
- 历史结果加载和导出功能
"""

import sys
import os

# 添加src目录到Python路径
src_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

try:
    # 从src目录下的gui_app模块导入main函数
    from src.gui_app import main
    
    if __name__ == '__main__':
        print("="*60)
        print("🏭 大米销量预测与调配优化系统")
        print("基于Prophet模型的销量预测与库存优化解决方案")
        print("="*60)
        print("正在启动GUI界面...")
        print("")
        
        # 启动GUI应用
        main()
        
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保所有依赖包已正确安装")
    sys.exit(1)
except Exception as e:
    print(f"启动失败: {e}")
    sys.exit(1)