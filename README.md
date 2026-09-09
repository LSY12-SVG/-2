# 大米销量预测与调配优化系统

基于Prophet模型的湖南省大米销量预测和调配优化系统

## 项目概述

本系统旨在根据5kg大米产品在湖南省各市的历史销售数据，结合节假日、天气等外部因素，使用Facebook Prophet模型预测未来7天的销量，并基于预测结果和库存情况生成最优的调配方案。

## 主要功能

1. **销量预测**：使用Prophet模型预测未来7天各市的大米销量
2. **外部因素集成**：考虑节假日、天气等因素对销量的影响
3. **库存管理**：实时跟踪各地仓库的库存情况
4. **调配优化**：基于预测结果生成最优的货物调配方案
5. **可视化分析**：提供直观的图表展示预测结果和调配方案

## 技术栈

- **预测模型**：Facebook Prophet
- **数据处理**：Pandas, NumPy
- **优化算法**：PuLP (线性规划)
- **可视化**：Matplotlib, Seaborn, Plotly
- **配置管理**：PyYAML
- **日志记录**：Loguru

## 项目结构

```
Prophet2/
├── config.yaml                    # 项目配置文件
├── requirements.txt                # Python依赖包
├── README.md                      # 项目说明文档
├── 和风天气API接入说明.md          # 天气API配置说明
├── test_weather_api.py            # 天气API测试脚本
├── data/                          # 数据文件夹
│   ├── sales_history.csv          # 历史销售数据
│   ├── inventory.csv              # 库存数据
│   ├── hunan_cities.csv           # 湖南省城市信息
│   └── holidays.csv               # 节假日数据
├── src/                           # 源代码
│   ├── __init__.py
│   ├── data_processor.py          # 数据处理模块
│   ├── prophet_model.py           # Prophet预测模型
│   ├── weather_service.py         # 天气服务（支持和风天气API）
│   ├── inventory_manager.py       # 库存管理
│   ├── optimizer.py               # 调配优化算法
│   └── main.py                   # 主程序
├── models/                        # 保存的模型文件
├── logs/                          # 日志文件
├── tests/                         # 测试文件
└── notebooks/                     # Jupyter笔记本
```

## 安装和使用

### 1. 安装依赖

```bash
cd rice-sales-prediction
```

```bash
pip install -r requirements.txt
```

### 2. 配置设置

#### 2.1 基础配置
复制环境变量模板并填写本地配置。不要提交真实密钥。

```bash
cp ../.env.example ../.env
```

随后编辑 `config.yaml`，设置预测、库存和天气服务参数。

#### 2.2 和风天气API配置（可选但推荐）

为了获取实时天气数据提高预测准确性，建议配置和风天气API：

1. **获取API密钥**：
   - 访问 [和风天气开发者平台](https://dev.qweather.com/)
   - 注册开发者账号并创建应用
   - 获取免费的API密钥（1000次/天）

2. **配置密钥**：
   ```yaml
   weather:
     api_key: "你的和风天气API密钥"
     base_url: "https://devapi.qweather.com"
     enabled: true
   ```

3. **测试连接**：
   ```bash
   python test_weather_api.py
   ```

📖 **详细配置说明**：请参考 `和风天气API接入说明.md`

⚠️ **注意**：如果不配置API密钥，系统将自动使用模拟天气数据，不影响正常使用。

### 3. 准备数据

将历史销售数据、库存数据等放入 `data/` 文件夹中。

### 4. 运行预测

```bash
python src/main.py
```

## 数据格式要求

### 销售历史数据 (sales_history.csv)
```csv
date,city,sales_volume
2024-01-01,长沙市,1500
2024-01-01,株洲市,800
...
```

### 库存数据 (inventory.csv)
```csv
city,current_stock,warehouse_capacity
长沙市,5000,10000
株洲市,3000,8000
...
```

## 输出结果

系统将生成以下输出：

1. **预测报告**：各市未来7天的销量预测
2. **调配方案**：最优的货物调配建议
3. **可视化图表**：预测趋势和调配方案的图形化展示
4. **风险评估**：库存风险和缺货风险分析

## 注意事项

1. 确保历史数据至少包含30天的销售记录
2. 天气API需要有效的密钥才能获取天气数据
3. 调配方案基于运输成本、库存成本等参数，可在配置文件中调整

## 许可证

MIT License
