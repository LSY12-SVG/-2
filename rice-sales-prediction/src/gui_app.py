import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import threading
import json
import os
import sys
from datetime import datetime
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
import pandas as pd
from loguru import logger
try:
    from docx import Document
    from docx.shared import Inches
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False
    logger.warning("python-docx库未安装，Word导出功能不可用")

# 配置matplotlib中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.main import RiceSalesPredictionSystem
from src.weather_enhanced_predictor import WeatherEnhancedPredictor

class IndustrialTheme:
    """工业风格主题配置"""
    
    # 颜色配置
    BG_DARK = "#1e1e1e"
    BG_MEDIUM = "#2d2d2d"
    BG_LIGHT = "#3c3c3c"
    ACCENT_BLUE = "#0078d4"
    ACCENT_GREEN = "#107c10"
    ACCENT_ORANGE = "#ff8c00"
    ACCENT_RED = "#d13438"
    TEXT_PRIMARY = "#ffffff"
    TEXT_SECONDARY = "#cccccc"
    TEXT_DISABLED = "#808080"
    BORDER_COLOR = "#555555"
    
    @classmethod
    def configure_style(cls, root):
        """配置tkinter样式"""
        style = ttk.Style()
        
        # 配置主题
        style.theme_use('clam')
        
        # 配置各种组件样式
        style.configure('Title.TLabel', 
                       background=cls.BG_DARK, 
                       foreground=cls.TEXT_PRIMARY,
                       font=('Microsoft YaHei', 16, 'bold'))
        
        style.configure('Subtitle.TLabel',
                       background=cls.BG_DARK,
                       foreground=cls.TEXT_SECONDARY,
                       font=('Microsoft YaHei', 10))
        
        style.configure('Industrial.TFrame',
                       background=cls.BG_MEDIUM,
                       relief='solid',
                       borderwidth=1)
        
        style.configure('Industrial.TButton',
                       background=cls.ACCENT_BLUE,
                       foreground=cls.TEXT_PRIMARY,
                       font=('Microsoft YaHei', 10, 'bold'),
                       borderwidth=0,
                       focuscolor='none')
        
        style.map('Industrial.TButton',
                 background=[('active', '#106ebe'),
                           ('pressed', '#005a9e')])
        
        style.configure('Industrial.TEntry',
                       fieldbackground=cls.BG_LIGHT,
                       foreground=cls.TEXT_PRIMARY,
                       bordercolor=cls.BORDER_COLOR,
                       insertcolor=cls.TEXT_PRIMARY)
        
        style.configure('Industrial.TCombobox',
                       fieldbackground=cls.BG_LIGHT,
                       foreground=cls.TEXT_PRIMARY,
                       bordercolor=cls.BORDER_COLOR)
        
        style.configure('Industrial.Treeview',
                       background=cls.BG_LIGHT,
                       foreground=cls.TEXT_PRIMARY,
                       fieldbackground=cls.BG_LIGHT,
                       bordercolor=cls.BORDER_COLOR)
        
        style.configure('Industrial.Treeview.Heading',
                       background=cls.BG_MEDIUM,
                       foreground=cls.TEXT_PRIMARY,
                       font=('Microsoft YaHei', 10, 'bold'))
        
        # 配置根窗口
        root.configure(bg=cls.BG_DARK)

class PredictionThread(threading.Thread):
    """预测任务线程"""
    
    def __init__(self, system, forecast_days, use_weather, callback):
        super().__init__()
        self.system = system
        self.forecast_days = forecast_days
        self.use_weather = use_weather
        self.callback = callback
        self.daemon = True
    
    def run(self):
        try:
            if self.use_weather:
                # 使用天气增强预测
                logger.info("使用天气增强预测模式")
                weather_predictor = WeatherEnhancedPredictor()
                
                # 加载销量数据
                sales_data_path = self.system.data_processor.data_config.get('sales_data_path')
                if not sales_data_path:
                    raise ValueError("未配置销售数据路径，请在config.yaml的data.sales_data_path中设置。")
                if not os.path.exists(sales_data_path):
                    raise FileNotFoundError(f"销售数据文件不存在: {sales_data_path}")
                sales_data = pd.read_csv(sales_data_path)
                
                # 进行天气增强预测
                predictions = weather_predictor.predict_with_weather(sales_data, self.forecast_days)
                
                # 加载库存数据进行调配优化
                inventory_data_path = self.system.data_processor.data_config.get('inventory_data_path')
                if not inventory_data_path:
                    raise ValueError("未配置库存数据路径，请在config.yaml的data.inventory_data_path中设置。")
                if not os.path.exists(inventory_data_path):
                    raise FileNotFoundError(f"库存数据文件不存在: {inventory_data_path}")
                inventory_df = self.system.inventory_manager.load_inventory_data(inventory_data_path)
                # 转换DataFrame为字典格式
                current_inventory = {}
                for _, row in inventory_df.iterrows():
                    current_inventory[row['city']] = row['current_inventory']
                
                # 转换天气增强预测结果为优化器需要的格式
                converted_predictions = {}
                for city, forecast_df in predictions.items():
                    if isinstance(forecast_df, pd.DataFrame):
                        total_forecast = forecast_df['yhat'].sum()
                        daily_average = forecast_df['yhat'].mean()
                        converted_predictions[city] = {
                            'total_forecast': total_forecast,
                            'daily_average': daily_average,
                            'forecast': forecast_df
                        }
                
                # 转换预测结果为需求格式
                forecast_demand = {}
                warehouse_capacity = {}
                for city, pred in converted_predictions.items():
                    forecast_demand[city] = pred['total_forecast']
                    # 设置默认仓库容量（可以根据实际情况调整）
                    warehouse_capacity[city] = current_inventory.get(city, 0) * 2
                
                # 进行调配优化
                optimization_result = self.system.optimizer.optimize_allocation(
                    current_inventory=current_inventory,
                    forecast_demand=forecast_demand,
                    warehouse_capacity=warehouse_capacity,
                    days=self.forecast_days
                )
                
                # 生成天气增强综合报告
                weather_report_dict = weather_predictor.generate_comprehensive_report()
                
                # 将天气报告字典转换为字符串格式
                weather_report = self._format_weather_report(weather_report_dict)
                
                # 生成包含优化结果的完整报告
                comprehensive_report = self.system._generate_comprehensive_report(
                    predictions=converted_predictions,
                    current_inventory=current_inventory,
                    optimization_result=optimization_result,
                    forecast_days=self.forecast_days,
                    weather_data={}
                )
                
                # 在报告前添加天气增强信息
                full_report = "天气增强预测模式\n" + "=" * 50 + "\n\n"
                full_report += weather_report + "\n\n"
                full_report += comprehensive_report
                
                # 保存预测结果
                output_file = weather_predictor.save_predictions_to_csv()
                
                # 构造返回结果
                result = {
                    'predictions': predictions,
                    'optimization_result': optimization_result,
                    'comprehensive_report': full_report,
                    'comprehensive_report_dict': weather_report_dict,
                    'current_inventory': current_inventory,
                    'output_file': output_file,
                    'weather_enhanced': True
                }
                
            else:
                # 使用传统预测模式
                logger.info("使用传统预测模式")
                # 设置天气数据使用状态
                self.system.use_weather = False
                
                # 获取数据文件路径
                sales_data_path = self.system.data_processor.data_config.get('sales_data_path')
                inventory_data_path = self.system.data_processor.data_config.get('inventory_data_path')
                
                # 运行预测
                result = self.system.run_full_prediction_and_optimization(
                    sales_data_path=sales_data_path,
                    inventory_data_path=inventory_data_path,
                    forecast_days=self.forecast_days
                )
                result['weather_enhanced'] = False
            
            # 回调结果
            self.callback(True, result)
            
        except Exception as e:
            logger.error(f"预测任务执行失败: {e}")
            self.callback(False, str(e))
    
    def _format_weather_report(self, report_dict: dict) -> str:
        """将天气报告字典转换为字符串格式"""
        if 'error' in report_dict:
            return f"天气报告生成失败: {report_dict['error']}"
        
        report_lines = []
        report_lines.append("天气增强预测报告")
        report_lines.append("-" * 40)
        report_lines.append(f"报告时间: {report_dict.get('report_time', 'N/A')}")
        
        forecast_period = report_dict.get('forecast_period', {})
        report_lines.append(f"预测周期: {forecast_period.get('days', 'N/A')}天")
        report_lines.append(f"预测城市数量: {report_dict.get('cities_count', 'N/A')}个")
        report_lines.append("")
        
        # 总体预测摘要
        total_forecast = report_dict.get('total_forecast', {})
        report_lines.append("总体预测摘要:")
        report_lines.append(f"  总销量预测: {total_forecast.get('total_sales', 0):.2f}kg")
        report_lines.append(f"  日均销量: {total_forecast.get('daily_average', 0):.2f}kg")
        
        impact_range = total_forecast.get('weather_impact_range', [1.0, 1.0])
        report_lines.append(f"  天气影响系数范围: {impact_range[0]:.3f} - {impact_range[1]:.3f}")
        report_lines.append("")
        
        # 各城市详细信息
        cities_summary = report_dict.get('cities_summary', {})
        if cities_summary:
            report_lines.append("各城市预测详情:")
            for city, data in cities_summary.items():
                report_lines.append(f"  {city}:")
                report_lines.append(f"    总销量: {data.get('total_forecast_sales', 0):.2f}kg")
                report_lines.append(f"    日均销量: {data.get('daily_average_sales', 0):.2f}kg")
                report_lines.append(f"    天气影响系数: {data.get('weather_impact_factor', 1.0):.3f}")
                report_lines.append(f"    天气摘要: {data.get('weather_summary', 'N/A')}")
                confidence = data.get('confidence_interval', {})
                report_lines.append(f"    置信区间: [{confidence.get('lower', 0):.2f}, {confidence.get('upper', 0):.2f}]")
                report_lines.append("")
        
        return "\n".join(report_lines)

class ChartFrame(tk.Frame):
    """图表框架"""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, **kwargs)
        self.configure(bg=IndustrialTheme.BG_DARK)
        
        # 创建matplotlib图表
        self.figure = Figure(figsize=(8, 5), facecolor=IndustrialTheme.BG_DARK)
        self.canvas = FigureCanvasTkAgg(self.figure, self)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        # 初始化空图表
        self.ax = self.figure.add_subplot(111)
        self.ax.set_facecolor(IndustrialTheme.BG_DARK)
        self.setup_chart_style()
    
    def setup_chart_style(self):
        """设置图表样式"""
        self.ax.tick_params(colors=IndustrialTheme.TEXT_PRIMARY)
        for spine in self.ax.spines.values():
            spine.set_color(IndustrialTheme.TEXT_PRIMARY)
    
    def plot_predictions(self, predictions):
        """绘制预测结果"""
        self.ax.clear()
        self.ax.set_facecolor(IndustrialTheme.BG_DARK)
        
        if not predictions:
            self.ax.text(0.5, 0.5, '暂无数据', 
                        horizontalalignment='center',
                        verticalalignment='center',
                        transform=self.ax.transAxes,
                        color=IndustrialTheme.TEXT_SECONDARY,
                        fontsize=14)
            self.canvas.draw()
            return
        
        cities = []
        forecasts = []
        
        for city, pred in predictions.items():
            if pred and 'total_forecast' in pred:
                cities.append(city)
                forecasts.append(pred['total_forecast'])
        
        if cities and forecasts:
            bars = self.ax.bar(cities, forecasts, 
                             color=IndustrialTheme.ACCENT_BLUE, 
                             alpha=0.8)
            
            self.ax.set_title('各城市销量预测', 
                            color=IndustrialTheme.TEXT_PRIMARY, 
                            fontsize=14, fontweight='bold')
            self.ax.set_xlabel('城市', color=IndustrialTheme.TEXT_PRIMARY)
            self.ax.set_ylabel('预测销量 (kg)', color=IndustrialTheme.TEXT_PRIMARY)
            
            # 旋转x轴标签
            plt.setp(self.ax.get_xticklabels(), rotation=45, ha='right')
            
            # 添加数值标签
            for bar, value in zip(bars, forecasts):
                height = bar.get_height()
                self.ax.text(bar.get_x() + bar.get_width()/2., 
                           height + max(forecasts)*0.01,
                           f'{int(value):,}', 
                           ha='center', va='bottom', 
                           color=IndustrialTheme.TEXT_PRIMARY)
        
        self.setup_chart_style()
        self.figure.tight_layout()
        self.canvas.draw()
    
    def plot_inventory_distribution(self, optimization_result):
        """绘制库存分布"""
        self.ax.clear()
        self.ax.set_facecolor(IndustrialTheme.BG_DARK)
        
        if not optimization_result or 'allocation_plan' not in optimization_result:
            self.ax.text(0.5, 0.5, '暂无优化数据', 
                        horizontalalignment='center',
                        verticalalignment='center',
                        transform=self.ax.transAxes,
                        color=IndustrialTheme.TEXT_SECONDARY,
                        fontsize=14)
            self.canvas.draw()
            return
        
        allocation_plan = optimization_result['allocation_plan']
        final_inventory = allocation_plan.get('final_inventory', {})
        
        if not final_inventory:
            self.canvas.draw()
            return
        
        cities = list(final_inventory.keys())
        inventories = list(final_inventory.values())
        
        # 过滤掉库存为0的城市
        non_zero_data = [(city, inv) for city, inv in zip(cities, inventories) if inv > 0]
        
        if non_zero_data:
            cities, inventories = zip(*non_zero_data)
            
            # 创建饼图
            colors = plt.cm.Set3(np.linspace(0, 1, len(cities)))
            wedges, texts, autotexts = self.ax.pie(inventories, labels=cities, 
                                                  autopct='%1.1f%%',
                                                  colors=colors, startangle=90)
            
            # 设置文本颜色
            for text in texts:
                text.set_color(IndustrialTheme.TEXT_PRIMARY)
            for autotext in autotexts:
                autotext.set_color(IndustrialTheme.TEXT_PRIMARY)
                autotext.set_fontweight('bold')
            
            self.ax.set_title('库存分布', 
                            color=IndustrialTheme.TEXT_PRIMARY, 
                            fontsize=14, fontweight='bold')
        
        self.canvas.draw()

class InventoryAnalysisApp:
    """大米销量预测与调配优化应用主类"""
    
    def __init__(self):
        self.root = tk.Tk()
        self.system = None
        self.current_result = None
        
        self.setup_window()
        self.setup_theme()
        self.create_widgets()
        self.init_system()
        
        # 设置初始状态
        self.update_status("请选择数据文件开始分析")
    
    def setup_window(self):
        """设置主窗口"""
        self.root.title("大米销量预测与调配优化系统")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 600)
        
        # 设置窗口图标（如果有的话）
        try:
            self.root.iconbitmap('icon.ico')
        except:
            pass
    
    def setup_theme(self):
        """设置主题"""
        IndustrialTheme.configure_style(self.root)
    
    def init_system(self):
        """初始化预测系统"""
        try:
            self.system = RiceSalesPredictionSystem()
            # 检查优化模型状态
            self.check_model_status()
        except Exception as e:
            messagebox.showerror("系统初始化失败", f"无法初始化预测系统：{str(e)}")
    
    def check_model_status(self):
        """检查模型状态"""
        try:
            if hasattr(self.system, 'optimized_loader'):
                model_info = self.system.optimized_loader.get_model_info()
                
                if model_info['status'] == 'loaded':
                    model_type = model_info.get('best_model_type', 'unknown')
                    total_cities = model_info.get('total_cities', 0)
                    performance = model_info.get('performance', {})
                    mape = performance.get('test_mape', 0)
                    
                    status_text = f"🚀 优化模型已加载 | {model_type} | {total_cities}城市 | MAPE:{mape:.3f}"
                    self.model_status_var.set(status_text)
                else:
                    self.model_status_var.set("⚠️ 使用标准模型")
            else:
                self.model_status_var.set("⚠️ 使用标准模型")
        except Exception as e:
            self.model_status_var.set("❌ 模型状态未知")
            logger.warning(f"检查模型状态失败: {e}")
    
    def create_widgets(self):
        """创建界面组件"""
        # 创建主容器
        main_container = tk.Frame(self.root, bg=IndustrialTheme.BG_DARK)
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 创建标题区域
        self.create_header(main_container)
        
        # 创建控制面板
        self.create_control_panel(main_container)
        
        # 创建选项卡
        self.create_notebook(main_container)
        
        # 创建状态栏
        self.create_status_bar(main_container)
    
    def create_header(self, parent):
        """创建标题区域"""
        header_frame = ttk.Frame(parent, style='Industrial.TFrame')
        header_frame.pack(fill=tk.X, pady=(0, 10))
        
        # 主标题
        title_label = ttk.Label(header_frame, 
                               text="🏭 大米销量预测与调配优化系统",
                               style='Title.TLabel')
        title_label.pack(pady=10)
        
        # 副标题
        subtitle_label = ttk.Label(header_frame,
                                  text="基于Prophet模型的销量预测与库存优化解决方案",
                                  style='Subtitle.TLabel')
        subtitle_label.pack()
    
    def create_control_panel(self, parent):
        """创建控制面板"""
        control_frame = ttk.LabelFrame(parent, text="控制面板", 
                                      style='Industrial.TFrame')
        control_frame.pack(fill=tk.X, pady=(0, 10))
        
        # 数据选择区域
        data_frame = tk.Frame(control_frame, bg=IndustrialTheme.BG_MEDIUM)
        data_frame.pack(fill=tk.X, padx=10, pady=(10, 5))
        
        # 数据文件选择标题
        tk.Label(data_frame, text="📁 数据文件选择", 
                bg=IndustrialTheme.BG_MEDIUM, 
                fg=IndustrialTheme.ACCENT_BLUE,
                font=('Microsoft YaHei', 11, 'bold')).pack(anchor=tk.W)
        
        # 销售数据文件选择
        sales_frame = tk.Frame(data_frame, bg=IndustrialTheme.BG_MEDIUM)
        sales_frame.pack(fill=tk.X, pady=(5, 2))
        
        tk.Label(sales_frame, text="销售数据:", 
                bg=IndustrialTheme.BG_MEDIUM, 
                fg=IndustrialTheme.TEXT_PRIMARY,
                font=('Microsoft YaHei', 9)).pack(side=tk.LEFT, padx=(0, 5))
        
        self.sales_file_var = tk.StringVar(value="")
        sales_entry = tk.Entry(sales_frame, textvariable=self.sales_file_var,
                              width=40, bg=IndustrialTheme.BG_LIGHT,
                              fg=IndustrialTheme.TEXT_PRIMARY,
                              insertbackground=IndustrialTheme.TEXT_PRIMARY,
                              font=('Microsoft YaHei', 9))
        sales_entry.pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Button(sales_frame, text="浏览", 
                  command=self.browse_sales_file,
                  style='Industrial.TButton').pack(side=tk.LEFT)
        
        # 库存数据文件选择
        inventory_frame = tk.Frame(data_frame, bg=IndustrialTheme.BG_MEDIUM)
        inventory_frame.pack(fill=tk.X, pady=(2, 5))
        
        tk.Label(inventory_frame, text="库存数据:", 
                bg=IndustrialTheme.BG_MEDIUM, 
                fg=IndustrialTheme.TEXT_PRIMARY,
                font=('Microsoft YaHei', 9)).pack(side=tk.LEFT, padx=(0, 5))
        
        self.inventory_file_var = tk.StringVar(value="")
        inventory_entry = tk.Entry(inventory_frame, textvariable=self.inventory_file_var,
                                  width=40, bg=IndustrialTheme.BG_LIGHT,
                                  fg=IndustrialTheme.TEXT_PRIMARY,
                                  insertbackground=IndustrialTheme.TEXT_PRIMARY,
                                  font=('Microsoft YaHei', 9))
        inventory_entry.pack(side=tk.LEFT, padx=(0, 5))
        
        ttk.Button(inventory_frame, text="浏览", 
                  command=self.browse_inventory_file,
                  style='Industrial.TButton').pack(side=tk.LEFT)
        
        # 分隔线
        separator = tk.Frame(control_frame, height=1, bg=IndustrialTheme.BORDER_COLOR)
        separator.pack(fill=tk.X, padx=10, pady=5)
        
        # 参数设置区域
        param_frame = tk.Frame(control_frame, bg=IndustrialTheme.BG_MEDIUM)
        param_frame.pack(fill=tk.X, padx=10, pady=5)
        
        # 左侧参数控件
        left_frame = tk.Frame(param_frame, bg=IndustrialTheme.BG_MEDIUM)
        left_frame.pack(side=tk.LEFT, fill=tk.Y)
        
        # 预测天数设置
        tk.Label(left_frame, text="预测天数:", 
                bg=IndustrialTheme.BG_MEDIUM, 
                fg=IndustrialTheme.TEXT_PRIMARY,
                font=('Microsoft YaHei', 10)).pack(side=tk.LEFT, padx=(0, 5))
        
        self.forecast_days_var = tk.StringVar(value="7")
        forecast_spinbox = tk.Spinbox(left_frame, from_=1, to=30, 
                                    textvariable=self.forecast_days_var,
                                    width=5, bg=IndustrialTheme.BG_LIGHT,
                                    fg=IndustrialTheme.TEXT_PRIMARY,
                                    insertbackground=IndustrialTheme.TEXT_PRIMARY)
        forecast_spinbox.pack(side=tk.LEFT, padx=(0, 20))
        
        # 包含天气数据选项
        self.weather_var = tk.BooleanVar(value=True)
        weather_check = tk.Checkbutton(left_frame, text="包含天气数据",
                                     variable=self.weather_var,
                                     bg=IndustrialTheme.BG_MEDIUM,
                                     fg=IndustrialTheme.TEXT_PRIMARY,
                                     selectcolor=IndustrialTheme.BG_LIGHT,
                                     activebackground=IndustrialTheme.BG_MEDIUM,
                                     activeforeground=IndustrialTheme.TEXT_PRIMARY,
                                     font=('Microsoft YaHei', 10))
        weather_check.pack(side=tk.LEFT, padx=(0, 20))
        
        # 按钮区域
        button_frame = tk.Frame(left_frame, bg=IndustrialTheme.BG_MEDIUM)
        button_frame.pack(side=tk.LEFT)
        
        self.run_button = ttk.Button(button_frame, text="🚀 开始分析",
                                    style='Industrial.TButton',
                                    command=self.run_prediction)
        self.run_button.pack(side=tk.LEFT, padx=(0, 10))
        
        self.load_button = ttk.Button(button_frame, text="📊 加载最新结果",
                                     style='Industrial.TButton',
                                     command=self.load_latest_results)
        self.load_button.pack(side=tk.LEFT)
        
        # 右侧状态区域
        right_frame = tk.Frame(param_frame, bg=IndustrialTheme.BG_MEDIUM)
        right_frame.pack(side=tk.RIGHT, fill=tk.Y)
        
        # 模型状态显示
        self.model_status_var = tk.StringVar(value="")
        model_status_label = tk.Label(right_frame, textvariable=self.model_status_var,
                                     bg=IndustrialTheme.BG_MEDIUM,
                                     fg=IndustrialTheme.ACCENT_GREEN,
                                     font=('Microsoft YaHei', 9))
        model_status_label.pack(side=tk.RIGHT, padx=(10, 0))
        
        # 状态标签
        self.status_var = tk.StringVar(value="请选择数据文件")
        status_label = tk.Label(right_frame, textvariable=self.status_var,
                               bg=IndustrialTheme.BG_MEDIUM,
                               fg=IndustrialTheme.ACCENT_ORANGE,
                               font=('Microsoft YaHei', 10, 'bold'))
        status_label.pack(side=tk.RIGHT, padx=(20, 0))
        
        # 进度条
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(right_frame, 
                                          variable=self.progress_var,
                                          maximum=100, length=200)
        self.progress_bar.pack(side=tk.RIGHT, padx=(20, 10))
        self.progress_bar.pack_forget()  # 初始隐藏
    
    def create_notebook(self, parent):
        """创建选项卡"""
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        
        # 预测结果选项卡
        self.create_prediction_tab()
        
        # 优化结果选项卡
        self.create_optimization_tab()
        
        # 详细报告选项卡
        self.create_report_tab()
    
    def create_prediction_tab(self):
        """创建预测结果选项卡"""
        prediction_frame = ttk.Frame(self.notebook)
        self.notebook.add(prediction_frame, text="📈 销量预测")
        
        # 创建左右分割
        paned_window = tk.PanedWindow(prediction_frame, orient=tk.HORIZONTAL,
                                     bg=IndustrialTheme.BG_DARK)
        paned_window.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 左侧统计信息
        left_frame = tk.Frame(paned_window, bg=IndustrialTheme.BG_MEDIUM,
                             relief=tk.SOLID, bd=1)
        paned_window.add(left_frame, minsize=300)
        
        # 统计标签
        stats_label = tk.Label(left_frame, text="预测统计",
                              bg=IndustrialTheme.BG_MEDIUM,
                              fg=IndustrialTheme.TEXT_PRIMARY,
                              font=('Microsoft YaHei', 12, 'bold'))
        stats_label.pack(pady=10)
        
        self.total_forecast_var = tk.StringVar(value="总预测销量: --")
        self.avg_daily_var = tk.StringVar(value="平均日销量: --")
        self.city_count_var = tk.StringVar(value="预测城市数: --")
        
        for var in [self.total_forecast_var, self.avg_daily_var, self.city_count_var]:
            label = tk.Label(left_frame, textvariable=var,
                           bg=IndustrialTheme.BG_MEDIUM,
                           fg=IndustrialTheme.TEXT_PRIMARY,
                           font=('Microsoft YaHei', 11),
                           anchor='w')
            label.pack(fill=tk.X, padx=20, pady=5)
        
        # 预测详情表格
        table_frame = tk.Frame(left_frame, bg=IndustrialTheme.BG_MEDIUM)
        table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # 创建Treeview表格
        columns = ('城市', '总预测销量(kg)', '日均销量(kg)', '天气影响', '天气摘要')
        self.prediction_tree = ttk.Treeview(table_frame, columns=columns, 
                                          show='headings', style='Industrial.Treeview')
        
        # 设置列标题和宽度
        self.prediction_tree.heading('城市', text='城市')
        self.prediction_tree.column('城市', width=80, anchor='center')
        
        self.prediction_tree.heading('总预测销量(kg)', text='总预测销量(kg)')
        self.prediction_tree.column('总预测销量(kg)', width=120, anchor='center')
        
        self.prediction_tree.heading('日均销量(kg)', text='日均销量(kg)')
        self.prediction_tree.column('日均销量(kg)', width=100, anchor='center')
        
        self.prediction_tree.heading('天气影响', text='天气影响')
        self.prediction_tree.column('天气影响', width=80, anchor='center')
        
        self.prediction_tree.heading('天气摘要', text='天气摘要')
        self.prediction_tree.column('天气摘要', width=150, anchor='w')
        
        # 添加滚动条
        scrollbar_y = ttk.Scrollbar(table_frame, orient=tk.VERTICAL, 
                                   command=self.prediction_tree.yview)
        self.prediction_tree.configure(yscrollcommand=scrollbar_y.set)
        
        self.prediction_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)
        
        # 右侧图表
        self.prediction_chart = ChartFrame(paned_window)
        paned_window.add(self.prediction_chart, minsize=400)
    
    def create_optimization_tab(self):
        """创建优化结果选项卡"""
        optimization_frame = ttk.Frame(self.notebook)
        self.notebook.add(optimization_frame, text="🚚 调配优化")
        
        # 创建左右分割
        paned_window = tk.PanedWindow(optimization_frame, orient=tk.HORIZONTAL,
                                     bg=IndustrialTheme.BG_DARK)
        paned_window.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 左侧优化统计
        left_frame = tk.Frame(paned_window, bg=IndustrialTheme.BG_MEDIUM,
                             relief=tk.SOLID, bd=1)
        paned_window.add(left_frame, minsize=300)
        
        # 优化统计标签
        opt_stats_label = tk.Label(left_frame, text="优化统计",
                                  bg=IndustrialTheme.BG_MEDIUM,
                                  fg=IndustrialTheme.TEXT_PRIMARY,
                                  font=('Microsoft YaHei', 12, 'bold'))
        opt_stats_label.pack(pady=10)
        
        self.optimization_status_var = tk.StringVar(value="优化状态: --")
        self.total_cost_var = tk.StringVar(value="总成本: --")
        self.transport_cost_var = tk.StringVar(value="运输成本: --")
        self.shortage_cost_var = tk.StringVar(value="缺货成本: --")
        
        for var in [self.optimization_status_var, self.total_cost_var, 
                   self.transport_cost_var, self.shortage_cost_var]:
            label = tk.Label(left_frame, textvariable=var,
                           bg=IndustrialTheme.BG_MEDIUM,
                           fg=IndustrialTheme.TEXT_PRIMARY,
                           font=('Microsoft YaHei', 11),
                           anchor='w')
            label.pack(fill=tk.X, padx=20, pady=5)
        
        # 库存分布表格
        inventory_table_frame = tk.Frame(left_frame, bg=IndustrialTheme.BG_MEDIUM)
        inventory_table_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        columns = ('城市', '最终库存(kg)')
        self.inventory_tree = ttk.Treeview(inventory_table_frame, columns=columns,
                                         show='headings', style='Industrial.Treeview')
        
        for col in columns:
            self.inventory_tree.heading(col, text=col)
            self.inventory_tree.column(col, width=120, anchor='center')
        
        # 添加滚动条
        scrollbar_y2 = ttk.Scrollbar(inventory_table_frame, orient=tk.VERTICAL,
                                    command=self.inventory_tree.yview)
        self.inventory_tree.configure(yscrollcommand=scrollbar_y2.set)
        
        self.inventory_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar_y2.pack(side=tk.RIGHT, fill=tk.Y)
        
        # 右侧库存分布图
        self.inventory_chart = ChartFrame(paned_window)
        paned_window.add(self.inventory_chart, minsize=400)
    
    def create_report_tab(self):
        """创建详细报告选项卡"""
        report_frame = ttk.Frame(self.notebook)
        self.notebook.add(report_frame, text="📋 详细报告")
        
        # 工具栏
        toolbar_frame = tk.Frame(report_frame, bg=IndustrialTheme.BG_MEDIUM,
                                relief=tk.SOLID, bd=1)
        toolbar_frame.pack(fill=tk.X, padx=5, pady=(5, 0))
        
        export_button = ttk.Button(toolbar_frame, text="📄 导出报告",
                                  style='Industrial.TButton',
                                  command=self.export_report)
        export_button.pack(side=tk.LEFT, padx=10, pady=5)
        
        refresh_button = ttk.Button(toolbar_frame, text="🔄 刷新",
                                   style='Industrial.TButton',
                                   command=self.refresh_report)
        refresh_button.pack(side=tk.LEFT, padx=(0, 10), pady=5)
        
        # 报告内容
        text_frame = tk.Frame(report_frame, bg=IndustrialTheme.BG_DARK)
        text_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        self.report_text = tk.Text(text_frame, 
                                  bg=IndustrialTheme.BG_LIGHT,
                                  fg=IndustrialTheme.TEXT_PRIMARY,
                                  insertbackground=IndustrialTheme.TEXT_PRIMARY,
                                  font=('Consolas', 10),
                                  wrap=tk.WORD)
        
        # 添加滚动条
        scrollbar_text = tk.Scrollbar(text_frame, orient=tk.VERTICAL,
                                     command=self.report_text.yview)
        self.report_text.configure(yscrollcommand=scrollbar_text.set)
        
        self.report_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar_text.pack(side=tk.RIGHT, fill=tk.Y)
    
    def create_status_bar(self, parent):
        """创建状态栏"""
        status_frame = tk.Frame(parent, bg=IndustrialTheme.BG_MEDIUM,
                               relief=tk.SOLID, bd=1, height=25)
        status_frame.pack(fill=tk.X, side=tk.BOTTOM)
        status_frame.pack_propagate(False)
        
        self.status_bar_var = tk.StringVar(value="系统就绪")
        status_label = tk.Label(status_frame, textvariable=self.status_bar_var,
                               bg=IndustrialTheme.BG_MEDIUM,
                               fg=IndustrialTheme.TEXT_PRIMARY,
                               font=('Microsoft YaHei', 9),
                               anchor='w')
        status_label.pack(side=tk.LEFT, padx=10, fill=tk.Y)
    
    def browse_sales_file(self):
        """浏览销售数据文件"""
        file_path = filedialog.askopenfilename(
            title="选择销售数据文件",
            filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")],
            initialdir="data"
        )
        if file_path:
            self.sales_file_var.set(file_path)
            self.validate_data_files()
    
    def browse_inventory_file(self):
        """浏览库存数据文件"""
        file_path = filedialog.askopenfilename(
            title="选择库存数据文件",
            filetypes=[("CSV文件", "*.csv"), ("所有文件", "*.*")],
            initialdir="data"
        )
        if file_path:
            self.inventory_file_var.set(file_path)
            self.validate_data_files()
    
    def validate_data_files(self):
        """验证数据文件"""
        sales_file = self.sales_file_var.get()
        inventory_file = self.inventory_file_var.get()
        
        # 检查文件是否存在
        sales_exists = os.path.exists(sales_file)
        inventory_exists = os.path.exists(inventory_file)
        
        if sales_exists and inventory_exists:
            try:
                # 验证销售数据格式
                sales_df = pd.read_csv(sales_file, nrows=5)
                required_sales_cols = ['date', 'city', 'sales']
                missing_sales_cols = [col for col in required_sales_cols if col not in sales_df.columns]
                
                # 验证库存数据格式
                inventory_df = pd.read_csv(inventory_file, nrows=5)
                required_inventory_cols = ['city', 'current_inventory', 'max_capacity']
                missing_inventory_cols = [col for col in required_inventory_cols if col not in inventory_df.columns]
                
                if missing_sales_cols or missing_inventory_cols:
                    error_msg = "数据文件格式错误:\n"
                    if missing_sales_cols:
                        error_msg += f"销售数据缺少列: {', '.join(missing_sales_cols)}\n"
                    if missing_inventory_cols:
                        error_msg += f"库存数据缺少列: {', '.join(missing_inventory_cols)}"
                    self.update_status("数据格式错误")
                    messagebox.showerror("数据格式错误", error_msg)
                    return False
                
                self.update_status("数据文件验证通过，系统就绪")
                return True
                
            except Exception as e:
                self.update_status("数据文件读取失败")
                messagebox.showerror("文件读取错误", f"无法读取数据文件: {str(e)}")
                return False
        else:
            missing_files = []
            if not sales_exists:
                missing_files.append("销售数据文件")
            if not inventory_exists:
                missing_files.append("库存数据文件")
            
            self.update_status(f"缺少文件: {', '.join(missing_files)}")
            return False
    
    def run_prediction(self):
        """运行预测分析"""
        if not self.system:
            messagebox.showwarning("警告", "系统未初始化")
            return
        
        # 验证数据文件
        if not self.validate_data_files():
            return
        
        # 获取预测天数
        try:
            forecast_days = int(self.forecast_days_var.get())
            if forecast_days < 1 or forecast_days > 30:
                messagebox.showerror("错误", "预测天数必须在1-30之间")
                return
        except ValueError:
            messagebox.showerror("错误", "请输入有效的预测天数")
            return
        
        # 更新系统数据文件路径
        try:
            self.system.data_processor.data_config['sales_data_path'] = self.sales_file_var.get()
            self.system.data_processor.data_config['inventory_data_path'] = self.inventory_file_var.get()
        except Exception as e:
            messagebox.showerror("错误", f"更新数据路径失败: {str(e)}")
            return
        
        # 禁用按钮
        self.run_button.configure(state='disabled')
        self.load_button.configure(state='disabled')
        
        # 显示进度条
        self.progress_bar.pack(side=tk.RIGHT, padx=(20, 10))
        self.progress_var.set(0)
        
        # 更新状态
        self.update_status("正在运行预测分析...")
        
        # 获取天气数据使用状态
        use_weather = self.weather_var.get()
        
        # 启动预测线程
        thread = PredictionThread(self.system, forecast_days, use_weather, self.prediction_callback)
        thread.start()
        
        # 启动进度更新
        self.update_progress()
    
    def update_progress(self):
        """更新进度条"""
        current = self.progress_var.get()
        if current < 90:
            self.progress_var.set(current + 10)
            self.root.after(500, self.update_progress)
    
    def prediction_callback(self, success, result):
        """预测完成回调"""
        # 在主线程中执行UI更新
        self.root.after(0, self._handle_prediction_result, success, result)
    
    def _handle_prediction_result(self, success, result):
        """处理预测结果"""
        # 恢复按钮
        self.run_button.configure(state='normal')
        self.load_button.configure(state='normal')
        
        # 隐藏进度条
        self.progress_bar.pack_forget()
        self.progress_var.set(100)
        
        if success:
            self.current_result = result
            self.display_results(result)
            self.update_status("预测分析完成")
            messagebox.showinfo("成功", "预测分析完成！")
        else:
            self.update_status("预测分析失败")
            messagebox.showerror("错误", f"预测分析失败: {result}")
    
    def display_results(self, result):
        """显示预测结果"""
        predictions = result.get('predictions', {})
        optimization_result = result.get('optimization_result', {})
        comprehensive_report = result.get('comprehensive_report', '')
        comprehensive_report_dict = result.get('comprehensive_report_dict', {})
        weather_enhanced = result.get('weather_enhanced', False)
        
        if weather_enhanced:
            # 天气增强预测结果处理
            logger.info("显示天气增强预测结果")
            
            # 转换天气增强预测结果格式以适配现有显示逻辑
            converted_predictions = {}
            for city, forecast_df in predictions.items():
                if isinstance(forecast_df, pd.DataFrame):
                    total_forecast = forecast_df['yhat'].sum()
                    daily_average = forecast_df['yhat'].mean()
                    
                    # 安全获取天气信息
                    weather_impact = 1.0
                    weather_summary = '天气数据不可用'
                    
                    if 'weather_impact_factor' in forecast_df.columns:
                        impact_series = forecast_df['weather_impact_factor']
                        weather_impact = impact_series.iloc[0] if len(impact_series) > 0 else 1.0
                    
                    if 'weather_summary' in forecast_df.columns:
                        summary_series = forecast_df['weather_summary']
                        weather_summary = summary_series.iloc[0] if len(summary_series) > 0 else '天气数据不可用'
                    
                    converted_predictions[city] = {
                        'forecast': forecast_df,
                        'total_forecast': total_forecast,
                        'daily_average': daily_average,
                        'weather_impact_factor': weather_impact,
                        'weather_summary': weather_summary
                    }
            
            predictions = converted_predictions
            
            # 显示天气增强预测的特殊信息
            if comprehensive_report_dict:
                weather_info = f"天气增强预测 - 预测城市: {comprehensive_report_dict.get('cities_count', 0)}个\n"
                weather_info += f"总预测销量: {comprehensive_report_dict.get('total_forecast', {}).get('total_sales', 0):.2f}kg\n"
                weather_info += f"天气影响系数范围: {comprehensive_report_dict.get('total_forecast', {}).get('weather_impact_range', [1.0, 1.0])}"
                self.update_status(weather_info)
        
        # 更新预测统计
        self.update_prediction_stats(predictions)
        
        # 更新预测表格
        self.update_prediction_table(predictions, weather_enhanced)
        
        # 更新预测图表
        self.prediction_chart.plot_predictions(predictions)
        
        # 更新优化统计（两种模式都有优化结果）
        self.update_optimization_stats(optimization_result)
        # 更新库存表格
        self.update_inventory_table(optimization_result)
        # 更新库存图表
        self.inventory_chart.plot_inventory_distribution(optimization_result)
        
        # 更新报告
        self.report_text.delete(1.0, tk.END)
        self.report_text.insert(1.0, comprehensive_report)
    
    def update_prediction_stats(self, predictions):
        """更新预测统计信息"""
        total_forecast = 0
        total_daily = 0
        city_count = 0
        
        for city, pred in predictions.items():
            if pred and 'total_forecast' in pred:
                total_forecast += pred['total_forecast']
                total_daily += pred.get('daily_average', 0)
                city_count += 1
        
        self.total_forecast_var.set(f"总预测销量: {total_forecast:,} kg")
        avg_daily = total_daily/city_count if city_count > 0 else 0
        self.avg_daily_var.set(f"平均日销量: {avg_daily:.0f} kg")
        self.city_count_var.set(f"预测城市数: {city_count}")
    
    def update_prediction_table(self, predictions, weather_enhanced=False):
        """更新预测表格"""
        # 清空现有数据
        for item in self.prediction_tree.get_children():
            self.prediction_tree.delete(item)
        
        # 添加新数据
        for city, pred in predictions.items():
            if pred and 'total_forecast' in pred:
                if weather_enhanced:
                    # 天气增强模式，显示天气信息
                    weather_impact = pred.get('weather_impact', 'N/A')
                    weather_summary = pred.get('weather_summary', 'N/A')
                    
                    # 格式化天气影响因子
                    if isinstance(weather_impact, (int, float)):
                        weather_impact_str = f"{weather_impact:.2f}"
                    else:
                        weather_impact_str = str(weather_impact)
                    
                    # 截断天气摘要以适应显示
                    if len(str(weather_summary)) > 20:
                        weather_summary_str = str(weather_summary)[:17] + "..."
                    else:
                        weather_summary_str = str(weather_summary)
                    
                    self.prediction_tree.insert('', 'end', values=(
                        city,
                        f"{pred['total_forecast']:,}",
                        f"{pred.get('daily_average', 0):.0f}",
                        weather_impact_str,
                        weather_summary_str
                    ))
                else:
                    # 传统模式，不显示天气信息
                    self.prediction_tree.insert('', 'end', values=(
                        city,
                        f"{pred['total_forecast']:,}",
                        f"{pred.get('daily_average', 0):.0f}",
                        "--",
                        "--"
                    ))
    
    def update_optimization_stats(self, optimization_result):
        """更新优化统计信息"""
        if not optimization_result:
            self.optimization_status_var.set("优化状态: 未运行")
            self.total_cost_var.set("总成本: --")
            self.transport_cost_var.set("运输成本: --")
            self.shortage_cost_var.set("缺货成本: --")
            return
        
        status = optimization_result.get('status', '未知')
        cost_breakdown = optimization_result.get('cost_breakdown', {})
        
        # 根据状态显示不同的信息
        if status == 'optimal':
            status_display = "✅ 优化成功"
            total_cost = cost_breakdown.get('total_cost', 0)
            transport_cost = cost_breakdown.get('transport_cost', 0)
            shortage_cost = cost_breakdown.get('shortage_cost', 0)
            
            self.total_cost_var.set(f"总成本: ¥{total_cost:,.2f}")
            self.transport_cost_var.set(f"运输成本: ¥{transport_cost:,.2f}")
            self.shortage_cost_var.set(f"缺货成本: ¥{shortage_cost:,.2f}")
        elif status == 'failed':
            status_display = "❌ 优化失败"
            message = optimization_result.get('message', '未知错误')
            self.total_cost_var.set(f"失败原因: {message}")
            self.transport_cost_var.set("运输成本: --")
            self.shortage_cost_var.set("缺货成本: --")
        elif status == 'error':
            status_display = "⚠️ 优化错误"
            message = optimization_result.get('message', '未知错误')
            self.total_cost_var.set(f"错误信息: {message}")
            self.transport_cost_var.set("运输成本: --")
            self.shortage_cost_var.set("缺货成本: --")
        else:
            status_display = f"❓ {status}"
            self.total_cost_var.set("总成本: --")
            self.transport_cost_var.set("运输成本: --")
            self.shortage_cost_var.set("缺货成本: --")
        
        self.optimization_status_var.set(f"优化状态: {status_display}")
    
    def update_inventory_table(self, optimization_result):
        """更新库存表格"""
        # 清空现有数据
        for item in self.inventory_tree.get_children():
            self.inventory_tree.delete(item)
        
        if not optimization_result or 'allocation_plan' not in optimization_result:
            return
        
        final_inventory = optimization_result['allocation_plan'].get('final_inventory', {})
        
        # 添加新数据
        for city, inventory in final_inventory.items():
            self.inventory_tree.insert('', 'end', values=(
                city,
                f"{inventory:,}"
            ))
    
    def load_latest_results(self):
        """加载最新结果"""
        try:
            # 查找最新的预测结果文件
            output_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'output')
            
            import glob
            json_files = glob.glob(os.path.join(output_dir, 'predictions_*.json'))
            
            if not json_files:
                messagebox.showinfo("提示", "没有找到历史预测结果")
                return
            
            # 获取最新文件
            latest_file = max(json_files, key=os.path.getctime)
            
            with open(latest_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 查找对应的报告文件
            timestamp = os.path.basename(latest_file).replace('predictions_', '').replace('.json', '')
            report_file = os.path.join(output_dir, f'comprehensive_report_{timestamp}.txt')
            
            comprehensive_report = ''
            if os.path.exists(report_file):
                with open(report_file, 'r', encoding='utf-8') as f:
                    comprehensive_report = f.read()
            
            # 构造结果数据
            result = {
                'status': 'success',
                'predictions': data.get('predictions', {}),
                'optimization_result': data.get('optimization_result', {}),
                'comprehensive_report': comprehensive_report
            }
            
            self.current_result = result
            self.display_results(result)
            self.update_status("已加载最新预测结果")
            messagebox.showinfo("成功", "已加载最新预测结果")
            
        except Exception as e:
            messagebox.showerror("错误", f"加载最新结果失败: {str(e)}")
    
    def export_report(self):
        """导出报告"""
        if not self.current_result:
            messagebox.showwarning("警告", "没有可导出的报告数据")
            return
        
        # 根据是否安装了docx库来设置文件类型选项
        if DOCX_AVAILABLE:
            filetypes = [
                ("Word文档", "*.docx"),
                ("文本文件", "*.txt"), 
                ("所有文件", "*.*")
            ]
            defaultextension = ".docx"
        else:
            filetypes = [("文本文件", "*.txt"), ("所有文件", "*.*")]
            defaultextension = ".txt"
        
        # 选择保存文件
        filename = filedialog.asksaveasfilename(
            defaultextension=defaultextension,
            filetypes=filetypes,
            title="导出报告"
        )
        
        if filename:
            try:
                if filename.lower().endswith('.docx') and DOCX_AVAILABLE:
                    self._export_to_word(filename)
                else:
                    self._export_to_text(filename)
                messagebox.showinfo("成功", f"报告已导出到: {filename}")
            except Exception as e:
                messagebox.showerror("错误", f"导出失败: {str(e)}")
    
    def _export_to_text(self, filename):
        """导出为文本文件"""
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(self.current_result.get('comprehensive_report', ''))
    
    def _export_to_word(self, filename):
        """导出为Word文档"""
        if not DOCX_AVAILABLE:
            raise ImportError("python-docx库未安装")
        
        # 创建Word文档
        doc = Document()
        
        # 设置文档标题
        title = doc.add_heading('正大集团5kg大米调配优化报告', 0)
        title.alignment = WD_ALIGN_PARAGRAPH.CENTER
        
        # 添加生成时间
        doc.add_paragraph(f'生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}').alignment = WD_ALIGN_PARAGRAPH.RIGHT
        
        # 获取报告内容
        report_content = self.current_result.get('comprehensive_report', '')
        
        # 解析报告内容并格式化
        self._format_report_content_to_word(doc, report_content)
        
        # 保存文档
        doc.save(filename)
    
    def _format_report_content_to_word(self, doc, content):
        """将报告内容格式化到Word文档"""
        lines = content.split('\n')
        current_section = None
        
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # 检查是否是标题行（包含等号分隔符）
            if '=' in line and len(set(line)) <= 2:  # 主要由等号组成的行
                continue
            
            # 检查是否是章节标题
            if line.startswith(('一、', '二、', '三、', '四、', '五、')):
                doc.add_heading(line, level=1)
                current_section = line
            elif line.startswith(('-' * 10,)):
                continue
            elif line.endswith('：') or line.endswith(':'):
                # 子标题
                doc.add_heading(line, level=2)
            elif line.startswith('  ') and current_section:
                # 缩进内容，作为列表项
                p = doc.add_paragraph(line.strip())
                p.style = 'List Bullet'
            else:
                # 普通段落
                if line.startswith(('天气增强预测模式', '传统预测模式')):
                    doc.add_heading(line, level=1)
                else:
                    doc.add_paragraph(line)
        
        # 添加表格（如果有优化结果）
        self._add_optimization_table_to_word(doc)
    
    def _add_optimization_table_to_word(self, doc):
        """添加优化结果表格到Word文档"""
        try:
            optimization_result = self.current_result.get('optimization_result', {})
            if optimization_result.get('status') == 'optimal':
                allocation_plan = optimization_result.get('allocation_plan', {})
                transfers = allocation_plan.get('transfers', [])
                
                if transfers:
                    # 添加调配方案表格
                    doc.add_heading('调配方案详情', level=2)
                    table = doc.add_table(rows=1, cols=4)
                    table.style = 'Table Grid'
                    
                    # 设置表头
                    hdr_cells = table.rows[0].cells
                    hdr_cells[0].text = '源城市'
                    hdr_cells[1].text = '目标城市'
                    hdr_cells[2].text = '调配数量(kg)'
                    hdr_cells[3].text = '运输成本(¥)'
                    
                    # 添加数据行
                    for transfer in transfers:
                        row_cells = table.add_row().cells
                        row_cells[0].text = transfer.get('from_city', '')
                        row_cells[1].text = transfer.get('to_city', '')
                        row_cells[2].text = f"{transfer.get('quantity', 0):,.0f}"
                        row_cells[3].text = f"{transfer.get('transport_cost', 0):,.2f}"
                
                # 添加成本分析表格
                cost_breakdown = optimization_result.get('cost_breakdown', {})
                if cost_breakdown:
                    doc.add_heading('成本分析', level=2)
                    cost_table = doc.add_table(rows=1, cols=2)
                    cost_table.style = 'Table Grid'
                    
                    # 设置表头
                    cost_hdr = cost_table.rows[0].cells
                    cost_hdr[0].text = '成本类型'
                    cost_hdr[1].text = '金额(¥)'
                    
                    # 添加成本数据
                    cost_items = [
                        ('运输成本', cost_breakdown.get('transport_cost', 0)),
                        ('库存成本', cost_breakdown.get('holding_cost', 0)),
                        ('缺货成本', cost_breakdown.get('shortage_cost', 0)),
                        ('总成本', cost_breakdown.get('total_cost', 0))
                    ]
                    
                    for cost_type, amount in cost_items:
                        row_cells = cost_table.add_row().cells
                        row_cells[0].text = cost_type
                        row_cells[1].text = f"{amount:,.2f}"
        
        except Exception as e:
            logger.warning(f"添加表格到Word文档时出错: {e}")
    
    def refresh_report(self):
        """刷新报告"""
        if self.current_result:
            self.display_results(self.current_result)
            self.update_status("✅ 报告已刷新")
        else:
            latest_result = self.load_latest_results()
            if latest_result:
                self.current_result = latest_result
                self.display_results(latest_result)
                self.update_status("✅ 已加载最新报告")
            else:
                self.update_status("❌ 没有可刷新的报告数据")
    
    def update_status(self, message):
        """更新状态栏"""
        self.status_var.set(message)
        self.status_bar_var.set(message)
    
    def run(self):
        """运行应用"""
        self.root.mainloop()

def main():
    """主函数"""
    app = InventoryAnalysisApp()
    app.run()

if __name__ == '__main__':
    main()