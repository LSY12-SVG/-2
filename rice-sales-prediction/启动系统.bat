@echo off
chcp 65001 >nul
echo ========================================
echo    大米销量预测与调配优化系统
echo ========================================
echo.
echo 📋 系统启动中...
echo.

REM 检查Python环境
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo ❌ Python未安装或未添加到PATH环境变量
    echo 💡 请先安装Python 3.8+
    pause
    exit /b 1
)

REM 检查依赖包
echo 🔍 检查依赖包...
python -c "import tkinter, pandas, numpy, prophet, yaml, requests" >nul 2>&1
if %errorlevel% neq 0 (
    echo ⚠️  缺少必要的依赖包，正在安装...
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo ❌ 依赖包安装失败
        pause
        exit /b 1
    )
)

REM 启动GUI应用
echo ✅ 依赖检查完成
echo 🎯 启动图形界面...
echo.
python run_gui.py

REM 检查启动结果
if %errorlevel% neq 0 (
    echo.
    echo ❌ 系统启动失败
    echo 💡 可能的解决方案：
    echo    1. 检查Python环境是否正确安装
    echo    2. 运行 'pip install -r requirements.txt' 安装依赖
    echo    3. 查看错误信息并联系技术支持
    echo.
) else (
    echo.
    echo ✅ 系统已正常退出
)

pause