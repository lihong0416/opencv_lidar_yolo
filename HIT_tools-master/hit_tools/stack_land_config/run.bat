@echo off
chcp 65001 >nul
title 相机图像处理工具

echo ========================================
echo     相机图像处理工具启动器
echo ========================================
echo.

:: 检查Python是否可用
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [错误] 未找到Python，请先安装Python 3.8+
    echo 下载地址: https://www.python.org/downloads/
    pause
    exit /b 1
)

:: 显示Python版本
echo 检测到Python版本:
python --version
echo.

:: 检查依赖
echo 检查依赖包...
python -c "import cv2, numpy, PIL" 2>nul
if %errorlevel% neq 0 (
    echo [提示] 正在安装依赖包...
    pip install -r requirements.txt
    if %errorlevel% neq 0 (
        echo [错误] 依赖安装失败，请手动运行: pip install -r requirements.txt
        pause
        exit /b 1
    )
    echo 依赖安装完成!
    echo.
)

echo 启动程序...
echo.
python main.py

if %errorlevel% neq 0 (
    echo.
    echo [错误] 程序运行出错，错误码: %errorlevel%
    pause
)
