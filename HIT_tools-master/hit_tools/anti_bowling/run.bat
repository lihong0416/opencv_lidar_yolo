@echo off
chcp 65001 >nul
title 2D激光叠偏检测可视化

cd /d "%~dp0\.."
echo 启动 2D激光叠偏检测可视化...
python anti_bowling\main.py
pause
