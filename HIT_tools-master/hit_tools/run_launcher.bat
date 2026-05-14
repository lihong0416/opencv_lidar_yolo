@echo off
chcp 65001 >nul
title 标定工具

cd /d "%~dp0"
echo 启动标定工具主界面...
python launcher.py
pause
