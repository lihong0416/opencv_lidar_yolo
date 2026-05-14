@echo off
chcp 65001 >nul
echo ============================================
echo    雷达标定工具 - 打包
echo ============================================
echo.
echo [!] 打包后大小约 500-800MB
echo.

REM 检查 pyinstaller
python -c "import PyInstaller" 2>nul
if errorlevel 1 (
    echo [*] 安装 PyInstaller...
    pip install pyinstaller
    if errorlevel 1 (
        echo [X] 安装失败
        pause
        exit /b 1
    )
)

echo [*] 开始打包...
echo.

python -m PyInstaller --noconfirm ^
    --onedir ^
    --windowed ^
    --name "LidarCalibrationTool" ^
    --hidden-import "open3d" ^
    --hidden-import "open3d.visualization" ^
    --hidden-import "open3d.visualization.gui" ^
    --hidden-import "open3d.visualization.rendering" ^
    --hidden-import "PyQt5" ^
    --hidden-import "PyQt5.QtWidgets" ^
    --hidden-import "PyQt5.QtCore" ^
    --hidden-import "PyQt5.QtGui" ^
    --hidden-import "numpy" ^
    --collect-all "open3d" ^
    --collect-all "PyQt5" ^
    main.py

echo.
if errorlevel 1 (
    echo [X] 打包失败！
    pause
    exit /b 1
)

echo ============================================
echo [OK] 打包完成！
echo.
echo 输出: dist\LidarCalibrationTool\LidarCalibrationTool.exe
echo.
echo 分发时复制整个 LidarCalibrationTool 文件夹
echo ============================================
pause
