# config_tools 标定与配置工具集

本目录包含与 ROS2 工作空间解耦的标定、配置工具，可在本地独立部署运行。各工具共享公共模块 `common`（设备映射、相机配置、图像工具、统一主题等）。

## 主界面启动

在 `config_tools` 根目录运行：

```bash
python launcher.py
```

从主界面可切换并启动各标定工具；关闭子工具窗口即返回主界面。各工具也可单独直接启动（见下方「运行方式」）。

## 工具列表与命名

| 显示名称 | 目录 | 说明 |
|----------|------|------|
| **着箱标定工具** | `stack_land_config/` | 吊具四角相机（C4/C5/C6/C7）图像去畸变、选点、生成配置 |
| **大车防撞雷达标定工具** | `calibration_tool/` | 雷达地面标定（LVX/PCD）、障碍检测、变换矩阵与配置生成 |
| **大车防撞视觉标定工具** | `gantry_collision_config/` | 大车防撞视觉像素-距离标定 |
| **车头防砸标定工具** | `anti_truck_cabin_config/` | 侧面与俯视相机车头防砸区域标定、配置保存 |

## 统一主题

- 各工具使用 `common/theme.py` 统一配色（深蓝灰背景 + 蓝色强调）。
- tkinter 工具：启动时调用 `apply_ttk_theme(root)`。
- PyQt5（大车防撞雷达标定工具）：使用 `get_pyqt5_stylesheet()` 统一样式。

## 公共机制

- **设备映射表**：`common/config/device_mapping.csv` 记录设备 **ID** 与 **名称**（仅两列，可配置）。相机、雷达等 ID 统一由此表提供；各节点启动时加载一次该映射表，再读取畸变等其它配置。
- **相机配置**：相机内参（畸变等）由 `common/config/XXX_camera_config.py` 或工作空间内各算法包 configs 提供，参见 `common/README.md`。

## 运行方式

- **主界面**：`python launcher.py`（在 `config_tools` 根目录）。
- **着箱标定工具**：`python stack_land_config/main.py` 或从主界面进入（需先 `pip install -r requirements.txt`）。
- **大车防撞雷达标定工具**：`python calibration_tool/main.py` 或从主界面进入；命令行 `python calibration_tool/main.py --cli --lvx <path> --output <dir>`。依赖见 `calibration_tool/requirements.txt`（含 PyQt5、open3d 等）。
- **大车防撞视觉标定工具**：`python gantry_collision_config/main.py` 或见目录内 `run.bat`。
- **车头防砸标定工具**：`python anti_truck_cabin_config/main.py` 或见目录内 `run.bat`。

设备 ID 可参考 `common/config/device_mapping.csv`。

## 依赖

在 `config_tools` 根目录执行：

```bash
pip install -r requirements.txt
```

各子工具若有单独 `requirements.txt`，也需在对应目录安装（如 calibration_tool）。
