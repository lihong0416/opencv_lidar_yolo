# config_tools 公共模块

为各标定工具提供共享的功能组件，便于统一管理和后续整合。

## 模块结构

```
common/
├── __init__.py         # 包初始化，导出公共接口（启动时先加载一次 device_mapping）
├── constants.py        # 常量定义（相机映射、箱型、分辨率等，映射优先从 device_mapping 加载）
├── device_mapping.py   # 设备 ID<->名称 映射表加载（可配置，一般不变）
├── camera_config.py    # 相机配置管理（内参加载、畸变校正）
├── device_scanner.py   # 设备扫描（扫描配置文件）
├── image_utils.py      # 图像处理工具
├── config/             # 本地配置目录
│   ├── device_mapping.csv   # 设备 ID 与名称映射表（仅 id,name，可配置）
│   ├── 652_camera_config.py
│   ├── 653_camera_config.py
│   ├── 654_camera_config.py
│   └── 655_camera_config.py
└── README.md           # 本文档
```

## 安装依赖

在 `config_tools` 根目录下运行:

```bash
pip install -r requirements.txt
```

## 使用方法

### 1. 导入方式

在各标定工具的 `main.py` 中添加路径并导入：

```python
import sys
import os

# 添加 common 包路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from common import (
    CameraConfigManager,
    SIDE_CAMERA_MAPPING,
    HIGHVIEW_CAMERA_MAPPING,
    ALL_CAMERA_MAPPING,
    # ... 其他需要的内容
)
```

### 2. 相机配置管理

```python
from common import CameraConfigManager

# 使用本地配置（默认，推荐）
# 配置文件从 common/config/ 目录加载
config_manager = CameraConfigManager()  # 等价于 config_type='local'

# 使用工作空间中的配置（如需要从源代码中读取）
config_manager = CameraConfigManager(config_type='side_safety')

# 获取可用设备列表
devices = config_manager.get_available_devices()
# 返回: ['652', '653', '654', '655']

# 切换设备
config_manager.switch_device('654')

# 获取相机内参
intrinsics = config_manager.get_config('C14')  # 返回 CameraIntrinsics 对象
print(intrinsics.matrix)       # 内参矩阵
print(intrinsics.dist_coeffs)  # 畸变系数

# 畸变校正
undistorted = config_manager.undistort_image(image, 'C14')

# 更新配置（用于标定后保存）
config_manager.update_config('C4', new_matrix, new_dist)
config_manager.save_to_file()
```

### 3. 设备/相机映射（可配置，启动时加载一次）

相机 ID 与名称的映射优先从 `common/config/device_mapping.csv` 加载；未配置或加载失败时使用内置默认。各节点应在启动时加载一次该映射表，再读取畸变等其它配置。

```python
from common import (
    load_device_mapping,       # 加载映射表（启动时调用一次）
    reload_mapping,            # 重新加载（例如修改 CSV 后）
    get_camera_id_to_name,     # ID -> 相机名
    get_camera_name_to_id,     # 相机名 -> ID
    get_all_id_to_name,        # 全部设备 ID -> 名称
    get_all_name_to_id,        # 全部设备 名称 -> ID
    get_mapping_path,          # 默认 CSV 路径
    # 以下由映射表参与构建（与上面一致，供兼容）
    HIGHVIEW_CAMERA_MAPPING,
    SIDE_CAMERA_MAPPING,
    STACK_LAND_CAMERA_MAPPING,
    ALL_CAMERA_MAPPING,
    ID_TO_CAMERA,
)
```

映射表格式（`config/device_mapping.csv`）：仅需两列 `id,name`，一行一个设备。相机为名称以 `C` 开头的行。

### 4. 辅助函数

```python
from common import (
    get_camera_display_list,           # 获取相机显示列表 [(显示名, 相机名), ...]
    get_valid_box_types_for_side_camera,  # 获取侧面相机可选箱型
)

# 获取侧面相机列表
cameras = get_camera_display_list(SIDE_CAMERA_MAPPING)
# 返回: [('C14(25)', 'C14'), ('C15(26)', 'C15'), ...]

# 获取 C14 可选的箱型
box_types = get_valid_box_types_for_side_camera('C14')
# 返回: ['40ft', '45ft']
```

### 5. 设备扫描

```python
from common import DeviceScanner, get_workspace_root

# 获取工作空间根目录
workspace = get_workspace_root()

# 创建扫描器
scanner = DeviceScanner()

# 扫描指定类型的设备配置
devices = scanner.scan_devices('side_safety')

# 获取配置文件路径
config_path = scanner.get_config_path('side_safety', '654')
```

### 6. 图像工具

```python
from common import (
    undistort_image,
    check_resolution_2k,
    load_image_safe,
)

# 安全加载图像
image, error = load_image_safe('path/to/image.png')

# 检查分辨率
is_2k, width, height = check_resolution_2k(image)

# 畸变校正
undistorted = undistort_image(image, camera_matrix, dist_coeffs)
```

## 支持的配置类型

| 类型 | 路径 | 说明 |
|------|------|------|
| `side_safety` | `src/algl_side_safety_package/.../configs` | 侧面安全检测 |
| `truck_detect` | `src/algl_truck_detect_package/.../configs` | 集卡检测 |
| `gantry_collision` | `src/algl_gantry_collision_detect_package/.../configs` | 大车防撞 |
| `stack_land` | `src/algl_stack_land_detect_package/.../configs` | 堆场着箱 |
| `gantry_position` | `src/algl_gantry_position_package/.../configs` | 大车定位 |

## 相机映射表

### 俯视相机
| 相机名 | ID |
|--------|-----|
| C8 | 19 |
| C9 | 20 |
| C22 | 38 |

### 侧面相机
| 相机名 | ID |
|--------|-----|
| C14 | 25 |
| C15 | 26 |
| C16 | 27 |
| C17 | 28 |

### 堆场着箱相机
| 相机名 | ID | 位置 |
|--------|-----|------|
| C4 | 15 | 左下 |
| C5 | 16 | 右下 |
| C6 | 17 | 右上 |
| C7 | 18 | 左上 |

## 本地配置文件

`common/config/` 目录下存放：

- **device_mapping.csv** — 设备 ID 与名称映射表（仅 `id,name` 两列，可配置；一般不变）。相机为名称以 `C` 开头的行；其它设备（雷达、IMU、PLC 等）也在此表内，供雷达标定等工具使用。
- **calibration_tool_config.json** — 雷达标定工具配置，如 `lvx_merge_frames`（LVX 转换时叠加帧数，默认 20）。
- **XXX_camera_config.py** — 各机台相机内参（畸变等）：
  - `652_camera_config.py` - 652号机台
  - `653_camera_config.py` - 653号机台
  - `654_camera_config.py` - 654号机台
  - `655_camera_config.py` - 655号机台

使用 `config_type='local'` (默认) 时，会从本目录加载相机配置。各节点应先加载一次映射表，再读取畸变等其它配置。

### 添加新机台配置

1. 在 `common/config/` 目录下创建 `XXX_camera_config.py` 文件
2. 按照现有配置文件的格式添加相机内参
3. 重启工具即可识别新机台
