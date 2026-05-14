# yolo_opencv_lidar_pro

> 基于 YOLO / ONNXRuntime / OpenCV / LiDAR 点云 / ROS2 的 RTG 大车防撞、人员检测、分割识别、测距标定与动态 ROI 工程。

本项目包含两类代码：

1. **本地离线测试工具**：用于 YOLO 检测、YOLO 分割、ONNX 推理、图片/视频测试、ROI 绘制、单目测距拟合、LVX/PCD 点云转换与离线点云算法验证。
2. **ROS2 工程部署代码**：用于真实 RTG 设备上的相机、雷达、PLC、RTK、IMU、算法节点与系统监控等模块联动。

项目当前以工程调试和现场部署为主，很多脚本采用**硬编码路径**方式配置输入、输出和模型文件。迁移到新电脑或新服务器时，需要先修改脚本顶部的路径和设备参数。

---

## 1. 项目功能概览

### 1.1 大车防撞视觉检测

对应目录：`dachefangzhuang/`

主要功能：

- YOLO 检测模型 `.pt` / `.onnx` 推理；
- 支持图片、视频、文件夹三种输入；
- 支持检测区域裁剪；
- 支持 ROI 待测区域交集比例计算；
- 支持单目像素距离估计；
- 支持输出带框结果图和结果视频；
- 支持 YOLO 数据集转换、标签清洗、图片抽帧、图片合成视频等辅助操作。

当前检测类别顺序需要与训练时 `data.yaml` 保持一致：

```yaml
names:
  0: car
  1: container
  2: fence
  3: garbage
  4: ladder
  5: person
  6: rtg
  7: traffic_cones
  8: truck
  9: bigtruck
```

核心脚本：

| 脚本 | 作用 |
|---|---|
| `testyolo_fianddistance_algl_onnx.py` | YOLO11 ONNX 检测 + ROI 交集比例 + 单目测距，适合最终效果验证 |
| `test_yolo_onnx.py` | YOLO ONNX 检测测试，支持图片/视频/文件夹 |
| `test_yolo.py` | YOLO `.pt` 模型检测测试 |
| `ROI_reset.py` | 手工绘制/修正待测 ROI 区域 |
| `yolo_data_txt.py` | 数据集划分与 YOLO txt 标签生成/整理 |
| `truck8_to_9.py` | 将指定 truck 类别标签从 8 重映射为 9 |
| `jpg_to_mp4.py` | 将图片序列合成为 mp4 视频 |

---

### 1.2 YOLO 分割模型测试

对应目录：`fenge_model/`

当前分为两套分割模型：

```text
fenge_model/
├── C18C19fenge_model/      # C18/C19 视角分割模型
└── C22C23fenge_model/      # C22/C23 视角分割模型
```

主要功能：

- YOLO11 分割模型 `.pt` / `.onnx` 测试；
- 支持图片、批量图片、视频输入；
- 支持 C18/C19 裁剪区域控制；
- 支持 C22/C23 畸变矫正开关；
- 输出带分割 mask 的图片或视频。

核心脚本：

| 脚本 | 作用 |
|---|---|
| `C18C19fenge_model/test_onnx_se.py` | C18/C19 ONNX 分割推理 |
| `C18C19fenge_model/test_yolo11_seg.py` | C18/C19 `.pt` 分割推理 |
| `C22C23fenge_model/test_onnx_se.py` | C22/C23 ONNX 分割推理，支持畸变矫正 |
| `C22C23fenge_model/test_yolo11_seg.py` | C22/C23 `.pt` 分割推理 |
| `C22C23fenge_model/ROI_reset.py` | C22/C23 分割相关 ROI 绘制/修正 |

---

### 1.3 点云与 LiDAR 离线测试

对应目录：`dianyun/`

主要功能：

- LVX 点云数据转换为 PCD；
- 打开和查看 PCD 点云；
- 离线加载 ROS2 工程中的 `lidar_service.py`；
- 使用本地 PCD 模拟现场雷达输入；
- 输出过滤后的点云、CSV 日志和调试结果；
- 用于验证散点过滤、线状噪声过滤、目标聚类、最近距离计算等逻辑。

核心脚本：

| 脚本 | 作用 |
|---|---|
| `lvx_to_pcd.py` | 将 `.lvx` 文件转换为 `.pcd` 文件 |
| `open_3D_PCD.py` | 打开并可视化 PCD 点云 |
| `test_lida.py` | 本地加载 ROS2 中的 `lidar_service.py` 做离线点云算法验证 |
| `lvx_convert/` | 早期 LVX 转换、标定、检测测试工具 |

常用调参项位于 ROS2 配置文件中，例如：

```text
ws_ros2_rtg/ws_ros2_rtg/src/algl_gantry_collision_detect_package/
└── algl_gantry_collision_detect_package/configs/650.py ~ 655.py
```

典型 LiDAR 参数包括：

```python
LIDAR_X_MAX
LIDAR_X_MIN
LIDAR_Z_MIN
LIDAR_X_THRESHOLD
LIDAR_Z_THRESHOLD
LIDAR_OBJECT_VOXEL_SIZE
LIDAR_OBJECT_MIN_POINTS
LIDAR_OBJECT_MIN_VOXELS
LIDAR_OBJECT_MIN_Y_SPAN
LIDAR_OBJECT_MIN_Z_SPAN
LIDAR_OBJECT_MAX_LINE_RATIO
LIDAR_X_MIN_VALID_POINTS
```

---

### 1.4 动态 ROI 纯算法方案

对应目录：`dynamic_ROI/roi_pure_algorithm/`

该模块用于 C22/C23 等侧视场景下，让 ROI 曲线跟随黄色轨道线或目标位置动态变化。它不依赖深度学习模型，主要依靠模板曲线、传感器映射和局部图像搜索。

推荐流程：

1. 使用 `01_annotate_template_hardcoded.py` 手工点击曲线点，生成模板曲线或标定样本 JSON；
2. 使用 `02_fit_sensor_mapping_hardcoded.py` 根据传感器数据拟合控制点偏移映射，生成 `mapping_*.npz`；
3. 使用 `03_runtime_track_curve_hardcoded.py` 读取图片/视频/传感器日志，输出动态曲线跟踪结果。

可视化语义：

| 颜色 | 含义 |
|---|---|
| 蓝色线 | 传感器先验预测曲线 |
| 绿色线 | 图像局部搜索后的最终曲线 |
| 黄色点 | 局部搜索采样点 |

---

### 1.5 单目测距标定

对应目录：`find_distance/`

主要用于根据人工点击的像素位置和实测距离，拟合像素到距离的多项式函数。

核心脚本：

| 脚本 | 作用 |
|---|---|
| `distance_base_left.py` | 以左侧为基准进行像素-距离拟合 |
| `distance_base_right.py` | 以右侧为基准进行像素-距离拟合 |
| `test_distance.py` | 测距公式测试 |
| `caijian.py` | 图像裁剪辅助脚本 |

脚本会尝试多阶多项式，并通过 LOOCV RMSE、Train RMSE、MAE 等指标选择较稳的拟合结果。

---

### 1.6 X-AnyLabeling 自动标注辅助

对应目录：`x_anylabeling/X-AnyLabeling-main/`

核心脚本：

| 脚本 | 作用 |
|---|---|
| `yolo_auto_detect_seg.py` | YOLO 检测框 + SAM 分割，自动生成 X-AnyLabeling 可读取的 polygon JSON |

主要用途：

- 批量图片自动生成标注初稿；
- 使用 YOLO 检测目标位置；
- 使用 SAM 根据检测框生成 polygon；
- 输出 X-AnyLabeling JSON；
- 减少人工逐点标注工作量。

---

### 1.7 ROS2 RTG 部署工程

对应目录：`ws_ros2_rtg/ws_ros2_rtg/`

这是完整 ROS2 工作空间，主要面向现场 RTG 多节点部署。

核心模块：

| ROS2 包 | 作用 |
|---|---|
| `rtg_camera_package` | 网络相机 ROS 节点 |
| `rtg_plc_package` | PLC 通信节点 |
| `rtg_rtk_package` | RTK 定位节点 |
| `rtg_imu_package` | IMU 惯性检测节点 |
| `rtg_main_package` | RTG 主控节点 |
| `algl_gantry_collision_detect_package` | 大车防撞检测节点，融合相机与雷达逻辑 |
| `algl_person_detect_package` | 人员检测节点 |
| `algl_side_safety_package` | 侧面安全检测、点云防砸等节点 |
| `algl_stack_land_detect_package` | 着箱/箱角线检测节点 |
| `algl_stack_scan_package` | 堆场扫描算法节点 |
| `algl_truck_detect_package` | 集卡/车辆检测节点 |
| `algl_truck_ocr_package` | 集卡 OCR 识别节点 |
| `algorithms_package` | YOLO、OCR、分割等算法复用封装 |
| `rtg_dao_package` | 数据库访问层 |
| `rtg_monitor_package` | 系统资源监控与定时任务 |
| `rtg_performance_monitor_package` | 节点性能监控 |
| `rtg_algorithm_interfaces` | 算法消息接口 |
| `sensor_device_interfaces` | 传感设备消息接口 |

大车防撞典型设备映射：

| 设备 | 说明 | area_code |
|---|---|---|
| C21 / L21 | 大车前左 | 1 |
| C20 / L20 | 大车前右 | 2 |
| C18 / L18 | 大车后左 | 3 |
| C19 / L19 | 大车后右 | 4 |

典型输出消息字段：

```text
area_code        区域编号
camera_id        相机 ID
object_list      目标列表
has_object       是否存在障碍物
has_person       是否存在人员
object_distance  最近障碍物距离，单位 m
state            区域检测状态：0=关闭，1=正常运行，2=故障
```

---

### 1.8 标定与配置工具

对应目录：`HIT_tools-master/hit_tools/`

该目录是与 ROS2 工作空间解耦的工具集，可用于本地独立运行。

主要工具：

| 工具目录 | 作用 |
|---|---|
| `stack_land_config/` | 着箱标定工具 |
| `calibration_tool/` | 大车防撞雷达标定工具，支持 LVX/PCD、变换矩阵与配置生成 |
| `gantry_collision_config/` | 大车防撞视觉像素-距离标定工具 |
| `anti_truck_cabin_config/` | 车头防砸区域标定工具 |
| `hikvision_downloader/` | 海康设备相关下载/取流工具 |
| `common/` | 设备映射、相机配置、主题样式等公共模块 |

启动主界面：

```bash
cd HIT_tools-master/hit_tools
python launcher.py
```

---

## 2. 目录结构

```text
yolo_opencv_lidar_pro/
├── dachefangzhuang/                    # 大车防撞 YOLO 检测、ONNX 推理、测距、ROI、本地测试
│   ├── model/                          # 检测模型 .pt / .onnx
│   ├── output/                         # 输出图片/视频
│   ├── testyolo_fianddistance_algl_onnx.py
│   ├── test_yolo_onnx.py
│   ├── test_yolo.py
│   ├── ROI_reset.py
│   ├── yolo_data_txt.py
│   ├── truck8_to_9.py
│   └── jpg_to_mp4.py
│
├── fenge_model/                        # YOLO 分割模型测试
│   ├── C18C19fenge_model/
│   └── C22C23fenge_model/
│
├── dianyun/                            # LiDAR 点云转换、PCD 查看、离线算法验证
│   ├── lvx_convert/
│   ├── lider_pcd/
│   ├── lvx_to_pcd.py
│   ├── open_3D_PCD.py
│   └── test_lida.py
│
├── dynamic_ROI/                        # 动态 ROI 纯算法方案
│   └── roi_pure_algorithm/
│       ├── 01_annotate_template_hardcoded.py
│       ├── 02_fit_sensor_mapping_hardcoded.py
│       ├── 03_runtime_track_curve_hardcoded.py
│       └── ROI_reset.md
│
├── find_distance/                      # 像素-距离拟合与测距标定
│   ├── distance_base_left.py
│   ├── distance_base_right.py
│   └── test_distance.py
│
├── HIT_tools-master/                   # 标定、配置、下载等独立工具集
│   └── hit_tools/
│
├── ws_ros2_rtg/                        # ROS2 RTG 工程部署代码
│   └── ws_ros2_rtg/
│       ├── src/
│       ├── requirements.txt
│       ├── requirements-torch.txt
│       ├── build.sh
│       ├── device_launch.py
│       └── project_launch.py
│
└── x_anylabeling/                      # X-AnyLabeling 自动标注辅助脚本
    └── X-AnyLabeling-main/
```

---

## 3. 环境要求

### 3.1 Windows 本地调试环境

适用于：YOLO/ONNX 测试、分割测试、测距、点云转换、自动标注等离线脚本。

推荐环境：

```text
Windows 10/11
Python 3.10+
CUDA / cuDNN，可选
NVIDIA GPU，可选
```

常用依赖：

```bash
pip install opencv-python numpy tqdm ultralytics onnxruntime matplotlib pandas scipy open3d
```

如果需要 GPU 版 ONNXRuntime：

```bash
pip install onnxruntime-gpu
```

如果使用 YOLO + SAM 自动标注：

```bash
pip install ultralytics opencv-python numpy
```

注意：`onnxruntime-gpu`、CUDA、cuDNN 版本必须匹配，否则可能出现 `onnxruntime_providers_cuda.dll`、`cublasLt64_*.dll` 等动态库加载失败问题。项目中的 ONNX 测试脚本已经加入了 Windows 下 CUDA/cuDNN DLL 预加载逻辑。

---

### 3.2 Linux / ROS2 部署环境

适用于：`ws_ros2_rtg/ws_ros2_rtg/`。

推荐环境：

```text
Ubuntu 22.04.x
ROS2 Humble
Python 3.10.12
PostgreSQL
GStreamer
Livox-SDK / livox_ros_driver2
```

安装系统依赖示例：

```bash
sudo apt update
sudo apt install -y postgresql
sudo apt install -y \
  gstreamer1.0-tools \
  gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good \
  gstreamer1.0-plugins-bad \
  gstreamer1.0-plugins-ugly \
  gstreamer1.0-libav \
  libgstreamer1.0-dev \
  libgstreamer-plugins-base1.0-dev
```

ROS2 Humble 安装请参考官方流程。安装完成后建议写入 `~/.bashrc`：

```bash
source /opt/ros/humble/setup.bash
```

安装 Python 依赖：

```bash
cd ws_ros2_rtg/ws_ros2_rtg
pip install --no-cache-dir -r requirements.txt
pip install --no-cache-dir -r requirements-torch.txt
```

如果 `requirements.txt` 中的 `HCNetSDK-python` 路径不是当前机器路径，需要先修改为真实 whl 文件路径，例如：

```text
HCNetSDK-python @ file:///home/xxx/ws_ros2_rtg/third_party/dist/HCNetSDK_python-1.0.0-py3-none-manylinux1_x86_64.whl
```

---

## 4. 快速运行

### 4.1 大车防撞 ONNX 检测 + 测距

修改脚本顶部配置：

```python
RUN_MODE = "video"      # image / video / dir
WEIGHTS = r"模型路径.onnx"
IMAGE_SOURCE = r"图片路径"
VIDEO_SOURCE = r"视频路径"
DIR_SOURCE = r"图片文件夹路径"
SAVE_DIR = r"输出目录"

ENABLE_CROP = True
CROP_X1 = 600
CROP_Y1 = 0
CROP_X2 = 2560
CROP_Y2 = 1440

ENABLE_RATIO = True
ENABLE_DISTANCE = True
EDGE_POINT_MODE = "right"  # left / right
```

运行：

```bash
cd dachefangzhuang
python testyolo_fianddistance_algl_onnx.py
```

输出默认保存在：

```text
dachefangzhuang/output/
```

---

### 4.2 YOLO ONNX 普通检测

```bash
cd dachefangzhuang
python test_yolo_onnx.py
```

需要重点修改：

```python
RUN_MODE
WEIGHTS
IMAGE_SOURCE / VIDEO_SOURCE / DIR_SOURCE
SAVE_DIR
CONF_THRES
IOU_THRES
ENABLE_CROP
CROP_X1, CROP_Y1, CROP_X2, CROP_Y2
```

---

### 4.3 YOLO 分割模型测试

C18/C19：

```bash
cd fenge_model/C18C19fenge_model
python test_onnx_se.py
```

C22/C23：

```bash
cd fenge_model/C22C23fenge_model
python test_onnx_se.py
```

常改参数：

```python
TEST_MODE = "video"      # image / batch / video
SOURCE_PATH = r"输入图片、视频或目录"
OUTPUT_DIR = r"输出目录"
CONF_THRESHOLD = 0.6
SHOW_VIDEO = False
ENABLE_RECTIFY = False   # C22/C23 畸变矫正开关
RTG_CODE = "655"
CAMERA_ID = 39
```

---

### 4.4 ROI 重新绘制

```bash
cd dachefangzhuang
python ROI_reset.py
```

常改参数：

```python
IMAGE_PATH = r"待绘制 ROI 的图片"
SAVE_DIR = r"ROI JSON 输出目录"
SERVER_CODE = "654"
DEVICE_ID = 30
ENABLE_CROP = True
CROP_X1, CROP_Y1, CROP_X2, CROP_Y2
```

鼠标点击多边形点后，根据脚本提示保存结果。

---

### 4.5 LVX 转 PCD

```bash
cd dianyun
python lvx_to_pcd.py
```

常改参数：

```python
LVX_PATH = r"输入 .lvx 文件"
OUT_PCD_PATH = r"输出 .pcd 文件"
Y_REVERSE = True
```

---

### 4.6 离线测试 LiDAR 算法

```bash
cd dianyun
python test_lida.py
```

常改参数：

```python
WORKSPACE_SRC
ALGORITHMS_PACKAGE_ROOT
GANTRY_PACKAGE_ROOT
SERVICE_PY
CONFIG_PY
INPUT_PCD_PATH
SAVE_CSV_PATH
SAVE_DEBUG_DIR
LIDAR_ID
WINDOW_SIZE
CHUNK_POINTS
ALARM_X
SAVE_FILTERED_PCD
```

该脚本会动态加载 ROS2 工程中的 `lidar_service.py` 和指定设备配置文件，用本地 PCD 模拟雷达帧进行调试。

---

### 4.7 动态 ROI 流程

```bash
cd dynamic_ROI/roi_pure_algorithm
```

第一步：标注模板曲线或样本曲线。

```bash
python 01_annotate_template_hardcoded.py
```

第二步：拟合传感器映射。

```bash
python 02_fit_sensor_mapping_hardcoded.py
```

第三步：运行动态曲线跟踪。

```bash
python 03_runtime_track_curve_hardcoded.py
```

---

### 4.8 生成 X-AnyLabeling JSON 自动标注

```bash
cd x_anylabeling/X-AnyLabeling-main
python yolo_auto_detect_seg.py
```

常改参数：

```python
IMAGE_DIR = Path(r"图片目录")
DET_MODEL = r"YOLO 检测模型 .pt"
SAM_MODEL = r"SAM 模型 .pt"
OUT_JSON_DIR = IMAGE_DIR
DEVICE = "0"
CONF = 0.5
IOU = 0.45
MAX_POLYGON_POINTS = 100
CREATE_EMPTY_JSON = True
OVERWRITE_JSON = True
```

运行后，图片同级目录会生成 X-AnyLabeling 可直接读取的 `.json` 标注文件。

---

### 4.9 ROS2 工程编译与启动

进入工作空间：

```bash
cd ws_ros2_rtg/ws_ros2_rtg
```

安装依赖并编译：

```bash
pip install --no-cache-dir -r requirements.txt
pip install --no-cache-dir -r requirements-torch.txt
./build.sh
source install/setup.bash
```

也可以手动执行：

```bash
rosdep install -i --from-path src --rosdistro humble -y
colcon build --symlink-install --cmake-args -DCMAKE_BUILD_TYPE=Debug -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
source install/setup.bash
```

启动大车防撞 v2 节点：

```bash
ros2 launch algl_gantry_collision_detect_package gantry_collision_detect_node_launch_v2.py
```

启动大车定位节点：

```bash
ros2 launch algl_gantry_position_package gantry_position_node_launch.py
```

启动人员检测节点：

```bash
ros2 launch algl_person_detect_package person_detect_node_launch.py
```

启动相机节点：

```bash
ros2 launch rtg_camera_package rtg_camera_node_launch.py
```

---

## 5. 关键配置说明

### 5.1 设备配置文件

大车防撞设备配置位于：

```text
ws_ros2_rtg/ws_ros2_rtg/src/algl_gantry_collision_detect_package/
└── algl_gantry_collision_detect_package/configs/
    ├── 650.py
    ├── 651.py
    ├── 652.py
    ├── 653.py
    ├── 654.py
    └── 655.py
```

这些文件通常需要根据现场设备调整：

| 配置项 | 含义 |
|---|---|
| `DIS_K` | 视觉像素到距离的拟合参数 |
| `DIS_TRUCK_K` | 集卡/车辆测距拟合参数 |
| `DEVICE_2_AREA` | 相机/雷达设备 ID 到区域编号映射 |
| `DETECT_AREA` | 大车防撞视觉检测 ROI 区域 |
| `DETECT_TRUCK_AREA` | 集卡检测 ROI 区域 |
| `SIDE_DEVICE_2_AREA` | 侧视设备到区域映射 |
| `SIDE_DETECT_TRUCK_AREA` | 侧视集卡检测区域 |
| `TRANSFORM_MATRICES` | LiDAR 点云坐标变换矩阵 |
| `DET_CROP_DICT` | 检测模型裁剪区域 |
| `SEG_CROP_DICT` | 分割模型裁剪区域 |
| `LIDAR_*` | 点云过滤、聚类、距离阈值等参数 |

---

### 5.2 裁剪区域说明

常见 2560×1440 图像裁剪示例：

```python
# C18: 700, 0, 2410, 1440
# C19: 150, 0, 1900, 1440
# C20: 250, 0, 1950, 1440
# C21: 680, 0, 2320, 1440
```

如果只裁左边，不裁右边：

```python
CROP_X1 = 左侧裁剪像素
CROP_Y1 = 0
CROP_X2 = 原图宽度
CROP_Y2 = 原图高度
```

如果只裁右边，不裁左边：

```python
CROP_X1 = 0
CROP_Y1 = 0
CROP_X2 = 右侧保留到的 x 坐标
CROP_Y2 = 原图高度
```

---

### 5.3 测距参考点说明

`EDGE_POINT_MODE` 只决定使用目标框哪一侧作为参考点：

```python
EDGE_POINT_MODE = "left"   # 目标框左边界中点
EDGE_POINT_MODE = "right"  # 目标框右边界中点
```

距离计算时应保证：

1. 参考点坐标映射回原图坐标；
2. 使用与当前相机、当前裁剪方式一致的拟合参数；
3. 如果统一按左侧为基准测距，需要重新用对应规则拟合 `DIS_K`；
4. 裁剪只改变输入视野，不能直接沿用错误坐标系下的测距公式。

---

## 6. 数据、模型与输出

### 6.1 模型文件

检测模型示例：

```text
dachefangzhuang/model/
├── best_0513_C18C21_mubiaojiance.pt
└── best_0513_C18C21_mubiaojiance.onnx
```

分割模型示例：

```text
fenge_model/C18C19fenge_model/model/
fenge_model/C22C23fenge_model/model/
```

建议：

- `.pt` 用于 Ultralytics 原生测试；
- `.onnx` 用于部署和 ONNXRuntime 推理；
- 大模型文件不建议直接提交普通 Git，可考虑 Git LFS 或单独模型目录管理。

### 6.2 输出目录

常见输出：

```text
dachefangzhuang/output/image/
dachefangzhuang/output/video/
fenge_model/*/output/
dianyun/output/
```

建议将输出目录加入 `.gitignore`，避免大量测试结果进入版本库。

---

## 7. 常见问题

### 7.1 ONNXRuntime GPU 加载失败

常见报错：

```text
Error loading onnxruntime_providers_cuda.dll
cublasLt64_*.dll missing
```

处理方式：

1. 确认安装的是 `onnxruntime-gpu`，不是 CPU 版 `onnxruntime`；
2. 确认 CUDA、cuDNN 与 ONNXRuntime 版本匹配；
3. Windows 下可参考 `testyolo_fianddistance_algl_onnx.py` 中的 `preload_onnxruntime_cuda_dlls()`；
4. 如果只是临时测试，可设置 `USE_GPU = False` 改用 CPU。

---

### 7.2 路径读取失败或中文路径乱码

OpenCV 在部分 Windows 环境下读取中文路径可能失败。建议：

- 尽量使用英文路径；
- 或使用 `np.fromfile + cv2.imdecode` 方式读取图片；
- 确认脚本文件保存为 UTF-8 编码。

---

### 7.3 检测框距离不对

优先检查：

1. 当前相机 ID 是否正确；
2. 裁剪区域是否与拟合测距时一致；
3. 参考点是左边界还是右边界；
4. 是否把裁剪图坐标正确映射回原图坐标；
5. 是否使用了对应设备的 `DIS_K` 参数；
6. ROI 点坐标是原图坐标还是裁剪后坐标。

---

### 7.4 点云散点误报

优先检查以下参数：

```python
LIDAR_OBJECT_MIN_POINTS
LIDAR_OBJECT_MIN_VOXELS
LIDAR_OBJECT_MIN_Y_SPAN
LIDAR_OBJECT_MIN_Z_SPAN
LIDAR_OBJECT_MAX_LINE_RATIO
LIDAR_X_MIN_VALID_POINTS
WINDOW_SIZE
```

调参方向：

- 只过滤孤立散点：优先增大 `LIDAR_OBJECT_MIN_POINTS`、`LIDAR_OBJECT_MIN_VOXELS`；
- 不想过滤线状目标：不要把 `LIDAR_OBJECT_MAX_LINE_RATIO` 设得过小；
- 目标太小被过滤：适当降低 `MIN_POINTS`、`MIN_VOXELS` 或 span 阈值；
- 抖动严重：适当增大 `WINDOW_SIZE`。

---

### 7.5 YOLO 类别错乱

需要保证以下几处类别顺序完全一致：

1. 训练时的 `data.yaml`；
2. 推理脚本中的 `CLASS_NAMES`；
3. 标签 txt 中的类别 ID；
4. 自动标注脚本中的 `CLASS_REMAP`；
5. ROS2 算法配置中的模型类别解释逻辑。

只要类别顺序不一致，就可能出现“集卡被识别成叉车/人/雪糕筒”等问题。

---

## 8. 开发建议

### 8.1 路径配置建议

当前脚本多数使用硬编码路径，优点是现场调试直接，缺点是换机器需要逐个改。后续可以逐步改为：

```text
config.yaml / argparse 命令行参数 / .env 环境变量
```

建议优先改造以下脚本：

```text
dachefangzhuang/testyolo_fianddistance_algl_onnx.py
dachefangzhuang/test_yolo_onnx.py
fenge_model/*/test_onnx_se.py
dianyun/test_lida.py
x_anylabeling/X-AnyLabeling-main/yolo_auto_detect_seg.py
```

### 8.2 Git 管理建议

建议忽略：

```gitignore
.idea/
__pycache__/
*.pyc
output/
*.mp4
*.avi
*.dav
*.pcd
*.lvx
*.onnx
*.pt
node_logs/
build/
install/
log/
```

模型文件、现场视频、点云数据体积较大，建议用单独目录、网盘、NAS 或 Git LFS 管理。

---

## 9. 项目交接重点

接手本项目时，优先确认以下信息：

1. 当前现场服务器编号：`650 / 651 / 652 / 653 / 654 / 655`；
2. 当前相机 ID 与实际视角：C18、C19、C20、C21、C22、C23；
3. 当前 LiDAR ID 与区域对应关系；
4. 当前使用的检测模型、分割模型、ONNX 模型版本；
5. 当前裁剪区域和 ROI 区域是否已对齐；
6. 当前测距公式是否针对最新裁剪和参考点重新拟合；
7. ROS2 中 `configs/*.py` 是否和本地测试脚本保持一致；
8. 输出结果是否需要同时保存原图、裁剪图、过滤点云和 CSV 调试日志。

---

## 10. 版本记录建议

后续可以按以下格式记录变更：

```markdown
## [版本号] - 日期

### 新增
- 新增 XX 功能。

### 优化
- 优化 XX 模块逻辑。

### 修复
- 修复 XX 问题。

### 注意
- 本版本需要同步修改 XX 配置。
```

推荐版本号规则：

```text
主版本.功能版本.修复版本
例如：1.2.3
```

---

## 11. 备注

本 README 根据当前项目目录和脚本内容整理，重点服务于工程复现、现场调试和后续交接。由于项目中存在大量本地绝对路径，首次运行前必须先检查脚本顶部的路径、模型、设备编号、裁剪区域、ROI 坐标和测距参数。
