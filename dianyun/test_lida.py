# -*- coding: utf-8 -*-
"""
本地测试 lidar_service.py。

功能：
1. 读取单个 PCD 文件；
2. 按固定点数切成多帧；
3. 模拟工程里的连续帧输入；
4. 调用 LidarService；
5. 输出每帧 x_min、过滤后点数、是否报警；
6. 可保存过滤后的点云，方便用 CloudCompare / Open3D 查看。
"""

import os
import sys
import csv
import importlib.util
from pathlib import Path
from typing import List, Tuple

import numpy as np
import open3d as o3d


# =========================================================
# 直接在这里改路径
# =========================================================

# ROS2 工作空间里的 src 目录：这里下面能看到 algorithms_package 和 algl_gantry_collision_detect_package
WORKSPACE_SRC = r"D:\zhenjue_pro\ws_ros2_rtg\ws_ros2_rtg\src"

# algorithms_package 的外层目录：这个目录下面还有一层 algorithms_package\__init__.py
ALGORITHMS_PACKAGE_ROOT = r"D:\zhenjue_pro\ws_ros2_rtg\ws_ros2_rtg\src\algorithms_package"

# algl_gantry_collision_detect_package 的外层目录：这个目录下面还有一层 algl_gantry_collision_detect_package\__init__.py
GANTRY_PACKAGE_ROOT = r"D:\zhenjue_pro\ws_ros2_rtg\ws_ros2_rtg\src\algl_gantry_collision_detect_package"

# 你的 lidar_service.py 路径
SERVICE_PY = r"D:\zhenjue_pro\ws_ros2_rtg\ws_ros2_rtg\src\algl_gantry_collision_detect_package\algl_gantry_collision_detect_package\services\lidar_service.py"

# 你的配置文件路径，比如 655.py
CONFIG_PY = r"D:\zhenjue_pro\ws_ros2_rtg\ws_ros2_rtg\src\algl_gantry_collision_detect_package\algl_gantry_collision_detect_package\configs\655.py"

# 输入 PCD 文件，建议用上一个脚本转换出来的 pcd
INPUT_PCD_PATH = r"D:\app_all\Feishu\data\651_L20.pcd"

# 输出测试结果 CSV
SAVE_CSV_PATH = r"D:\zhenjue_pro\dianyun\output\002.csv"

# 保存过滤后的点云目录
SAVE_DEBUG_DIR = r"D:\zhenjue_pro\dianyun\output\002_debug_filtered_pcd"

# 激光雷达 ID
# 10 / 11 / 36 / 37
LIDAR_ID = 11

# 和工程里保持一致
WINDOW_SIZE = 4

# 单个 PCD 切成多帧时，每帧多少个点
# 这个要根据你实际 LVX 点数调整
# 如果一帧点数太少，可能被过滤掉；太大则相当于时间窗口过长
CHUNK_POINTS = 8000

# 报警阈值，单位跟你的 x_min 一致，一般是米
# 不想判断报警就设置为 None
ALARM_X = 3.0

# 是否保存过滤后的点云
SAVE_FILTERED_PCD = True

# 每隔多少帧打印一次
PRINT_EVERY = 1


def add_project_import_paths():
    """
    本地运行工程代码时，先把依赖包路径加到 sys.path。

    你的 lidar_service.py 里面有：
        from algorithms_package.configs.algl_config_base import AlglGantryCollisionDetectConfig

    所以必须加入：
        D:/.../src/algorithms_package
    而不是只加入 algl_gantry_collision_detect_package 的内层目录。
    """
    paths = [
        WORKSPACE_SRC,
        ALGORITHMS_PACKAGE_ROOT,
        GANTRY_PACKAGE_ROOT,
    ]

    # 根据 SERVICE_PY 自动补一些父目录，增强兼容性
    service_path = Path(SERVICE_PY).resolve()
    for parent in service_path.parents:
        paths.append(str(parent))
        if parent.name == "src":
            paths.append(str(parent / "algorithms_package"))
            paths.append(str(parent / "algl_gantry_collision_detect_package"))
            paths.append(str(parent))
            break

    added = []
    for path in paths:
        if not path:
            continue
        path = str(Path(path).resolve())
        if os.path.exists(path) and path not in sys.path:
            sys.path.insert(0, path)
            added.append(path)

    print("=" * 80)
    print("已加入 Python 搜索路径：")
    for path in added:
        print("  ", path)
    print("=" * 80)

    # 提前检查，失败就能马上知道路径不对
    try:
        import algorithms_package  # noqa: F401
        print("algorithms_package 导入检查：OK")
    except Exception as e:
        print("algorithms_package 导入检查：失败")
        print("当前 sys.path 前 10 项：")
        for path in sys.path[:10]:
            print("  ", path)
        raise e



def patch_gantry_config_accept_extra_fields():
    """
    本地测试兼容补丁：
    如果 655.py 里面新增了 LIDAR_OBJECT_* 这些参数，
    但 algorithms_package 里的 AlglGantryCollisionDetectConfig 还没声明这些字段，
    直接 import 655.py 会报：
        TypeError: __init__() got an unexpected keyword argument ...

    这个补丁只影响当前测试脚本进程，不会改工程源码文件。
    正式部署时，建议还是把这些字段补到 algl_config_base.py 里。
    """
    from dataclasses import fields
    import algorithms_package.configs.algl_config_base as base_cfg

    cls = base_cfg.AlglGantryCollisionDetectConfig

    if getattr(cls, "_local_extra_field_patch_applied", False):
        return

    original_init = cls.__init__
    valid_field_names = {f.name for f in fields(cls)}

    def patched_init(self, *args, **kwargs):
        extra_kwargs = {}

        # 把 dataclass 不认识的新增参数先拿出来
        for key in list(kwargs.keys()):
            if key not in valid_field_names:
                extra_kwargs[key] = kwargs.pop(key)

        # 先走原来的 dataclass 初始化
        original_init(self, *args, **kwargs)

        # 再把新增参数挂到 config 实例上
        for key, value in extra_kwargs.items():
            setattr(self, key, value)

    cls.__init__ = patched_init
    cls._local_extra_field_patch_applied = True

    print("AlglGantryCollisionDetectConfig 兼容补丁：OK，可接收新增 LIDAR_OBJECT_* 参数")


def ensure_lidar_filter_defaults(config):
    """
    如果配置文件没有写新增参数，也给本地测试补默认值。
    lidar_service.py 里本身也用了 getattr 默认值，这里只是为了打印和调试更直观。
    """
    defaults = {
        "LIDAR_OBJECT_VOXEL_SIZE": 0.06,
        "LIDAR_OBJECT_MIN_POINTS": 30,
        "LIDAR_OBJECT_MIN_VOXELS": 8,
        "LIDAR_OBJECT_MIN_Y_SPAN": 0.15,
        "LIDAR_OBJECT_MIN_Z_SPAN": 0.10,
        "LIDAR_OBJECT_MAX_LINE_RATIO":50.0,
        "LIDAR_X_MIN_VALID_POINTS": 20,
        "LIDAR_CLUSTER_MAX_VOXELS_FOR_BFS": 12000,

        #"LIDAR_OBJECT_VOXEL_SIZE": 0.06,
        #"LIDAR_OBJECT_MIN_POINTS": 20,
        #"LIDAR_OBJECT_MIN_VOXELS": 8,
        #"LIDAR_OBJECT_MIN_Y_SPAN": 0.15,
        #"LIDAR_OBJECT_MIN_Z_SPAN": 0.10,
        #"LIDAR_OBJECT_MAX_LINE_RATIO": 6.0,
        #"LIDAR_X_MIN_VALID_POINTS": 30,
        #"LIDAR_CLUSTER_MAX_VOXELS_FOR_BFS": 12000,
    }

    for key, value in defaults.items():
        if not hasattr(config, key):
            setattr(config, key, value)

    print("=" * 80)
    print("当前 LiDAR 有效目标过滤参数：")
    for key in defaults.keys():
        print(f"  {key} = {getattr(config, key)}")
    print("=" * 80)


def load_py_module(py_path: str, module_name: str):
    py_path = str(Path(py_path).resolve())

    if not Path(py_path).exists():
        raise FileNotFoundError(f"文件不存在: {py_path}")

    spec = importlib.util.spec_from_file_location(module_name, py_path)

    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 Python 文件: {py_path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


def points_to_pcd(points: np.ndarray) -> o3d.geometry.PointCloud:
    pcd = o3d.geometry.PointCloud()

    if points is None or points.size == 0:
        return pcd

    points = np.asarray(points, dtype=np.float64)

    valid_mask = np.isfinite(points).all(axis=1)
    points = points[valid_mask]

    if points.shape[0] > 0:
        pcd.points = o3d.utility.Vector3dVector(points[:, :3])

    return pcd


def split_pcd_by_points(
    pcd_path: str,
    chunk_points: int
) -> List[Tuple[str, o3d.geometry.PointCloud]]:
    """
    把一个大 PCD 按固定点数切成多帧。
    """
    if not os.path.isfile(pcd_path):
        raise FileNotFoundError(f"PCD 文件不存在: {pcd_path}")

    pcd = o3d.io.read_point_cloud(pcd_path)
    points = np.asarray(pcd.points)

    if points is None or points.shape[0] == 0:
        raise RuntimeError(f"PCD 里没有点: {pcd_path}")

    valid_mask = np.isfinite(points).all(axis=1)
    points = points[valid_mask]

    frames = []

    total = points.shape[0]
    frame_idx = 0

    for start in range(0, total, chunk_points):
        end = min(start + chunk_points, total)
        frame_points = points[start:end]

        if frame_points.shape[0] == 0:
            continue

        frame_name = f"pcd_frame_{frame_idx:06d}"
        frame_pcd = points_to_pcd(frame_points)

        frames.append((frame_name, frame_pcd))
        frame_idx += 1

    return frames


def safe_len_pcd(pcd):
    if pcd is None:
        return 0
    return len(pcd.points)


def save_results_csv(results, save_csv_path):
    out_dir = os.path.dirname(save_csv_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fieldnames = [
        "frame_idx",
        "frame_name",
        "raw_points",
        "merged_points",
        "filtered_points",
        "x_min",
        "alarm",
    ]

    with open(save_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def main():
    # 关键：先加入工程依赖包路径，解决 algorithms_package 找不到的问题
    add_project_import_paths()

    # 兼容 655.py 中新增的 LIDAR_OBJECT_* 参数，避免 config dataclass 还没更新时报错
    patch_gantry_config_accept_extra_fields()

    # 加载 service 和 config
    service_module = load_py_module(SERVICE_PY, "lidar_service_local")
    config_module = load_py_module(CONFIG_PY, "lidar_config_local")

    if not hasattr(service_module, "LidarService"):
        raise RuntimeError("SERVICE_PY 中没有找到 LidarService")

    if not hasattr(config_module, "config"):
        raise RuntimeError("CONFIG_PY 中没有找到 config 对象")

    LidarService = service_module.LidarService
    config = config_module.config

    # 如果 655.py 没写新增参数，这里补默认值；如果写了，就使用 655.py 里的值
    ensure_lidar_filter_defaults(config)

    if LIDAR_ID not in config.TRANSFORM_MATRICES:
        raise KeyError(
            f"LIDAR_ID={LIDAR_ID} 不在 config.TRANSFORM_MATRICES 中。"
            f"当前可用 ID: {list(config.TRANSFORM_MATRICES.keys())}"
        )

    if SAVE_FILTERED_PCD:
        os.makedirs(SAVE_DEBUG_DIR, exist_ok=True)

    service = LidarService(config, window_size=WINDOW_SIZE)

    frames = split_pcd_by_points(
        pcd_path=INPUT_PCD_PATH,
        chunk_points=CHUNK_POINTS
    )

    print("=" * 80)
    print("开始本地 LiDAR PCD 回放测试")
    print(f"WORKSPACE_SRC    : {WORKSPACE_SRC}")
    print(f"SERVICE_PY       : {SERVICE_PY}")
    print(f"CONFIG_PY        : {CONFIG_PY}")
    print(f"INPUT_PCD_PATH   : {INPUT_PCD_PATH}")
    print(f"LIDAR_ID         : {LIDAR_ID}")
    print(f"WINDOW_SIZE      : {WINDOW_SIZE}")
    print(f"CHUNK_POINTS     : {CHUNK_POINTS}")
    print(f"ALARM_X          : {ALARM_X}")
    print(f"总帧数           : {len(frames)}")
    print("=" * 80)

    results = []

    for frame_idx, (frame_name, pcd) in enumerate(frames):
        raw_points = safe_len_pcd(pcd)

        x_min, merged_pcd, filtered_pcd = service.lidar_continuous_process(
            pcd,
            LIDAR_ID
        )

        merged_points = safe_len_pcd(merged_pcd)
        filtered_points = safe_len_pcd(filtered_pcd)

        if ALARM_X is None:
            alarm = ""
        else:
            alarm = bool(x_min != 9999.0 and x_min < ALARM_X)

        if frame_idx % PRINT_EVERY == 0:
            print(
                f"[{frame_idx:06d}] "
                f"name={frame_name} | "
                f"raw={raw_points:7d} | "
                f"merged={merged_points:7d} | "
                f"filtered={filtered_points:7d} | "
                f"x_min={x_min:8.4f} | "
                f"alarm={alarm}"
            )

        if SAVE_FILTERED_PCD and filtered_pcd is not None and filtered_points > 0:
            out_name = f"filtered_{frame_idx:06d}_xmin_{x_min:.3f}.pcd"
            out_path = os.path.join(SAVE_DEBUG_DIR, out_name)
            o3d.io.write_point_cloud(out_path, filtered_pcd)

        results.append({
            "frame_idx": frame_idx,
            "frame_name": frame_name,
            "raw_points": raw_points,
            "merged_points": merged_points,
            "filtered_points": filtered_points,
            "x_min": x_min,
            "alarm": alarm,
        })

    save_results_csv(results, SAVE_CSV_PATH)

    print("=" * 80)
    print(f"测试完成，共处理帧数: {len(results)}")
    print(f"结果 CSV 已保存: {SAVE_CSV_PATH}")

    if SAVE_FILTERED_PCD:
        print(f"过滤后点云已保存: {SAVE_DEBUG_DIR}")

    print("=" * 80)


if __name__ == "__main__":
    main()