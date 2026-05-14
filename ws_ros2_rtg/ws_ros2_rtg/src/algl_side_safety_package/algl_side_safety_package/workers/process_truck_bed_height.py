import os
import json
import math
import numpy as np
import open3d as o3d
import time
import traceback
from queue import Empty, Full
from multiprocessing import Queue, Process
from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from algorithms_package.algl_utils.config_util import get_algl_config
from loguru import logger
from loguru._logger import Logger as _Logger


class SidePlaneEstimator:
    """车板高度检测估计器"""

    def __init__(self, config: dict):
        """
        初始化估计器
        Args:
            config: 配置字典，包含以下参数：
                - normal_radius: 法向量估计半径
                - normal_max_nn: 法向量估计最大邻居数
                - x_max: x方向最大值
                - connect_radius: 连通分支半径
                - bottom_height: 底部高度
                - min_yz_area: 最小YZ投影面积
                - max_yz_proportion: 最大YZ比例
                - theta_deg: 角度阈值（度）
        """
        self.normal_radius = config.get("normal_radius", 0.1)
        self.normal_max_nn = config.get("normal_max_nn", 30)
        self.x_max = config.get("x_max", 5.0)
        self.connect_radius = config.get("connect_radius", 0.1)
        self.bottom_height = config.get("bottom_height", -2.0)
        self.min_yz_area = config.get("min_yz_area", 0.1)
        self.max_yz_proportion = config.get("max_yz_proportion", 10.0)
        self.theta_deg = config.get("theta_deg", 10.0)
        self.cos_thresh = math.cos(math.radians(self.theta_deg))

    def find_xyz_by_yz_scan(self, final_pts, grid_res=0.01):
        """通过YZ扫描找到箱角点云位置"""
        if final_pts.shape[0] == 0:
            return None

        x_mean = final_pts[:, 0].mean()
        yz = final_pts[:, 1:3]

        y_min, z_min = yz.min(axis=0)
        y_max, z_max = yz.max(axis=0)

        W = int(np.ceil((y_max - y_min) / grid_res)) + 1
        H = int(np.ceil((z_max - z_min) / grid_res)) + 1

        mask = np.zeros((H, W), dtype=np.uint8)

        y_idx = ((yz[:, 0] - y_min) / grid_res).astype(int)
        z_idx = ((yz[:, 1] - z_min) / grid_res).astype(int)

        # 注意：原版没有边界检查，为了保持一致，这里也不添加边界检查
        # 如果出现越界，行为应该与原版一致
        mask[z_idx, y_idx] = 1

        mid = W // 2
        left_cnt = mask[:, :mid].sum()
        right_cnt = mask[:, mid:].sum()

        start_from_left = left_cnt >= right_cnt
        half_width = W / 2

        for zi in range(H):
            row = mask[zi]
            if not row.any():
                continue

            y_indices = np.where(row > 0)[0]
            # 注意：原版没有检查 y_indices 是否为空，为了保持一致，这里也不添加检查
            length = y_indices.max() - y_indices.min()

            if length > half_width:
                z_value = z_min + zi * grid_res
                y_value = y_min if start_from_left else y_max
                return np.array([x_mean, y_value, z_value])

        return None

    def estimate(
        self,
        points_array: np.ndarray,
        device_normals: dict,
        ground_name: str,
        device_name: str,
        matrix_config: np.ndarray,
        name: str
    ):
        """
        估计车板高度
        Args:
            points_array: 点云数组 (N, 3)
            device_normals: 设备法向量字典
            ground_name: 地面名称
            device_name: 设备名称
            matrix_config: 变换矩阵 (4x4)
            name: 设备名称（device6/7/8/9）
        Returns:
            tuple: (height_z, xyz, final_pts, ground_n0, D_ground, None)
        """
        # 获取法向量
        if device_name not in device_normals:
            raise ValueError(f"设备 {device_name} 在 device_normals 中不存在")
        
        n0 = np.array(device_normals[device_name]["normal"])
        n0 = n0 / np.linalg.norm(n0)

        if ground_name not in device_normals:
            raise ValueError(f"地面 {ground_name} 在 device_normals 中不存在")
        
        ground_n0 = np.array(device_normals[ground_name]["normal"])
        ground_n0 = ground_n0 / np.linalg.norm(ground_n0)
        # 判断检查归一化后的地面法向量的z分量是否<0, 否则取反, 以保证法向量指向z轴正方向
        if ground_n0[2] < 0:
            ground_n0 *= -1

        if "D" in device_normals[ground_name]:
            D_ground = device_normals[ground_name]["D"]
        else:
            D_ground = None

        # 创建点云
        if points_array.shape[0] == 0:
            raise RuntimeError("点云数据为空")
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_array)
        pcd.transform(matrix_config)

        # ================== 法向估计 ==================
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=self.normal_radius,
                max_nn=self.normal_max_nn
            )
        )

        normals = np.asarray(pcd.normals)
        normals[(normals @ n0) < 0] *= -1

        # ================== 筛选 ==================
        pts = np.asarray(pcd.points)
        mask = (normals @ n0) > self.cos_thresh
        mask &= pts[:, 0] < self.x_max

        pts_sel = pts[mask]
        if len(pts_sel) == 0:
            raise RuntimeError("筛选后点云为空")

        side_mask_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_sel))

        # ================== 连通分支 ==================
        kdtree = o3d.geometry.KDTreeFlann(side_mask_pcd)
        r = self.connect_radius

        N = len(pts_sel)
        labels = -np.ones(N, int)
        visited = np.zeros(N, bool)

        cid = 0
        for i in range(N):
            if visited[i]:
                continue
            stack = [i]
            visited[i] = True
            labels[i] = cid
            while stack:
                j = stack.pop()
                _, idxs, _ = kdtree.search_radius_vector_3d(
                    side_mask_pcd.points[j], r
                )
                for k in idxs:
                    if not visited[k]:
                        visited[k] = True
                        labels[k] = cid
                        stack.append(k)
            cid += 1

        # ================== 筛选合法连通区域（YZ 投影面积） ==================
        valid_clusters = []  # [(label, pts_class, yz_area)]

        for label in np.unique(labels):
            if label == -1:
                continue

            mask = (labels == label)
            pts_class = pts_sel[mask]

            if len(pts_class) < 10:
                continue

            # 计算 YZ 平面投影面积
            y_min, y_max = pts_class[:, 1].min(), pts_class[:, 1].max()
            z_min, z_max = pts_class[:, 2].min(), pts_class[:, 2].max()
            yz_area = (y_max - y_min) * (z_max - z_min)
            # 注意：原版没有除零检查，为了保持一致，这里也不添加检查（如果出现除零会报错，行为与原版一致）
            yz_proportion = max((y_max - y_min) / (z_max - z_min), (z_max - z_min) / (y_max - y_min))

            if yz_area < self.min_yz_area:
                continue

            if yz_proportion > self.max_yz_proportion:
                continue

            valid_clusters.append((label, pts_class, yz_area))

        # ================== 选择 best_label（用于后续平面 / 底线计算） ==================
        best_label = -1

        cluster_stats = []
        distance_z = 0.2

        # 计算每个连通区域的均值
        for label, pts_class, yz_area in valid_clusters:
            mean_x = pts_class[:, 0].mean()
            mean_y = pts_class[:, 1].mean()
            mean_z = pts_class[:, 2].mean()

            cluster_stats.append([mean_x, mean_y, mean_z, label])

        if len(cluster_stats) == 0:
            raise RuntimeError("未找到任何合法的连通区域")

        cluster_stats = np.array(cluster_stats)  # shape: (K, 4)

        # 先根据 max(mean_z) 找 best_label
        best_idx = np.argmax(cluster_stats[:, 2])
        best_mean_x, best_mean_y, best_mean_z, Candidate_label = cluster_stats[best_idx]

        # 在其余连通区域中找 z 相邻的
        neighbor_candidates = []

        for i, (mx, my, mz, lbl) in enumerate(cluster_stats):
            if lbl == Candidate_label:
                continue
            if abs(mz - best_mean_z) <= distance_z:
                neighbor_candidates.append([mx, my, mz, lbl])

        # 根据是否找到"另一侧"
        if len(neighbor_candidates) == 0:
            # ✅ 只有一个侧面
            best_label = int(Candidate_label)

        elif len(neighbor_candidates) == 1:
            # 正常左右两侧
            nb_mean_x, nb_mean_y, nb_mean_z, nb_label = neighbor_candidates[0]

            # 根据 device 判断取左还是右
            # 这里假设：x 越小越左，x 越大越右
            if name in ["device6", "device7"]:
                best_label = int(Candidate_label if best_mean_x < nb_mean_x else nb_label)
            elif name in ["device8", "device9"]:
                best_label = int(Candidate_label if best_mean_x > nb_mean_x else nb_label)
            else:
                # 默认策略：保留 mean_z 最大的
                best_label = int(Candidate_label)

        else:
            # 理论上不该出现，防御式处理
            # 取 mean_x 最极端的一个
            neighbor_candidates = np.array(neighbor_candidates)
            if name in ["device8", "device9"]:
                idx = np.argmin(neighbor_candidates[:, 0])
            else:
                idx = np.argmax(neighbor_candidates[:, 0])
            best_label = int(neighbor_candidates[idx, 3])

        if best_label == -1:
            raise RuntimeError("未找到合法的侧面连通区域")

        # ================== best cluster 点云 ==================
        final_pts = pts_sel[labels == best_label]

        # ================== 箱角点云大致位置(x,y,z) ==================
        xyz = self.find_xyz_by_yz_scan(final_pts)

        return 0.0, xyz, final_pts, ground_n0, D_ground, None


class TruckBedHeightProcess(Process):
    """车板高度检测进程"""

    def __init__(self, input_queue: Queue, output_queue: Queue):
        super().__init__(daemon=True)
        self.ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.is_save_debug: bool = True
        self.debug_save_path: str = "./node_logs/TruckBedHeightProcess/debug_data/"

    def run(self):
        self.logger: _Logger = logger.bind(module='TruckBedHeightProcess')  # type: ignore
        log_format = "{time:HH:mm:ss.SSS} | {level:<6} | {function}:{line} - {message}"
        self.logger.add(
            sink=f"./node_logs/TruckBedHeightProcess/TruckBedHeightProcess.log",
            format=log_format,
            rotation="1 day",
            retention="30 days",
            level="INFO",
            filter=lambda record: record["extra"].get("module") == "TruckBedHeightProcess"
        )

        # 加载设备法向量配置
        bed_height_config = getattr(self.ALGL_CONFIG, "TRUCK_BED_HEIGHT_CONFIG", {})
        if not isinstance(bed_height_config, dict):
            bed_height_config = {}
        
        # 从配置中读取device_normals
        device_normals = bed_height_config.get("device_normals", {})
        if not device_normals:
            self.logger.warning("TRUCK_BED_HEIGHT_CONFIG中未找到device_normals配置，使用空字典")
        
        # 获取雷达配置字典
        lidar_configs = bed_height_config.get("lidar_configs", {})
        default_config = bed_height_config.get("default_config", {
            "normal_radius": 0.3,
            "normal_max_nn": 50,
            "theta_deg": 15,
            "x_max": 2.0,
            "connect_radius": 0.1,
            "min_yz_area": 0.1,
            "bottom_height": 0.03,
        })
        
        # 存储每个雷达的估计器
        self.estimators = {}

        while True:
            try:
                if self.input_queue.qsize() == 0:
                    time.sleep(0.05)
                    continue

                # 输入: (lidar_id, points_array, matrix_config, device_name, ground_name, name, rtg)
                lidar_id, points_array, matrix_config, device_name, ground_name, name, rtg = self.input_queue.get(timeout=0.05)

                if points_array is None or points_array.shape[0] == 0:
                    self.logger.warning(f"雷达{lidar_id}点云数据为空")
                    continue

                # 获取或创建该雷达的估计器
                if lidar_id not in self.estimators:
                    # 获取该雷达的配置，如果没有则使用默认配置
                    lidar_config = lidar_configs.get(lidar_id, default_config)
                    estimator_config = {
                        "normal_radius": lidar_config.get("normal_radius", default_config.get("normal_radius", 0.3)),
                        "normal_max_nn": lidar_config.get("normal_max_nn", default_config.get("normal_max_nn", 50)),
                        "x_max": lidar_config.get("x_max", default_config.get("x_max", 2.0)),
                        "connect_radius": lidar_config.get("connect_radius", default_config.get("connect_radius", 0.1)),
                        "bottom_height": lidar_config.get("bottom_height", default_config.get("bottom_height", 0.03)),
                        "min_yz_area": lidar_config.get("min_yz_area", default_config.get("min_yz_area", 0.1)),
                        "max_yz_proportion": 10.0,  # 固定值
                        "theta_deg": lidar_config.get("theta_deg", default_config.get("theta_deg", 15)),
                    }
                    self.estimators[lidar_id] = SidePlaneEstimator(estimator_config)
                    self.logger.info(f"为雷达{lidar_id}创建估计器，配置: {estimator_config}")
                
                estimator = self.estimators[lidar_id]

                # 执行检测
                try:
                    dist_1, xyz, final_pts, ground_n0, D_ground, ground_point = estimator.estimate(
                        points_array=points_array,
                        device_normals=device_normals,
                        ground_name=ground_name,
                        device_name=device_name,
                        matrix_config=matrix_config,
                        name=name
                    )

                    if xyz is not None:
                        height_z = xyz[2]  # z坐标表示箱底到雷达的相对高度
                        points_count = points_array.shape[0]
                        self.logger.info(
                            f"雷达{lidar_id} 车板高度检测成功: height_z={height_z:.3f}m, "
                            f"点云数量={points_count}, 目标点云位置=({xyz[0]:.3f}, {xyz[1]:.3f}, {xyz[2]:.3f})"
                        )
                        
                        # 检查结果是否合理（正常情况下应该是负值）
                        if height_z > 0.5:
                            self.logger.warning(
                                f"雷达{lidar_id} 检测结果异常（正值过大）: height_z={height_z:.3f}m, "
                                f"可能检测到了错误的目标，请检查点云数据"
                            )
                        
                        # 输出: (lidar_id, success, height_z)
                        if self.output_queue.qsize() >= 4:
                            self.output_queue.get(timeout=0.05)
                        self.output_queue.put((lidar_id, True, height_z), timeout=0.05)
                    else:
                        self.logger.warning(f"雷达{lidar_id} 未找到箱角点云位置")
                        if self.output_queue.qsize() >= 4:
                            self.output_queue.get(timeout=0.05)
                        self.output_queue.put((lidar_id, False, None), timeout=0.05)

                except Exception as e:
                    self.logger.error(f"雷达{lidar_id} 车板高度检测失败: {e}\n{traceback.format_exc()}")
                    if self.output_queue.qsize() >= 4:
                        self.output_queue.get(timeout=0.05)
                    self.output_queue.put((lidar_id, False, None), timeout=0.05)

            except Empty:
                pass
            except Full:
                pass
            except Exception as e:
                self.logger.error(f"处理车板高度检测时发生异常: {e}\n{traceback.format_exc()}")
