from typing import Optional, List
import numpy as np
import open3d as o3d
from collections import deque
from itertools import product

from algorithms_package.configs.algl_config_base import AlglGantryCollisionDetectConfig


def is_occluded(point_cloud, distance_threshold=0.3, occlusion_ratio=0.75):
    """
    判断点云是否被遮挡。

    参数:
    point_cloud: numpy.ndarray, shape=(N, 3)
    distance_threshold: float, 距离阈值
    occlusion_ratio: float, 被遮挡点云占总点云的比例阈值

    返回:
    bool: True 表示被遮挡, False 表示未被遮挡
    ratio: 遮挡比例
    """
    if point_cloud is None or len(point_cloud) == 0:
        return True, 1.0

    sq_threshold = distance_threshold * distance_threshold

    # 每个点到原点的平方距离
    sq_distances = np.einsum("ij,ij->i", point_cloud, point_cloud)

    close_points_count = np.count_nonzero(sq_distances <= sq_threshold)
    total_points = point_cloud.shape[0]
    ratio = close_points_count / total_points

    return ratio >= occlusion_ratio, ratio


class LidarService:
    def __init__(self, config: AlglGantryCollisionDetectConfig, window_size: int = 4):
        self.algl_config = config
        self.window_size = window_size
        self.pcd_queue_dict: dict[int, deque] = {}

    def lidar_continuous_process(
        self,
        pcd: o3d.geometry.PointCloud,
        id: int
    ) -> tuple[float, o3d.geometry.PointCloud, o3d.geometry.PointCloud]:
        """
        连续帧点云处理。

        返回:
            x_min:
                当前有效障碍物最近 x 距离。
                如果无有效障碍物，返回 9999.0。

            merged_pcd:
                多帧融合点云。

            filtered_pcd:
                过滤后的有效目标点云。
        """
        self._add_point_cloud(pcd, id)

        if len(self.pcd_queue_dict[id]) < self.window_size:
            return 9999.0, None, None

        merged_pcd = self._get_merged_cloud(id)
        x_min, filtered_pcd = self._lidar_process(merged_pcd, id)

        return x_min, merged_pcd, filtered_pcd

    def _add_point_cloud(self, pcd: o3d.geometry.PointCloud, id: int) -> None:
        """点云加入队列"""
        if id not in self.pcd_queue_dict:
            self.pcd_queue_dict[id] = deque(maxlen=self.window_size)

        self.pcd_queue_dict[id].append(pcd)

    def check_occluded(self, points: np.ndarray, active) -> bool:
        """判断有无遮挡"""

        if points is None or points.shape[0] < 1000:
            return True

        if active:
            occluded, _ = is_occluded(points, 0.3, 0.30)
        else:
            occluded, _ = is_occluded(points, 0.3, 0.70)

        return occluded

    def get_latest(self) -> List[tuple[int, o3d.geometry.PointCloud]]:
        """
        获取所有 ID 的最新点云数据。

        Returns:
            [(id1, pc1), (id2, pc2), ...]
        """
        result = []

        for device_id, queue in self.pcd_queue_dict.items():
            if queue:
                result.append((device_id, queue[-1]))

        return result

    def _get_merged_cloud(self, id: int) -> Optional[o3d.geometry.PointCloud]:
        """合并队列中的多帧点云"""
        if not self.pcd_queue_dict[id]:
            return None

        all_points = np.vstack(
            [np.asarray(pcd.points) for pcd in self.pcd_queue_dict[id]]
        )

        merged = o3d.geometry.PointCloud()
        merged.points = o3d.utility.Vector3dVector(all_points)

        return merged

    def _lidar_process(
        self,
        pcd: o3d.geometry.PointCloud,
        id: int
    ) -> tuple[float, o3d.geometry.PointCloud]:
        """
        点云主处理流程：

        1. 坐标变换
        2. ROI 区域过滤
        3. 左右区域分别做半径离群点过滤
        4. 有效目标簇过滤，删除散点、拖尾点、细长线状噪声
        5. 对有效目标点云取真实 min(x)，保证精准测距
        """

        # =========================
        # Step 1: 坐标变换
        # =========================
        trans_matrix, y1, y2 = self.algl_config.TRANSFORM_MATRICES[id]
        pcd.transform(trans_matrix)

        # =========================
        # Step 2: ROI 区域过滤
        # =========================
        pcd_points = np.asarray(pcd.points)

        if pcd_points is None or pcd_points.size == 0:
            return 9999.0, o3d.geometry.PointCloud()

        valid_mask = np.isfinite(pcd_points).all(axis=1)
        pcd_points = pcd_points[valid_mask]

        if pcd_points.shape[0] == 0:
            return 9999.0, o3d.geometry.PointCloud()

        mask = (
            (pcd_points[:, 0] < self.algl_config.LIDAR_X_MAX)
            & (pcd_points[:, 0] > self.algl_config.LIDAR_X_MIN)
            & (pcd_points[:, 1] < y2)
            & (pcd_points[:, 1] > y1)
            & (pcd_points[:, 2] > self.algl_config.LIDAR_Z_MIN)
            & (
                (pcd_points[:, 0] >= self.algl_config.LIDAR_X_THRESHOLD)
                | (pcd_points[:, 2] <= self.algl_config.LIDAR_Z_THRESHOLD)
            )
        )

        pcd_rotated_array = pcd_points[mask]

        if pcd_rotated_array.shape[0] == 0:
            return 9999.0, o3d.geometry.PointCloud()

        # =========================
        # Step 3: 左右区域分别半径滤波
        # =========================
        pcd_filtered_left_array = pcd_rotated_array[
            pcd_rotated_array[:, 0] < self.algl_config.LIDAR_SPLIT_X
        ]

        pcd_filtered_right_array = pcd_rotated_array[
            pcd_rotated_array[:, 0] > self.algl_config.LIDAR_SPLIT_X
        ]

        filtered_left_points = self._filter_points_by_radius(
            pcd_filtered_left_array,
            self.algl_config.LIDAR_LEFT_NB_POINTS,
            self.algl_config.LIDAR_LEFT_RADIUS
        )

        filtered_right_points = self._filter_points_by_radius(
            pcd_filtered_right_array,
            self.algl_config.LIDAR_RIGHT_NB_POINTS,
            self.algl_config.LIDAR_RIGHT_RADIUS
        )

        if filtered_left_points.size == 0 and filtered_right_points.size == 0:
            filtered_points = np.empty((0, 3), dtype=np.float64)
        elif filtered_left_points.size == 0:
            filtered_points = filtered_right_points
        elif filtered_right_points.size == 0:
            filtered_points = filtered_left_points
        else:
            filtered_points = np.vstack([filtered_left_points, filtered_right_points])

        if filtered_points.shape[0] == 0:
            return 9999.0, o3d.geometry.PointCloud()

        # =========================
        # Step 4: 有效目标簇过滤
        # 用来过滤图里那种散点、拖尾、扫描线噪声
        # =========================
        valid_object_points = self._filter_valid_object_points(filtered_points)

        filtered_pcd = o3d.geometry.PointCloud()

        if valid_object_points.shape[0] > 0:
            filtered_pcd.points = o3d.utility.Vector3dVector(valid_object_points)

        # =========================
        # Step 5: 精准测距
        # 注意：
        # 这里不取分位数，仍然取有效目标点云的真实最小 x。
        # 误报通过前面的有效簇过滤解决。
        # =========================
        x_min = self._compute_precise_x_min(valid_object_points)

        return x_min, filtered_pcd

    def _filter_points_by_radius(
        self,
        points: np.ndarray,
        nb_points: int,
        radius: float
    ) -> np.ndarray:
        """
        半径离群点过滤。

        注意：
        原代码里提到频繁使用 o3d.geometry.PointCloud 会导致 Open3D C++ 内存增长，
        所以这里继续使用 Tensor API。
        """
        if points is None or len(points) == 0:
            return np.empty((0, 3), dtype=np.float64)

        points = np.asarray(points)

        valid_mask = np.isfinite(points).all(axis=1)
        points = points[valid_mask]

        if points.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float64)

        pcd_filtered = o3d.t.geometry.PointCloud()
        positions = o3d.core.Tensor(points, dtype=o3d.core.Dtype.Float64)
        pcd_filtered.point.positions = positions

        filtered_pcd, ind = pcd_filtered.remove_radius_outliers(
            nb_points=nb_points,
            search_radius=radius
        )

        filtered_points = filtered_pcd.point.positions.numpy()

        if filtered_points is None or filtered_points.shape[0] == 0:
            return np.empty((0, 3), dtype=points.dtype)

        return filtered_points

    def _filter_valid_object_points(self, points: np.ndarray) -> np.ndarray:
        """
        有效目标簇过滤。

        主要解决：
            1. 扫描线拖尾散点误报
            2. 少量反射点误报
            3. 细长线状点云误报
            4. 极稀疏点云误报

        处理逻辑：
            1. 点云体素化；
            2. 在体素网格上做 3D 连通域聚类；
            3. 对每个簇判断是否像真实障碍物；
            4. 只保留有效目标簇。
        """

        if points is None or points.size == 0:
            return np.empty((0, 3), dtype=np.float64)

        points = np.asarray(points)

        valid_mask = np.isfinite(points).all(axis=1)
        points = points[valid_mask]

        if points.shape[0] == 0:
            return np.empty((0, 3), dtype=np.float64)

        # ======================================================
        # 参数说明：
        # 这里全部用 getattr，是为了不强制你改配置文件。
        # 如果 config 里面没有这些参数，就自动使用默认值。
        # ======================================================

        # 体素大小，越小越精细，但聚类越慢
        voxel_size = getattr(self.algl_config, "LIDAR_OBJECT_VOXEL_SIZE", 0.08)

        # 一个有效目标簇至少需要多少个点
        min_cluster_points = getattr(self.algl_config, "LIDAR_OBJECT_MIN_POINTS", 30)

        # 一个有效目标簇至少需要多少个体素
        min_cluster_voxels = getattr(self.algl_config, "LIDAR_OBJECT_MIN_VOXELS", 8)

        # y / z 方向的最小实体厚度
        min_y_span = getattr(self.algl_config, "LIDAR_OBJECT_MIN_Y_SPAN", 0.15)
        min_z_span = getattr(self.algl_config, "LIDAR_OBJECT_MIN_Z_SPAN", 0.10)

        # 最大细长比例，越小越严格
        max_line_ratio = getattr(self.algl_config, "LIDAR_OBJECT_MAX_LINE_RATIO", 8.0)

        # 防止体素过多导致 BFS 太慢
        max_voxels_for_bfs = getattr(
            self.algl_config,
            "LIDAR_CLUSTER_MAX_VOXELS_FOR_BFS",
            12000
        )

        # 点太少，直接认为没有有效目标
        if points.shape[0] < min_cluster_points:
            return np.empty((0, 3), dtype=points.dtype)

        # =========================
        # 体素化
        # =========================
        cur_voxel_size = voxel_size
        voxels, inverse = self._voxelize_points(points, cur_voxel_size)

        # 如果体素数量太多，适当增大 voxel_size，避免 BFS 太慢
        while voxels.shape[0] > max_voxels_for_bfs and cur_voxel_size < 0.30:
            cur_voxel_size *= 1.5
            voxels, inverse = self._voxelize_points(points, cur_voxel_size)

        if voxels.shape[0] == 0:
            return np.empty((0, 3), dtype=points.dtype)

        # 每个体素对应哪些点
        order = np.argsort(inverse)
        counts = np.bincount(inverse)
        starts = np.cumsum(np.r_[0, counts[:-1]])

        voxel_to_index = {
            tuple(voxels[i]): i
            for i in range(voxels.shape[0])
        }

        visited = np.zeros(voxels.shape[0], dtype=bool)

        # 26 邻域
        neighbor_offsets = np.array(
            list(product([-1, 0, 1], repeat=3)),
            dtype=np.int64
        )

        valid_point_indices = []

        # =========================
        # 在体素层面做 3D 连通域聚类
        # =========================
        for start_voxel_idx in range(voxels.shape[0]):
            if visited[start_voxel_idx]:
                continue

            queue = deque([start_voxel_idx])
            visited[start_voxel_idx] = True
            component_voxel_indices = []

            while queue:
                cur_idx = queue.popleft()
                component_voxel_indices.append(cur_idx)

                cur_voxel = voxels[cur_idx]

                for offset in neighbor_offsets:
                    if offset[0] == 0 and offset[1] == 0 and offset[2] == 0:
                        continue

                    nb_voxel = tuple(cur_voxel + offset)
                    nb_idx = voxel_to_index.get(nb_voxel, None)

                    if nb_idx is not None and not visited[nb_idx]:
                        visited[nb_idx] = True
                        queue.append(nb_idx)

            # 体素数量太少，认为是散点
            if len(component_voxel_indices) < min_cluster_voxels:
                continue

            # 当前连通体对应的原始点索引
            comp_point_indices_list = []

            for voxel_idx in component_voxel_indices:
                s = starts[voxel_idx]
                c = counts[voxel_idx]
                comp_point_indices_list.append(order[s:s + c])

            if len(comp_point_indices_list) == 0:
                continue

            comp_point_indices = np.concatenate(comp_point_indices_list)

            # 点数太少，认为是散点
            if comp_point_indices.shape[0] < min_cluster_points:
                continue

            comp_points = points[comp_point_indices]

            # 判断这个簇是否像真实目标
            if self._is_valid_object_cluster(
                comp_points,
                min_y_span=min_y_span,
                min_z_span=min_z_span,
                max_line_ratio=max_line_ratio
            ):
                valid_point_indices.append(comp_point_indices)

        if len(valid_point_indices) == 0:
            return np.empty((0, 3), dtype=points.dtype)

        valid_point_indices = np.concatenate(valid_point_indices)
        valid_points = points[valid_point_indices]

        return valid_points

    def _voxelize_points(
        self,
        points: np.ndarray,
        voxel_size: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        点云体素化。

        返回:
            voxels:
                唯一体素坐标，shape=(M, 3)

            inverse:
                每个点对应的体素索引，shape=(N,)
        """
        if points is None or points.size == 0:
            return (
                np.empty((0, 3), dtype=np.int64),
                np.empty((0,), dtype=np.int64)
            )

        voxel_coords = np.floor(points / voxel_size).astype(np.int64)

        voxels, inverse = np.unique(
            voxel_coords,
            axis=0,
            return_inverse=True
        )

        return voxels, inverse

    def _is_valid_object_cluster(
        self,
        cluster_points: np.ndarray,
        min_y_span: float,
        min_z_span: float,
        max_line_ratio: float
    ) -> bool:
        """
        判断一个点云簇是否像真实障碍物。

        返回:
            True:
                保留该簇

            False:
                删除该簇
        """
        if cluster_points is None or cluster_points.shape[0] == 0:
            return False

        xyz_min = cluster_points.min(axis=0)
        xyz_max = cluster_points.max(axis=0)
        span = xyz_max - xyz_min

        y_span = float(span[1])
        z_span = float(span[2])

        # y 和 z 方向都太薄，基本就是扫描线或者反射散点
        if y_span < min_y_span and z_span < min_z_span:
            return False

        # 过滤极细长线状点云
        # 加 1e-6 防止除 0
        sorted_span = np.sort(span + 1e-6)
        line_ratio = float(sorted_span[-1] / sorted_span[0])

        if line_ratio > max_line_ratio:
            return False

        return True

    def _compute_precise_x_min(self, points: np.ndarray) -> float:
        """
        精准测距版 x_min。

        注意：
            这里不使用分位数。
            对已经通过有效目标簇过滤的点云，直接取真实最小 x。

        这样做的目的：
            1. 测距仍然精准；
            2. 不会因为原始散点直接 min(x) 导致误报；
            3. 前面的有效簇过滤负责排除散点和拖尾。
        """
        if points is None or points.size == 0:
            return 9999.0

        points = np.asarray(points)

        valid_mask = np.isfinite(points).all(axis=1)
        points = points[valid_mask]

        if points.shape[0] == 0:
            return 9999.0

        # 有效点数量太少，不认为是稳定障碍物
        min_points_for_x = getattr(self.algl_config, "LIDAR_X_MIN_VALID_POINTS", 10)

        if points.shape[0] < min_points_for_x:
            return 9999.0

        # 精准测距：对有效目标点云取真实最近点
        x_min = float(np.min(points[:, 0]))

        return x_min