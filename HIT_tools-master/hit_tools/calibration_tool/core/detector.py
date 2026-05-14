"""
障碍物检测模块
Step3: ROI过滤
Step4: 车前障碍物去除
Step5: 障碍物识别
"""

import numpy as np
import open3d as o3d
from typing import Optional, Tuple, List
from dataclasses import dataclass, field


@dataclass
class DetectionParams:
    """检测参数"""
    # ROI参数
    roi_x_min: float = 0.2
    roi_x_max: float = 25.0
    roi_y1: float = -1.0  # Y轴下限
    roi_y2: float = 1.0   # Y轴上限
    roi_z_min: float = 0.1
    
    # 车前区域参数（Step4）
    front_x_threshold: float = 3.0  # 车前区域X阈值
    front_z_threshold: float = 0.2  # 车前区域Z阈值
    split_x: float = 0.6  # 左右分割X位置
    
    # 左侧去噪参数
    left_nb_points: int = 10
    left_radius: float = 0.05
    
    # 右侧去噪参数
    right_nb_points: int = 5
    right_radius: float = 0.1
    
    # 障碍物检测参数（Step5）
    obstacle_z_min: float = 0.3  # 障碍物最小高度


@dataclass
class DetectionResult:
    """检测结果"""
    x_min: float = float('inf')  # 最近障碍物距离
    obstacle_count: int = 0
    roi_point_count: int = 0
    filtered_point_count: int = 0


class ObstacleDetector:
    """障碍物检测器"""
    
    def __init__(self):
        self.params = DetectionParams()
        self.result = DetectionResult()
        
        # 中间结果
        self.pcd_transformed: Optional[o3d.geometry.PointCloud] = None
        self.pcd_roi: Optional[o3d.geometry.PointCloud] = None
        self.pcd_filtered: Optional[o3d.geometry.PointCloud] = None
        self.points_roi: Optional[np.ndarray] = None
        self.points_filtered: Optional[np.ndarray] = None
        
    def set_params(self, params: DetectionParams):
        """设置检测参数"""
        self.params = params
        
    def apply_transform(self, pcd: o3d.geometry.PointCloud, 
                        transform_matrix: np.ndarray) -> o3d.geometry.PointCloud:
        """
        Step3.1: 应用变换矩阵
        """
        self.pcd_transformed = o3d.geometry.PointCloud(pcd)
        self.pcd_transformed.transform(transform_matrix)
        return self.pcd_transformed
    
    def filter_roi(self, points: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Step3.2: ROI过滤
        
        - 车道线内区域 (y1 < y < y2)
        - 去除过远点云 (x < roi_x_max)
        - 排除地面影响 (z > roi_z_min)
        """
        if points is None:
            if self.pcd_transformed is None:
                raise ValueError("请先调用 apply_transform")
            points = np.asarray(self.pcd_transformed.points)
        
        # 基础ROI过滤
        mask = (
            (points[:, 0] > self.params.roi_x_min) &
            (points[:, 0] < self.params.roi_x_max) &
            (points[:, 1] > self.params.roi_y1) &
            (points[:, 1] < self.params.roi_y2) &
            (points[:, 2] > 0)  # 地面以上
        )
        
        roi_points = points[mask]
        
        # 额外过滤：近处保留低点，远处只要高点
        # (x >= front_x_threshold) | (z <= front_z_threshold)
        mask2 = (
            (roi_points[:, 0] >= self.params.front_x_threshold) |
            (roi_points[:, 2] <= self.params.front_z_threshold)
        )
        
        self.points_roi = roi_points[mask2]
        self.result.roi_point_count = len(self.points_roi)
        
        # 创建点云对象
        self.pcd_roi = o3d.geometry.PointCloud()
        self.pcd_roi.points = o3d.utility.Vector3dVector(self.points_roi)
        
        return self.points_roi
    
    def filter_front_obstacles(self, points: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Step4: 去除车前固定障碍物
        
        对车前区域使用半径滤波去除噪点/固定障碍物
        左右两侧使用不同的参数
        """
        if points is None:
            points = self.points_roi
        
        if points is None or len(points) == 0:
            self.points_filtered = np.array([]).reshape(0, 3)
            return self.points_filtered
        
        # 只处理高于障碍物阈值的点
        high_points_mask = points[:, 2] > self.params.obstacle_z_min
        high_points = points[high_points_mask]
        
        if len(high_points) == 0:
            self.points_filtered = np.array([]).reshape(0, 3)
            self.result.filtered_point_count = 0
            return self.points_filtered
        
        # 分离左右区域
        left_mask = high_points[:, 0] < self.params.split_x
        right_mask = ~left_mask
        
        left_points = high_points[left_mask]
        right_points = high_points[right_mask]
        
        filtered_points = []
        
        # 处理左侧区域
        if len(left_points) > 0:
            pcd_left = o3d.geometry.PointCloud()
            pcd_left.points = o3d.utility.Vector3dVector(left_points)
            _, ind = pcd_left.remove_radius_outlier(
                nb_points=self.params.left_nb_points,
                radius=self.params.left_radius
            )
            if len(ind) > 0:
                filtered_points.append(left_points[ind])
        
        # 处理右侧区域
        if len(right_points) > 0:
            pcd_right = o3d.geometry.PointCloud()
            pcd_right.points = o3d.utility.Vector3dVector(right_points)
            _, ind = pcd_right.remove_radius_outlier(
                nb_points=self.params.right_nb_points,
                radius=self.params.right_radius
            )
            if len(ind) > 0:
                filtered_points.append(right_points[ind])
        
        if filtered_points:
            self.points_filtered = np.vstack(filtered_points)
        else:
            self.points_filtered = np.array([]).reshape(0, 3)
        
        self.result.filtered_point_count = len(self.points_filtered)
        
        # 创建点云对象
        self.pcd_filtered = o3d.geometry.PointCloud()
        self.pcd_filtered.points = o3d.utility.Vector3dVector(self.points_filtered)
        
        return self.points_filtered
    
    def detect_obstacles(self, points: Optional[np.ndarray] = None) -> DetectionResult:
        """
        Step5: 识别障碍物并输出最近距离
        """
        if points is None:
            points = self.points_filtered
        
        if points is None or len(points) == 0:
            self.result.x_min = float('inf')
            self.result.obstacle_count = 0
            return self.result
        
        # 计算最近障碍物距离
        self.result.x_min = float(np.min(points[:, 0]))
        self.result.obstacle_count = len(points)
        
        return self.result
    
    def detect(self, pcd: o3d.geometry.PointCloud, 
               transform_matrix: np.ndarray,
               params: Optional[DetectionParams] = None) -> DetectionResult:
        """
        执行完整检测流程
        
        Args:
            pcd: 原始点云
            transform_matrix: 变换矩阵
            params: 检测参数
            
        Returns:
            检测结果
        """
        if params:
            self.params = params
        
        # Step3: 应用变换和ROI过滤
        self.apply_transform(pcd, transform_matrix)
        self.filter_roi()
        
        # Step4: 去除车前障碍物
        self.filter_front_obstacles()
        
        # Step5: 检测障碍物
        self.detect_obstacles()
        
        return self.result
    
    def visualize(self, show_coord: bool = True):
        """可视化检测结果"""
        geometries = []
        
        # ROI点云（灰色）
        if self.pcd_roi and len(self.pcd_roi.points) > 0:
            pcd_roi_vis = o3d.geometry.PointCloud(self.pcd_roi)
            pcd_roi_vis.paint_uniform_color([0.6, 0.6, 0.6])
            geometries.append(pcd_roi_vis)
        
        # 过滤后的障碍物点云（红色）
        if self.pcd_filtered and len(self.pcd_filtered.points) > 0:
            pcd_filtered_vis = o3d.geometry.PointCloud(self.pcd_filtered)
            pcd_filtered_vis.paint_uniform_color([1.0, 0.2, 0.2])
            geometries.append(pcd_filtered_vis)
            
            # 包围盒
            aabb = pcd_filtered_vis.get_axis_aligned_bounding_box()
            aabb.color = (1, 0, 0)
            geometries.append(aabb)
        
        # 坐标轴
        if show_coord:
            coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
            geometries.append(coord)
        
        if geometries:
            o3d.visualization.draw_geometries(
                geometries,
                window_name=f"检测结果 - 最近障碍物: {self.result.x_min:.2f}m",
                width=1000,
                height=800
            )
    
    def get_bounding_box(self) -> Optional[o3d.geometry.AxisAlignedBoundingBox]:
        """获取障碍物包围盒"""
        if self.pcd_filtered and len(self.pcd_filtered.points) > 0:
            return self.pcd_filtered.get_axis_aligned_bounding_box()
        return None
