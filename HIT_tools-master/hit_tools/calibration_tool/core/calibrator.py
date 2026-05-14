"""
地面标定模块
Step1: 固定外参标定 - RANSAC拟合地面，计算变换矩阵
Step2: 偏航角校正 - 基于车道线反射率检测偏航角
"""

import numpy as np
import open3d as o3d
import copy
from typing import Optional, Tuple, Dict, Any
from dataclasses import dataclass, field


@dataclass
class CalibrationResult:
    """标定结果"""
    T_final: np.ndarray = field(default_factory=lambda: np.eye(4))
    T_ground: np.ndarray = field(default_factory=lambda: np.eye(4))
    T_yaw: np.ndarray = field(default_factory=lambda: np.eye(4))
    ground_plane: Tuple[float, float, float, float] = (0, 0, 1, 0)
    yaw_angle_deg: float = 0.0
    ground_mean_z: float = 0.0
    ground_std_z: float = 0.0
    quality: str = "未知"
    
    
@dataclass 
class CalibrationParams:
    """标定参数"""
    # Step1: 地面检测参数
    distance_threshold: float = 0.1
    ransac_n: int = 20
    num_iterations: int = 1000
    outlier_nb_neighbors: int = 20
    outlier_std_ratio: float = 2.0
    
    # Step1: 偏移参数
    x_offset: float = -0.4  # 雪糕桶标定X偏移
    y_offset: float = 0.0
    z_offset: float = 0.0
    
    # Step2: 偏航角参数
    radar_yaw_deg: float = 0.0  # 手动偏航角
    auto_yaw: bool = False  # 是否自动检测偏航角
    
    # Step2: 车道线检测参数（反射率）
    lane_x_min: float = 1.0
    lane_x_max: float = 2.0
    lane_z_max: float = 0.1
    lane_y_range: float = 0.3
    lane_reflectivity_threshold: int = 100  # 反射率阈值（0-255）


class GroundCalibrator:
    """地面标定器"""
    
    def __init__(self):
        self.raw_pcd: Optional[o3d.geometry.PointCloud] = None
        self.raw_points: Optional[np.ndarray] = None
        self.raw_reflectivity: Optional[np.ndarray] = None
        self.ground_pcd: Optional[o3d.geometry.PointCloud] = None
        self.result = CalibrationResult()
        self.params = CalibrationParams()
        
    def load_pcd(self, filepath: str) -> o3d.geometry.PointCloud:
        """加载PCD文件"""
        self.raw_pcd = o3d.io.read_point_cloud(filepath)
        self.raw_points = np.asarray(self.raw_pcd.points)
        
        # 尝试提取反射率（从颜色通道）
        if self.raw_pcd.has_colors():
            colors = np.asarray(self.raw_pcd.colors)
            # 假设颜色是灰度（反射率），取R通道
            self.raw_reflectivity = (colors[:, 0] * 255).astype(np.uint8)
        else:
            self.raw_reflectivity = None
            
        return self.raw_pcd
    
    def load_points(self, points: np.ndarray, reflectivity: Optional[np.ndarray] = None):
        """直接加载点云数据"""
        self.raw_points = points
        self.raw_reflectivity = reflectivity
        
        self.raw_pcd = o3d.geometry.PointCloud()
        self.raw_pcd.points = o3d.utility.Vector3dVector(points)
        
        if reflectivity is not None:
            intensity_normalized = reflectivity.astype(np.float64) / 255.0
            colors = np.column_stack([intensity_normalized, intensity_normalized, intensity_normalized])
            self.raw_pcd.colors = o3d.utility.Vector3dVector(colors)
    
    def detect_ground_plane(self) -> Tuple[Tuple[float, float, float, float], np.ndarray]:
        """
        Step1.1: 检测地面平面
        使用RANSAC算法拟合地面平面方程
        
        Returns:
            (a, b, c, d): 平面方程 ax + by + cz + d = 0
            inliers: 地面点索引
        """
        # 去除离群点
        cl, ind = self.raw_pcd.remove_statistical_outlier(
            nb_neighbors=self.params.outlier_nb_neighbors,
            std_ratio=self.params.outlier_std_ratio
        )
        pcd_clean = self.raw_pcd.select_by_index(ind)
        
        # RANSAC平面检测
        plane_model, inliers = pcd_clean.segment_plane(
            distance_threshold=self.params.distance_threshold,
            ransac_n=self.params.ransac_n,
            num_iterations=self.params.num_iterations
        )
        
        # 归一化平面方程
        a, b, c, d = plane_model
        norm = np.sqrt(a*a + b*b + c*c)
        a, b, c, d = a/norm, b/norm, c/norm, d/norm
        
        self.result.ground_plane = (a, b, c, d)
        self.ground_pcd = pcd_clean.select_by_index(inliers)
        
        return (a, b, c, d), inliers
    
    def compute_ground_transform(self) -> np.ndarray:
        """
        Step1.2: 计算地面到z=0的变换矩阵
        新z轴为地面法向量
        
        Returns:
            4x4变换矩阵
        """
        a, b, c, d = self.result.ground_plane
        
        # 地面法向量
        ground_normal = np.array([a, b, c])
        target_z = np.array([0, 0, 1])
        
        # 使用罗德里格斯公式计算旋转矩阵
        v = np.cross(ground_normal, target_z)
        s = np.linalg.norm(v)
        c_val = np.dot(ground_normal, target_z)
        
        if s < 1e-6:
            R = np.eye(3) if c_val > 0 else -np.eye(3)
        else:
            vx = np.array([
                [0, -v[2], v[1]],
                [v[2], 0, -v[0]],
                [-v[1], v[0], 0]
            ])
            R = np.eye(3) + vx + vx @ vx * ((1 - c_val) / (s ** 2))
        
        # 计算平移向量
        if self.ground_pcd and len(self.ground_pcd.points) > 0:
            ground_points = np.asarray(self.ground_pcd.points)
            ground_points_rotated = (R @ ground_points.T).T
            mean_z = np.mean(ground_points_rotated[:, 2])
            t = np.array([0, 0, -mean_z])
        else:
            t = np.array([0, 0, -d])
        
        # 构建变换矩阵
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = t
        
        self.result.T_ground = T
        return T
    
    def detect_lane_yaw(self, T_ground: np.ndarray) -> float:
        """
        Step2: 基于车道线反射率检测偏航角
        
        车道线特征：
        - 位置：1 < x < 2, z < 0.1, |y| < 0.3
        - 反射率较高（通常 > 100）
        
        Args:
            T_ground: 地面校准后的变换矩阵
            
        Returns:
            偏航角（弧度）
        """
        if self.raw_reflectivity is None:
            print("警告: 无反射率数据，无法自动检测车道线")
            return 0.0
        
        # 应用地面变换
        points_homogeneous = np.hstack([self.raw_points, np.ones((len(self.raw_points), 1))])
        points_transformed = (T_ground @ points_homogeneous.T).T[:, :3]
        
        # 筛选车道线区域的点
        mask = (
            (points_transformed[:, 0] > self.params.lane_x_min) &
            (points_transformed[:, 0] < self.params.lane_x_max) &
            (points_transformed[:, 2] < self.params.lane_z_max) &
            (points_transformed[:, 2] > -0.1) &
            (np.abs(points_transformed[:, 1]) < self.params.lane_y_range) &
            (self.raw_reflectivity > self.params.lane_reflectivity_threshold)
        )
        
        lane_points = points_transformed[mask]
        
        if len(lane_points) < 10:
            print(f"警告: 检测到的车道线点数过少 ({len(lane_points)}), 无法拟合")
            return 0.0
        
        print(f"检测到 {len(lane_points)} 个车道线点")
        
        # 使用PCA或直线拟合计算方向
        xy_points = lane_points[:, :2]
        xy_centered = xy_points - np.mean(xy_points, axis=0)
        
        # 计算协方差矩阵
        cov_matrix = np.cov(xy_centered.T)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
        
        # 按特征值排序（从大到小）
        sorted_indices = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, sorted_indices]
        
        # 第一个特征向量是主要方向（车道线方向）
        main_direction = eigenvectors[:, 0]
        
        # 确保方向指向正X方向
        if main_direction[0] < 0:
            main_direction = -main_direction
        
        # 计算与X轴的夹角
        x_axis = np.array([1, 0])
        dot_product = np.dot(main_direction, x_axis)
        det = main_direction[0] * 0 - main_direction[1] * 1  # cross product z component
        angle = np.arctan2(-det, dot_product)  # 负号使得顺时针为正
        
        print(f"检测到的车道线方向: [{main_direction[0]:.4f}, {main_direction[1]:.4f}]")
        print(f"偏航角: {np.degrees(angle):.2f}°")
        
        return angle
    
    def apply_yaw_correction(self, T_ground: np.ndarray, yaw_angle: float) -> np.ndarray:
        """
        Step2: 应用偏航角校正
        
        Args:
            T_ground: 地面变换矩阵
            yaw_angle: 偏航角（弧度）
            
        Returns:
            最终变换矩阵
        """
        # 创建绕Z轴的旋转矩阵
        R_yaw = np.array([
            [np.cos(yaw_angle), -np.sin(yaw_angle), 0],
            [np.sin(yaw_angle), np.cos(yaw_angle), 0],
            [0, 0, 1]
        ])
        
        # 获取地面变换的平移部分
        t_ground = T_ground[:3, 3].copy()
        
        # 应用旋转到平移向量
        t_rotated = R_yaw @ t_ground
        
        # 应用偏移
        t_rotated[0] += self.params.x_offset
        t_rotated[1] += self.params.y_offset
        t_rotated[2] += self.params.z_offset
        
        # 构建偏航调整矩阵
        T_yaw = np.eye(4)
        T_yaw[:3, :3] = R_yaw
        T_yaw[:3, 3] = t_rotated - t_ground
        
        # 组合变换
        T_final = T_yaw @ T_ground
        
        self.result.T_yaw = T_yaw
        self.result.T_final = T_final
        self.result.yaw_angle_deg = np.degrees(yaw_angle)
        
        return T_final
    
    def calibrate(self, params: Optional[CalibrationParams] = None) -> CalibrationResult:
        """
        执行完整标定流程
        
        Args:
            params: 标定参数，如果为None则使用默认参数
            
        Returns:
            标定结果
        """
        if params:
            self.params = params
        
        # Step1: 检测地面
        self.detect_ground_plane()
        
        # Step1: 计算地面变换
        T_ground = self.compute_ground_transform()
        
        # Step2: 计算偏航角
        if self.params.auto_yaw and self.raw_reflectivity is not None:
            yaw_angle = self.detect_lane_yaw(T_ground)
        else:
            yaw_angle = np.radians(self.params.radar_yaw_deg)
        
        # Step2: 应用偏航角校正
        T_final = self.apply_yaw_correction(T_ground, yaw_angle)
        
        # 验证结果
        self._verify_calibration()
        
        return self.result
    
    def _verify_calibration(self):
        """验证标定结果"""
        if self.ground_pcd is None:
            return
            
        ground_transformed = copy.deepcopy(self.ground_pcd)
        ground_transformed.transform(self.result.T_final)
        ground_points = np.asarray(ground_transformed.points)
        
        z_values = ground_points[:, 2]
        self.result.ground_mean_z = float(np.mean(z_values))
        self.result.ground_std_z = float(np.std(z_values))
        
        mean_abs = abs(self.result.ground_mean_z)
        std_z = self.result.ground_std_z
        
        if mean_abs < 0.001 and std_z < 0.01:
            self.result.quality = "Excellent"
        elif mean_abs < 0.01 and std_z < 0.05:
            self.result.quality = "Good"
        elif mean_abs < 0.05 and std_z < 0.1:
            self.result.quality = "Fair"
        else:
            self.result.quality = "Poor"
    
    def get_transformed_pcd(self) -> o3d.geometry.PointCloud:
        """获取变换后的点云"""
        pcd = copy.deepcopy(self.raw_pcd)
        pcd.transform(self.result.T_final)
        return pcd
    
    def get_ground_pcd_transformed(self) -> Optional[o3d.geometry.PointCloud]:
        """获取变换后的地面点云"""
        if self.ground_pcd is None:
            return None
        pcd = copy.deepcopy(self.ground_pcd)
        pcd.transform(self.result.T_final)
        return pcd
    
    def visualize(self, show_ground: bool = True, show_coord: bool = True):
        """可视化标定结果"""
        geometries = []
        
        # 变换后的点云
        pcd_final = self.get_transformed_pcd()
        pcd_final.paint_uniform_color([0.5, 0.5, 0.5])
        geometries.append(pcd_final)
        
        # 地面点
        if show_ground and self.ground_pcd:
            ground_final = self.get_ground_pcd_transformed()
            ground_final.paint_uniform_color([0.2, 0.8, 0.2])
            geometries.append(ground_final)
        
        # 坐标轴
        if show_coord:
            coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
            geometries.append(coord)
        
        # XY平面网格
        grid = self._create_xy_grid()
        geometries.append(grid)
        
        o3d.visualization.draw_geometries(
            geometries,
            window_name="标定结果",
            width=1000,
            height=800
        )
    
    def _create_xy_grid(self, size: float = 5.0, resolution: float = 0.5) -> o3d.geometry.LineSet:
        """创建XY平面网格"""
        lines = []
        colors = []
        
        for y in np.arange(-size, size + resolution, resolution):
            lines.append([-size, y, 0])
            lines.append([size, y, 0])
            colors.append([0.8, 0.8, 0.8])
        
        for x in np.arange(-size, size + resolution, resolution):
            lines.append([x, -size, 0])
            lines.append([x, size, 0])
            colors.append([0.8, 0.8, 0.8])
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(lines)
        line_set.lines = o3d.utility.Vector2iVector(
            [[i, i+1] for i in range(0, len(lines), 2)]
        )
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set
