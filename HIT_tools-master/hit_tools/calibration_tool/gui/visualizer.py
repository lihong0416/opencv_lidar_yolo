"""
增强版点云可视化器
支持：
- 多种颜色模式（XYZ坐标、反射率、单色）
- 正确的初始视角（俯视图）
- 自定义鼠标交互
"""

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from typing import Optional, List, Tuple
from enum import Enum


class ColorMode(Enum):
    """颜色模式"""
    UNIFORM = "uniform"          # 单色
    REFLECTIVITY = "reflectivity"  # 反射率
    HEIGHT_Z = "height_z"        # Z轴高度
    DISTANCE_X = "distance_x"    # X轴距离
    LATERAL_Y = "lateral_y"      # Y轴位置


def apply_colormap(values: np.ndarray, colormap: str = "jet") -> np.ndarray:
    """
    将数值映射到颜色
    
    Args:
        values: 归一化到0-1的数值数组
        colormap: 颜色映射名称 (jet, rainbow, viridis, etc.)
        
    Returns:
        Nx3 颜色数组
    """
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap(colormap)
    colors = cmap(values)[:, :3]  # 去掉alpha通道
    return colors


def colorize_by_axis(points: np.ndarray, axis: int, 
                     vmin: Optional[float] = None, 
                     vmax: Optional[float] = None,
                     colormap: str = "jet") -> np.ndarray:
    """
    按坐标轴着色
    
    Args:
        points: Nx3点云数组
        axis: 轴索引 (0=X, 1=Y, 2=Z)
        vmin, vmax: 值范围，None则自动计算
        colormap: 颜色映射
        
    Returns:
        Nx3颜色数组
    """
    values = points[:, axis]
    
    if vmin is None:
        vmin = np.percentile(values, 2)  # 去掉极端值
    if vmax is None:
        vmax = np.percentile(values, 98)
    
    # 归一化
    normalized = np.clip((values - vmin) / (vmax - vmin + 1e-6), 0, 1)
    
    return apply_colormap(normalized, colormap)


def colorize_by_reflectivity(reflectivity: np.ndarray,
                              colormap: str = "gray") -> np.ndarray:
    """
    按反射率着色
    """
    normalized = reflectivity.astype(np.float64) / 255.0
    return apply_colormap(normalized, colormap)


class PointCloudVisualizer:
    """增强版点云可视化器"""
    
    def __init__(self):
        self.pcd: Optional[o3d.geometry.PointCloud] = None
        self.points: Optional[np.ndarray] = None
        self.reflectivity: Optional[np.ndarray] = None
        self.geometries: List = []
        self.color_mode = ColorMode.HEIGHT_Z
        self.vis: Optional[o3d.visualization.VisualizerWithKeyCallback] = None
        
    def set_point_cloud(self, points: np.ndarray, 
                        reflectivity: Optional[np.ndarray] = None):
        """设置点云数据"""
        self.points = points
        self.reflectivity = reflectivity
        
        self.pcd = o3d.geometry.PointCloud()
        self.pcd.points = o3d.utility.Vector3dVector(points)
        
    def set_pcd(self, pcd: o3d.geometry.PointCloud,
                reflectivity: Optional[np.ndarray] = None):
        """设置Open3D点云对象"""
        self.pcd = pcd
        self.points = np.asarray(pcd.points)
        self.reflectivity = reflectivity
        
        # 尝试从颜色提取反射率
        if reflectivity is None and pcd.has_colors():
            colors = np.asarray(pcd.colors)
            self.reflectivity = (colors[:, 0] * 255).astype(np.uint8)
    
    def apply_color_mode(self, mode: ColorMode):
        """应用颜色模式"""
        self.color_mode = mode
        
        if self.pcd is None or self.points is None:
            return
        
        if mode == ColorMode.UNIFORM:
            colors = np.ones((len(self.points), 3)) * 0.7
        elif mode == ColorMode.REFLECTIVITY:
            if self.reflectivity is not None:
                colors = colorize_by_reflectivity(self.reflectivity, "gray")
            else:
                colors = np.ones((len(self.points), 3)) * 0.5
        elif mode == ColorMode.HEIGHT_Z:
            colors = colorize_by_axis(self.points, 2, colormap="jet")
        elif mode == ColorMode.DISTANCE_X:
            colors = colorize_by_axis(self.points, 0, colormap="viridis")
        elif mode == ColorMode.LATERAL_Y:
            colors = colorize_by_axis(self.points, 1, colormap="coolwarm")
        else:
            colors = np.ones((len(self.points), 3)) * 0.7
        
        self.pcd.colors = o3d.utility.Vector3dVector(colors)
    
    def create_coordinate_frame(self, size: float = 1.0) -> o3d.geometry.TriangleMesh:
        """创建坐标轴"""
        return o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)
    
    def create_ground_grid(self, size: float = 10.0, 
                           resolution: float = 1.0,
                           color: Tuple[float, float, float] = (0.5, 0.5, 0.5)) -> o3d.geometry.LineSet:
        """创建地面网格 (z=0平面)"""
        lines = []
        colors = []
        
        # X方向线条
        for y in np.arange(-size, size + resolution, resolution):
            lines.append([-size, y, 0])
            lines.append([size, y, 0])
            colors.append(color)
        
        # Y方向线条
        for x in np.arange(-size, size + resolution, resolution):
            lines.append([x, -size, 0])
            lines.append([x, size, 0])
            colors.append(color)
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(lines)
        line_set.lines = o3d.utility.Vector2iVector(
            [[i, i+1] for i in range(0, len(lines), 2)]
        )
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set
    
    def visualize(self, 
                  title: str = "Point Cloud Viewer",
                  show_coord: bool = True,
                  show_grid: bool = True,
                  initial_color_mode: ColorMode = ColorMode.HEIGHT_Z,
                  additional_geometries: List = None):
        """
        可视化点云
        
        快捷键:
            1 - 单色模式
            2 - 反射率模式
            3 - Z轴高度模式
            4 - X轴距离模式
            5 - Y轴位置模式
            R - 重置视角
            H - 帮助
        """
        if self.pcd is None:
            print("No point cloud to visualize")
            return
        
        # 应用初始颜色模式
        self.apply_color_mode(initial_color_mode)
        
        # 准备几何体
        self.geometries = [self.pcd]
        
        if show_coord:
            self.geometries.append(self.create_coordinate_frame(1.0))
        
        if show_grid:
            self.geometries.append(self.create_ground_grid(10.0, 1.0))
        
        if additional_geometries:
            self.geometries.extend(additional_geometries)
        
        # 创建可视化器
        self.vis = o3d.visualization.VisualizerWithKeyCallback()
        self.vis.create_window(window_name=title, width=1200, height=800)
        
        # 添加几何体
        for geom in self.geometries:
            self.vis.add_geometry(geom)
        
        # 设置渲染选项
        render_option = self.vis.get_render_option()
        render_option.point_size = 2.0
        render_option.background_color = np.array([0.1, 0.1, 0.15])  # 深色背景
        render_option.show_coordinate_frame = False  # 我们自己添加了
        
        # 设置初始视角 - 俯视图（从上往下看）
        self._set_top_view()
        
        # 注册快捷键
        self._register_callbacks()
        
        # 打印帮助
        self._print_help()
        
        # 运行
        self.vis.run()
        self.vis.destroy_window()
    
    def _set_top_view(self):
        """设置俯视图（从斜上方往下看，适合查看地面）"""
        ctr = self.vis.get_view_control()
        
        # 计算点云中心
        if self.points is not None and len(self.points) > 0:
            center = np.mean(self.points, axis=0)
            center[2] = 0  # 地面
        else:
            center = [5, 0, 0]
        
        ctr.set_lookat(center)
        ctr.set_front([0, -0.3, 0.95])  # 从斜上方往下看
        ctr.set_up([0, 0, 1])  # Z轴朝上
        ctr.set_zoom(0.4)
    
    def _set_front_view(self):
        """设置前视图（从后往前看，沿X轴方向）"""
        ctr = self.vis.get_view_control()
        
        if self.points is not None and len(self.points) > 0:
            center = np.mean(self.points, axis=0)
        else:
            center = [5, 0, 0]
        
        ctr.set_lookat(center)
        ctr.set_front([-1, 0, 0])  # 沿负X方向看
        ctr.set_up([0, 0, 1])  # Z轴朝上
        ctr.set_zoom(0.5)
    
    def _set_side_view(self):
        """设置侧视图（从侧面看，沿Y轴方向）"""
        ctr = self.vis.get_view_control()
        
        if self.points is not None and len(self.points) > 0:
            center = np.mean(self.points, axis=0)
        else:
            center = [5, 0, 0]
        
        ctr.set_lookat(center)
        ctr.set_front([0, 1, 0])  # 沿Y方向看
        ctr.set_up([0, 0, 1])  # Z轴朝上
        ctr.set_zoom(0.5)
    
    def _register_callbacks(self):
        """注册快捷键回调"""
        
        def set_uniform_color(vis):
            self.apply_color_mode(ColorMode.UNIFORM)
            vis.update_geometry(self.pcd)
            print("Color mode: Uniform (gray)")
            return False
        
        def set_reflectivity_color(vis):
            self.apply_color_mode(ColorMode.REFLECTIVITY)
            vis.update_geometry(self.pcd)
            print("Color mode: Reflectivity")
            return False
        
        def set_height_color(vis):
            self.apply_color_mode(ColorMode.HEIGHT_Z)
            vis.update_geometry(self.pcd)
            print("Color mode: Height (Z)")
            return False
        
        def set_distance_color(vis):
            self.apply_color_mode(ColorMode.DISTANCE_X)
            vis.update_geometry(self.pcd)
            print("Color mode: Distance (X)")
            return False
        
        def set_lateral_color(vis):
            self.apply_color_mode(ColorMode.LATERAL_Y)
            vis.update_geometry(self.pcd)
            print("Color mode: Lateral (Y)")
            return False
        
        def reset_view(vis):
            self._set_top_view()
            print("View reset to top view")
            return False
        
        def set_front_view(vis):
            self._set_front_view()
            print("View: Front (looking along X)")
            return False
        
        def set_side_view(vis):
            self._set_side_view()
            print("View: Side (looking along Y)")
            return False
        
        def print_help(vis):
            self._print_help()
            return False
        
        def increase_point_size(vis):
            render_option = vis.get_render_option()
            render_option.point_size = min(render_option.point_size + 0.5, 10.0)
            print(f"Point size: {render_option.point_size}")
            return False
        
        def decrease_point_size(vis):
            render_option = vis.get_render_option()
            render_option.point_size = max(render_option.point_size - 0.5, 0.5)
            print(f"Point size: {render_option.point_size}")
            return False
        
        def zoom_in(vis):
            ctr = vis.get_view_control()
            ctr.scale(0.9)  # 缩小scale值表示放大
            return False
        
        def zoom_out(vis):
            ctr = vis.get_view_control()
            ctr.scale(1.1)  # 增大scale值表示缩小
            return False
        
        # 数字键1-5切换颜色模式
        self.vis.register_key_callback(ord('1'), set_uniform_color)
        self.vis.register_key_callback(ord('2'), set_reflectivity_color)
        self.vis.register_key_callback(ord('3'), set_height_color)
        self.vis.register_key_callback(ord('4'), set_distance_color)
        self.vis.register_key_callback(ord('5'), set_lateral_color)
        
        # 视角控制
        self.vis.register_key_callback(ord('R'), reset_view)  # 俯视图
        self.vis.register_key_callback(ord('F'), set_front_view)  # 前视图
        self.vis.register_key_callback(ord('T'), set_side_view)  # 侧视图
        
        # H帮助
        self.vis.register_key_callback(ord('H'), print_help)
        
        # +/- 调整点大小
        self.vis.register_key_callback(ord(']'), increase_point_size)
        self.vis.register_key_callback(ord('['), decrease_point_size)
        
        # 缩放控制 (用于替代滚轮)
        self.vis.register_key_callback(ord('='), zoom_in)   # = 或 + 放大
        self.vis.register_key_callback(ord('-'), zoom_out)  # - 缩小
    
    def _print_help(self):
        """打印帮助信息"""
        print("\n" + "=" * 55)
        print("       Point Cloud Viewer - Controls")
        print("=" * 55)
        print("\n[Color Modes]")
        print("  1 - Uniform (gray)")
        print("  2 - Reflectivity (grayscale intensity)")
        print("  3 - Height (Z) - Jet colormap [default]")
        print("  4 - Distance (X) - Viridis colormap")
        print("  5 - Lateral (Y) - Coolwarm colormap")
        print("\n[View Presets]")
        print("  R - Top view (bird's eye)")
        print("  F - Front view (looking along X)")
        print("  T - Side view (looking along Y)")
        print("\n[Display]")
        print("  [ / ] - Decrease/Increase point size")
        print("  = / - - Zoom in/out (keyboard)")
        print("\n[Mouse Controls]")
        print("  Left button   - Rotate (drag)")
        print("  Middle button - Pan (drag)")
        print("  Scroll wheel  - Zoom")
        print("  Ctrl + Left   - Pan (alternative)")
        print("  Shift + Left  - Roll")
        print("\n[Tips]")
        print("  - If scroll feels reversed, use = / - keys")
        print("  - Press R to reset to default view")
        print("  - Press H to show this help")
        print("=" * 55 + "\n")


def visualize_calibration_result(raw_pcd: o3d.geometry.PointCloud,
                                  calibrated_pcd: o3d.geometry.PointCloud,
                                  ground_pcd: Optional[o3d.geometry.PointCloud] = None,
                                  reflectivity: Optional[np.ndarray] = None,
                                  title: str = "Calibration Result"):
    """
    可视化标定结果
    
    Args:
        raw_pcd: 原始点云
        calibrated_pcd: 标定后的点云
        ground_pcd: 地面点云
        reflectivity: 反射率数据
        title: 窗口标题
    """
    vis = PointCloudVisualizer()
    vis.set_pcd(calibrated_pcd, reflectivity)
    
    # 准备额外几何体
    additional = []
    
    # 添加地面点（如果有）
    if ground_pcd is not None:
        ground_vis = o3d.geometry.PointCloud(ground_pcd)
        ground_vis.paint_uniform_color([0.2, 0.8, 0.2])  # 绿色
        additional.append(ground_vis)
    
    vis.visualize(
        title=title,
        show_coord=True,
        show_grid=True,
        initial_color_mode=ColorMode.HEIGHT_Z,
        additional_geometries=additional
    )


def visualize_detection_result(roi_pcd: o3d.geometry.PointCloud,
                                obstacle_pcd: o3d.geometry.PointCloud,
                                x_min: float,
                                reflectivity: Optional[np.ndarray] = None,
                                title: str = "Detection Result"):
    """
    可视化检测结果
    
    Args:
        roi_pcd: ROI区域点云
        obstacle_pcd: 障碍物点云
        x_min: 最近障碍物距离
        reflectivity: 反射率数据
        title: 窗口标题
    """
    # 创建可视化器
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name=f"{title} - Nearest: {x_min:.2f}m", width=1200, height=800)
    
    # ROI点云（灰色）
    roi_vis = o3d.geometry.PointCloud(roi_pcd)
    points = np.asarray(roi_vis.points)
    colors = colorize_by_axis(points, 2, colormap="Blues")
    roi_vis.colors = o3d.utility.Vector3dVector(colors)
    vis.add_geometry(roi_vis)
    
    # 障碍物点云（红色）
    if len(obstacle_pcd.points) > 0:
        obstacle_vis = o3d.geometry.PointCloud(obstacle_pcd)
        obstacle_vis.paint_uniform_color([1.0, 0.2, 0.2])
        vis.add_geometry(obstacle_vis)
        
        # 包围盒
        aabb = obstacle_vis.get_axis_aligned_bounding_box()
        aabb.color = (1, 0, 0)
        vis.add_geometry(aabb)
    
    # 坐标轴和网格
    coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
    vis.add_geometry(coord)
    
    # 地面网格
    grid_lines = []
    for y in np.arange(-5, 6, 1):
        grid_lines.append([-2, y, 0])
        grid_lines.append([20, y, 0])
    for x in np.arange(-2, 21, 1):
        grid_lines.append([x, -5, 0])
        grid_lines.append([x, 5, 0])
    
    grid = o3d.geometry.LineSet()
    grid.points = o3d.utility.Vector3dVector(grid_lines)
    grid.lines = o3d.utility.Vector2iVector([[i, i+1] for i in range(0, len(grid_lines), 2)])
    grid.paint_uniform_color([0.4, 0.4, 0.4])
    vis.add_geometry(grid)
    
    # 设置渲染选项
    render_option = vis.get_render_option()
    render_option.point_size = 2.0
    render_option.background_color = np.array([0.1, 0.1, 0.15])
    
    # 设置视角
    ctr = vis.get_view_control()
    ctr.set_lookat([5, 0, 0])
    ctr.set_front([0, -0.3, 1])
    ctr.set_up([0, 0, 1])
    ctr.set_zoom(0.3)
    
    # 打印控制帮助
    print("\n" + "=" * 40)
    print("Detection Result Viewer")
    print(f"Nearest obstacle: {x_min:.2f} m")
    print("=" * 40)
    print("Mouse: Left=Rotate, Middle=Pan, Right=Zoom")
    print("=" * 40 + "\n")
    
    vis.run()
    vis.destroy_window()
