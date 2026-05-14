"""
增强版点云可视化器
- 内置控制面板（颜色模式、视角预设）
- 颜色标尺
- 障碍物分类显示（停止区、减速区、检测外）
"""

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering
from typing import Optional, List, Tuple
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端


class EnhancedVisualizer:
    """增强版点云可视化器"""
    
    # 颜色模式
    MODE_HEIGHT = "height"
    MODE_DISTANCE = "distance"
    MODE_REFLECTIVITY = "reflectivity"
    MODE_ZONE = "zone"
    MODE_UNIFORM = "uniform"
    
    def __init__(self):
        self.pcd: Optional[o3d.geometry.PointCloud] = None
        self.points: Optional[np.ndarray] = None
        self.reflectivity: Optional[np.ndarray] = None
        self.ground_pcd: Optional[o3d.geometry.PointCloud] = None
        
        # 检测结果
        self.roi_pcd: Optional[o3d.geometry.PointCloud] = None
        self.obstacle_pcd: Optional[o3d.geometry.PointCloud] = None
        self.x_min: float = float('inf')
        self.stop_distance: float = 5.0
        self.slow_distance: float = 15.0
        
        self.current_mode = self.MODE_HEIGHT
        self.app: Optional[gui.Application] = None
        self.window: Optional[gui.Application.Window] = None
        self.scene_widget: Optional[gui.SceneWidget] = None
        
    def set_pcd(self, pcd: o3d.geometry.PointCloud, 
                reflectivity: Optional[np.ndarray] = None):
        """设置点云"""
        self.pcd = o3d.geometry.PointCloud(pcd)
        self.points = np.asarray(pcd.points)
        self.reflectivity = reflectivity
        
        print(f"[set_pcd] points={len(self.points)}, reflectivity={'provided' if reflectivity is not None else 'None'}")
        
        if reflectivity is None and pcd.has_colors():
            colors = np.asarray(pcd.colors)
            self.reflectivity = (colors[:, 0] * 255).astype(np.uint8)
            print(f"[set_pcd] Extracted reflectivity from pcd colors, shape={len(self.reflectivity)}")
    
    def set_ground_pcd(self, ground_pcd: o3d.geometry.PointCloud):
        """设置地面点云"""
        self.ground_pcd = ground_pcd
    
    def set_detection_result(self, roi_pcd: o3d.geometry.PointCloud,
                              obstacle_pcd: o3d.geometry.PointCloud,
                              x_min: float,
                              stop_distance: float = 5.0,
                              slow_distance: float = 15.0,
                              reflectivity: Optional[np.ndarray] = None):
        """设置检测结果"""
        self.roi_pcd = roi_pcd
        self.obstacle_pcd = obstacle_pcd
        self.x_min = x_min
        self.stop_distance = stop_distance
        self.slow_distance = slow_distance
        
        # 使用ROI点云作为主点云
        self.pcd = o3d.geometry.PointCloud(roi_pcd)
        self.points = np.asarray(roi_pcd.points)
        
        # 注意：检测结果模式下不使用反射率（因为ROI是过滤后的点云，大小与原始反射率数组不匹配）
        self.reflectivity = None
    
    def _apply_colormap(self, values: np.ndarray, cmap_name: str = "jet") -> np.ndarray:
        """应用颜色映射"""
        cmap = plt.get_cmap(cmap_name)
        colors = cmap(values)[:, :3]
        return colors
    
    def _colorize_by_height(self) -> np.ndarray:
        """按高度着色"""
        z = self.points[:, 2]
        z_min, z_max = np.percentile(z, [2, 98])
        normalized = np.clip((z - z_min) / (z_max - z_min + 1e-6), 0, 1)
        return self._apply_colormap(normalized, "jet")
    
    def _colorize_by_distance(self) -> np.ndarray:
        """按距离着色"""
        x = self.points[:, 0]
        x_min, x_max = 0, 25
        normalized = np.clip((x - x_min) / (x_max - x_min + 1e-6), 0, 1)
        return self._apply_colormap(normalized, "viridis")
    
    def _colorize_by_reflectivity(self) -> np.ndarray:
        """按反射率着色 - 高反射率用亮黄色突出显示车道线"""
        if self.reflectivity is None:
            print("[Reflectivity] No reflectivity data available, showing gray")
            return np.ones((len(self.points), 3)) * 0.5
        
        ref = self.reflectivity.astype(np.float64)
        
        # 调试信息
        print(f"[Reflectivity] Data shape: points={len(self.points)}, reflectivity={len(ref)}")
        print(f"[Reflectivity] Range: min={ref.min():.1f}, max={ref.max():.1f}, mean={ref.mean():.1f}")
        
        # 检查数组大小是否匹配
        if len(ref) != len(self.points):
            print(f"[Reflectivity] Size mismatch! Using gray")
            return np.ones((len(self.points), 3)) * 0.5
        
        colors = np.zeros((len(self.points), 3))
        
        # 使用百分位数自动确定阈值，突出高反射率点
        p85 = np.percentile(ref, 85)
        p95 = np.percentile(ref, 95)
        print(f"[Reflectivity] Thresholds: p85={p85:.1f}, p95={p95:.1f}")
        
        low_mask = ref < p85
        mid_mask = (ref >= p85) & (ref < p95)
        high_mask = ref >= p95
        
        print(f"[Reflectivity] Points: low={np.sum(low_mask)}, mid={np.sum(mid_mask)}, high={np.sum(high_mask)}")
        
        # 低反射率（85%的点）：深蓝黑色背景
        colors[low_mask, 0] = 0.03
        colors[low_mask, 1] = 0.03
        colors[low_mask, 2] = 0.08
        
        # 中反射率（10%的点）：橙色
        colors[mid_mask, 0] = 1.0
        colors[mid_mask, 1] = 0.5
        colors[mid_mask, 2] = 0.0
        
        # 高反射率（5%的点）：亮黄/白色（车道线）
        colors[high_mask, 0] = 1.0
        colors[high_mask, 1] = 1.0
        colors[high_mask, 2] = 0.3
        
        return colors
    
    def _colorize_by_zone(self) -> np.ndarray:
        """按区域分类着色"""
        x = self.points[:, 0]
        colors = np.zeros((len(self.points), 3))
        
        # 停止区 (红色) - x < stop_distance
        stop_mask = x < self.stop_distance
        colors[stop_mask] = [1.0, 0.2, 0.2]
        
        # 减速区 (橙色) - stop_distance <= x < slow_distance
        slow_mask = (x >= self.stop_distance) & (x < self.slow_distance)
        colors[slow_mask] = [1.0, 0.6, 0.2]
        
        # 安全区 (绿色) - x >= slow_distance
        safe_mask = x >= self.slow_distance
        colors[safe_mask] = [0.2, 0.8, 0.4]
        
        return colors
    
    def _apply_color_mode(self, mode: str):
        """应用颜色模式"""
        self.current_mode = mode
        
        if self.pcd is None or self.points is None:
            return
        
        if mode == self.MODE_HEIGHT:
            colors = self._colorize_by_height()
        elif mode == self.MODE_DISTANCE:
            colors = self._colorize_by_distance()
        elif mode == self.MODE_REFLECTIVITY:
            colors = self._colorize_by_reflectivity()
        elif mode == self.MODE_ZONE:
            colors = self._colorize_by_zone()
        else:
            colors = np.ones((len(self.points), 3)) * 0.6
        
        self.pcd.colors = o3d.utility.Vector3dVector(colors)
    
    def _create_colorbar_texture(self, mode: str, width: int = 30, height: int = 256) -> np.ndarray:
        """创建颜色标尺图像"""
        fig, ax = plt.subplots(figsize=(0.5, 3), dpi=100)
        
        if mode == self.MODE_HEIGHT:
            cmap = plt.cm.jet
            z = self.points[:, 2] if self.points is not None else np.array([0, 1])
            vmin, vmax = np.percentile(z, [2, 98])
            label = "Height (m)"
        elif mode == self.MODE_DISTANCE:
            cmap = plt.cm.viridis
            vmin, vmax = 0, 25
            label = "Distance (m)"
        elif mode == self.MODE_ZONE:
            # 自定义区域颜色条
            from matplotlib.colors import ListedColormap
            colors = ['#ff3333', '#ff9933', '#33cc66']
            cmap = ListedColormap(colors)
            vmin, vmax = 0, self.slow_distance
            label = "Zone"
        else:
            cmap = plt.cm.gray
            vmin, vmax = 0, 255
            label = "Reflectivity"
        
        norm = plt.Normalize(vmin=vmin, vmax=vmax)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        
        cbar = fig.colorbar(sm, cax=ax)
        cbar.set_label(label, fontsize=8)
        cbar.ax.tick_params(labelsize=7)
        
        if mode == self.MODE_ZONE:
            cbar.set_ticks([self.stop_distance/2, 
                          (self.stop_distance + self.slow_distance)/2,
                          self.slow_distance])
            cbar.set_ticklabels(['Stop', 'Slow', 'Safe'])
        
        fig.tight_layout()
        fig.canvas.draw()
        
        # 转换为numpy数组
        data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
        
        plt.close(fig)
        return data
    
    def visualize(self, title: str = "Point Cloud Viewer"):
        """启动可视化 - 使用Open3D GUI模块"""
        self._visualize_with_gui(title)
    
    def _visualize_traditional(self, title: str):
        """使用传统可视化器"""
        if self.pcd is None:
            print("No point cloud to visualize")
            return
        
        # 应用初始颜色
        self._apply_color_mode(self.MODE_HEIGHT)
        
        # 创建可视化器
        vis = o3d.visualization.VisualizerWithKeyCallback()
        vis.create_window(window_name=title, width=1200, height=800)
        
        # 添加点云
        vis.add_geometry(self.pcd)
        
        # 添加地面点（绿色）
        if self.ground_pcd is not None:
            ground_vis = o3d.geometry.PointCloud(self.ground_pcd)
            ground_vis.paint_uniform_color([0.2, 0.8, 0.3])
            vis.add_geometry(ground_vis)
        
        # 添加障碍物点（高亮）
        if self.obstacle_pcd is not None and len(self.obstacle_pcd.points) > 0:
            obs_vis = o3d.geometry.PointCloud(self.obstacle_pcd)
            obs_vis.paint_uniform_color([1.0, 0.0, 0.0])
            vis.add_geometry(obs_vis)
            
            # 包围盒
            aabb = obs_vis.get_axis_aligned_bounding_box()
            aabb.color = (1, 0, 0)
            vis.add_geometry(aabb)
        
        # 坐标轴
        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
        vis.add_geometry(coord)
        
        # 地面网格
        grid = self._create_ground_grid()
        vis.add_geometry(grid)
        
        # 区域边界线
        if self.roi_pcd is not None or self.obstacle_pcd is not None:
            zone_lines = self._create_zone_lines()
            for line in zone_lines:
                vis.add_geometry(line)
        
        # 渲染选项
        render_opt = vis.get_render_option()
        render_opt.point_size = 2.0
        render_opt.background_color = np.array([0.1, 0.1, 0.15])
        
        # 设置视角
        self._set_view(vis)
        
        # 注册回调
        self._register_callbacks(vis)
        
        # 打印帮助
        self._print_help()
        
        vis.run()
        vis.destroy_window()
    
    def _create_ground_grid(self, size: float = 20.0, spacing: float = 2.0) -> o3d.geometry.LineSet:
        """创建地面网格"""
        lines = []
        
        # X方向线（主要方向）
        for y in np.arange(-5, 6, spacing):
            lines.append([-2, y, 0])
            lines.append([size, y, 0])
        
        # Y方向线
        for x in np.arange(-2, size + 1, spacing):
            lines.append([x, -5, 0])
            lines.append([x, 5, 0])
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(lines)
        line_set.lines = o3d.utility.Vector2iVector(
            [[i, i+1] for i in range(0, len(lines), 2)]
        )
        line_set.paint_uniform_color([0.3, 0.3, 0.3])
        
        return line_set
    
    def _create_zone_lines(self) -> List[o3d.geometry.LineSet]:
        """创建区域边界线"""
        lines = []
        
        # 停止区边界 (红色)
        stop_line = o3d.geometry.LineSet()
        stop_points = [
            [self.stop_distance, -5, 0], [self.stop_distance, 5, 0],
            [self.stop_distance, -5, 0], [self.stop_distance, -5, 2],
            [self.stop_distance, 5, 0], [self.stop_distance, 5, 2],
        ]
        stop_line.points = o3d.utility.Vector3dVector(stop_points)
        stop_line.lines = o3d.utility.Vector2iVector([[0,1], [2,3], [4,5]])
        stop_line.paint_uniform_color([1.0, 0.3, 0.3])
        lines.append(stop_line)
        
        # 减速区边界 (橙色)
        slow_line = o3d.geometry.LineSet()
        slow_points = [
            [self.slow_distance, -5, 0], [self.slow_distance, 5, 0],
            [self.slow_distance, -5, 0], [self.slow_distance, -5, 2],
            [self.slow_distance, 5, 0], [self.slow_distance, 5, 2],
        ]
        slow_line.points = o3d.utility.Vector3dVector(slow_points)
        slow_line.lines = o3d.utility.Vector2iVector([[0,1], [2,3], [4,5]])
        slow_line.paint_uniform_color([1.0, 0.6, 0.2])
        lines.append(slow_line)
        
        return lines
    
    def _set_view(self, vis):
        """设置初始视角"""
        ctr = vis.get_view_control()
        
        if self.points is not None and len(self.points) > 0:
            center = np.mean(self.points, axis=0)
            center[2] = 0
        else:
            center = [5, 0, 0]
        
        ctr.set_lookat(center)
        ctr.set_front([0, -0.4, 0.9])
        ctr.set_up([0, 0, 1])
        ctr.set_zoom(0.35)
    
    def _register_callbacks(self, vis):
        """注册快捷键"""
        
        def set_height_mode(v):
            self._apply_color_mode(self.MODE_HEIGHT)
            v.update_geometry(self.pcd)
            print("[3] Color: Height (Z) - Jet")
            return False
        
        def set_distance_mode(v):
            self._apply_color_mode(self.MODE_DISTANCE)
            v.update_geometry(self.pcd)
            print("[4] Color: Distance (X) - Viridis")
            return False
        
        def set_reflectivity_mode(v):
            self._apply_color_mode(self.MODE_REFLECTIVITY)
            v.update_geometry(self.pcd)
            print("[2] Color: Reflectivity")
            return False
        
        def set_zone_mode(v):
            self._apply_color_mode(self.MODE_ZONE)
            v.update_geometry(self.pcd)
            print(f"[5] Color: Zone (Stop<{self.stop_distance}m, Slow<{self.slow_distance}m)")
            return False
        
        def set_uniform_mode(v):
            self._apply_color_mode(self.MODE_UNIFORM)
            v.update_geometry(self.pcd)
            print("[1] Color: Uniform (Gray)")
            return False
        
        def reset_view(v):
            self._set_view(v)
            print("[R] View: Reset to top")
            return False
        
        def front_view(v):
            ctr = v.get_view_control()
            ctr.set_front([-1, 0, 0])
            ctr.set_up([0, 0, 1])
            print("[F] View: Front")
            return False
        
        def side_view(v):
            ctr = v.get_view_control()
            ctr.set_front([0, 1, 0])
            ctr.set_up([0, 0, 1])
            print("[T] View: Side")
            return False
        
        def increase_point_size(v):
            opt = v.get_render_option()
            opt.point_size = min(opt.point_size + 0.5, 10.0)
            print(f"[]] Point size: {opt.point_size}")
            return False
        
        def decrease_point_size(v):
            opt = v.get_render_option()
            opt.point_size = max(opt.point_size - 0.5, 0.5)
            print(f"[[] Point size: {opt.point_size}")
            return False
        
        def print_help_cb(v):
            self._print_help()
            return False
        
        # 颜色模式
        vis.register_key_callback(ord('1'), set_uniform_mode)
        vis.register_key_callback(ord('2'), set_reflectivity_mode)
        vis.register_key_callback(ord('3'), set_height_mode)
        vis.register_key_callback(ord('4'), set_distance_mode)
        vis.register_key_callback(ord('5'), set_zone_mode)
        
        # 视角
        vis.register_key_callback(ord('R'), reset_view)
        vis.register_key_callback(ord('F'), front_view)
        vis.register_key_callback(ord('T'), side_view)
        
        # 点大小
        vis.register_key_callback(ord('['), decrease_point_size)
        vis.register_key_callback(ord(']'), increase_point_size)
        
        # 帮助
        vis.register_key_callback(ord('H'), print_help_cb)
    
    def _visualize_with_gui(self, title: str):
        """使用Open3D GUI模块可视化 - 带内置控制面板"""
        if self.pcd is None:
            print("No point cloud to visualize")
            return
        
        # 应用初始颜色
        self._apply_color_mode(self.MODE_HEIGHT)
        
        # 初始化GUI
        gui.Application.instance.initialize()
        
        # 创建窗口
        self.window = gui.Application.instance.create_window(title, 1400, 900)
        
        # 创建场景
        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(self.window.renderer)
        self.scene_widget.scene.set_background([0.1, 0.1, 0.15, 1.0])
        
        # 材质
        mat = rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.point_size = 3.0
        
        # 添加点云
        self.scene_widget.scene.add_geometry("pointcloud", self.pcd, mat)
        
        # 添加地面点
        if self.ground_pcd is not None:
            ground_vis = o3d.geometry.PointCloud(self.ground_pcd)
            ground_vis.paint_uniform_color([0.2, 0.8, 0.3])
            self.scene_widget.scene.add_geometry("ground", ground_vis, mat)
        
        # 添加障碍物点
        if self.obstacle_pcd is not None and len(self.obstacle_pcd.points) > 0:
            obs_vis = o3d.geometry.PointCloud(self.obstacle_pcd)
            obs_vis.paint_uniform_color([1.0, 0.0, 0.0])
            mat_obs = rendering.MaterialRecord()
            mat_obs.shader = "defaultUnlit"
            mat_obs.point_size = 5.0
            self.scene_widget.scene.add_geometry("obstacle", obs_vis, mat_obs)
        
        # 添加坐标轴
        coord = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
        self.scene_widget.scene.add_geometry("coord", coord, mat)
        
        # 添加地面网格
        grid = self._create_ground_grid()
        mat_line = rendering.MaterialRecord()
        mat_line.shader = "unlitLine"
        mat_line.line_width = 1.0
        self.scene_widget.scene.add_geometry("grid", grid, mat_line)
        
        # 添加区域边界线
        zone_lines = self._create_zone_lines()
        for i, line in enumerate(zone_lines):
            mat_zone = rendering.MaterialRecord()
            mat_zone.shader = "unlitLine"
            mat_zone.line_width = 3.0
            self.scene_widget.scene.add_geometry(f"zone_{i}", line, mat_zone)
        
        # 设置相机
        bounds = self.pcd.get_axis_aligned_bounding_box()
        self.scene_widget.setup_camera(60, bounds, bounds.get_center())
        self.scene_widget.look_at(bounds.get_center(), 
                                   bounds.get_center() + np.array([0, -10, 15]),
                                   [0, 0, 1])
        
        # 创建控制面板
        panel = gui.Vert(5, gui.Margins(10, 10, 10, 10))
        
        # 标题
        title_label = gui.Label("== Controls ==")
        title_label.text_color = gui.Color(1, 1, 1)
        panel.add_child(title_label)
        
        panel.add_child(gui.Label(""))
        
        # 颜色模式
        color_label = gui.Label("[Color Mode]")
        color_label.text_color = gui.Color(0.8, 0.8, 0.2)
        panel.add_child(color_label)
        
        # 颜色按钮
        btn_uniform = gui.Button("1: Gray")
        btn_uniform.set_on_clicked(lambda: self._on_color_change(self.MODE_UNIFORM))
        panel.add_child(btn_uniform)
        
        btn_reflect = gui.Button("2: Intensity")
        btn_reflect.set_on_clicked(lambda: self._on_color_change(self.MODE_REFLECTIVITY))
        panel.add_child(btn_reflect)
        
        btn_height = gui.Button("3: Height Z")
        btn_height.set_on_clicked(lambda: self._on_color_change(self.MODE_HEIGHT))
        panel.add_child(btn_height)
        
        btn_dist = gui.Button("4: Distance X")
        btn_dist.set_on_clicked(lambda: self._on_color_change(self.MODE_DISTANCE))
        panel.add_child(btn_dist)
        
        btn_zone = gui.Button("5: Zone")
        btn_zone.set_on_clicked(lambda: self._on_color_change(self.MODE_ZONE))
        panel.add_child(btn_zone)
        
        panel.add_child(gui.Label(""))
        
        # 视角
        view_label = gui.Label("[View]")
        view_label.text_color = gui.Color(0.8, 0.8, 0.2)
        panel.add_child(view_label)
        
        btn_top = gui.Button("R: Top")
        btn_top.set_on_clicked(self._on_top_view)
        panel.add_child(btn_top)
        
        btn_front = gui.Button("F: Front")
        btn_front.set_on_clicked(self._on_front_view)
        panel.add_child(btn_front)
        
        btn_side = gui.Button("T: Side")
        btn_side.set_on_clicked(self._on_side_view)
        panel.add_child(btn_side)
        
        panel.add_child(gui.Label(""))
        
        # 鼠标说明
        mouse_label = gui.Label("[Mouse]")
        mouse_label.text_color = gui.Color(0.8, 0.8, 0.2)
        panel.add_child(mouse_label)
        panel.add_child(gui.Label("Left: Rotate"))
        panel.add_child(gui.Label("Mid: Pan"))
        panel.add_child(gui.Label("Scroll: Zoom"))
        
        panel.add_child(gui.Label(""))
        
        # 区域说明
        zone_info = gui.Label("[Zone]")
        zone_info.text_color = gui.Color(0.8, 0.8, 0.2)
        panel.add_child(zone_info)
        
        stop_label = gui.Label("Red: STOP <5m")
        stop_label.text_color = gui.Color(1, 0.3, 0.3)
        panel.add_child(stop_label)
        
        slow_label = gui.Label("Orange: SLOW <15m")
        slow_label.text_color = gui.Color(1, 0.6, 0.2)
        panel.add_child(slow_label)
        
        safe_label = gui.Label("Green: SAFE >=15m")
        safe_label.text_color = gui.Color(0.3, 0.8, 0.4)
        panel.add_child(safe_label)
        
        # 障碍物信息
        if self.x_min < float('inf'):
            panel.add_child(gui.Label(""))
            panel.add_child(gui.Label("-" * 18))
            
            zone = "STOP!" if self.x_min < self.stop_distance else \
                   "SLOW" if self.x_min < self.slow_distance else "SAFE"
            
            obs_label = gui.Label(f"Nearest: {self.x_min:.2f}m")
            if self.x_min < self.stop_distance:
                obs_label.text_color = gui.Color(1, 0.2, 0.2)
            elif self.x_min < self.slow_distance:
                obs_label.text_color = gui.Color(1, 0.6, 0.2)
            else:
                obs_label.text_color = gui.Color(0.4, 1, 0.5)
            panel.add_child(obs_label)
            
            zone_label = gui.Label(f"Status: [{zone}]")
            if self.x_min < self.stop_distance:
                zone_label.text_color = gui.Color(1, 0.2, 0.2)
            elif self.x_min < self.slow_distance:
                zone_label.text_color = gui.Color(1, 0.6, 0.2)
            else:
                zone_label.text_color = gui.Color(0.4, 1, 0.5)
            panel.add_child(zone_label)
        
        # 布局
        self.window.add_child(self.scene_widget)
        self.window.add_child(panel)
        
        # 设置布局
        def on_layout(ctx):
            r = self.window.content_rect
            panel_width = 180
            self.scene_widget.frame = gui.Rect(0, 0, r.width - panel_width, r.height)
            panel.frame = gui.Rect(r.width - panel_width, 0, panel_width, r.height)
        
        self.window.set_on_layout(on_layout)
        
        # 注册键盘事件
        self.window.set_on_key(self._on_key)
        
        # 运行
        gui.Application.instance.run()
    
    def _on_color_change(self, mode: str):
        """颜色模式改变"""
        self._apply_color_mode(mode)
        mat = rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.point_size = 3.0
        self.scene_widget.scene.remove_geometry("pointcloud")
        self.scene_widget.scene.add_geometry("pointcloud", self.pcd, mat)
    
    def _on_top_view(self):
        """俯视图"""
        bounds = self.pcd.get_axis_aligned_bounding_box()
        center = bounds.get_center()
        self.scene_widget.look_at(center, center + np.array([0, -8, 12]), [0, 0, 1])
    
    def _on_front_view(self):
        """前视图"""
        bounds = self.pcd.get_axis_aligned_bounding_box()
        center = bounds.get_center()
        self.scene_widget.look_at(center, center + np.array([-15, 0, 2]), [0, 0, 1])
    
    def _on_side_view(self):
        """侧视图"""
        bounds = self.pcd.get_axis_aligned_bounding_box()
        center = bounds.get_center()
        self.scene_widget.look_at(center, center + np.array([0, 15, 2]), [0, 0, 1])
    
    def _on_key(self, event):
        """键盘事件"""
        if event.type == gui.KeyEvent.Type.DOWN:
            if event.key == ord('1'):
                self._on_color_change(self.MODE_UNIFORM)
                return True
            elif event.key == ord('2'):
                self._on_color_change(self.MODE_REFLECTIVITY)
                return True
            elif event.key == ord('3'):
                self._on_color_change(self.MODE_HEIGHT)
                return True
            elif event.key == ord('4'):
                self._on_color_change(self.MODE_DISTANCE)
                return True
            elif event.key == ord('5'):
                self._on_color_change(self.MODE_ZONE)
                return True
            elif event.key == ord('R') or event.key == ord('r'):
                self._on_top_view()
                return True
            elif event.key == ord('F') or event.key == ord('f'):
                self._on_front_view()
                return True
            elif event.key == ord('T') or event.key == ord('t'):
                self._on_side_view()
                return True
        return False
    
    def _print_help(self):
        """打印帮助"""
        print("\n" + "=" * 55)
        print("          Point Cloud Viewer - Controls")
        print("=" * 55)
        print()
        print("  [Color Mode]")
        print("    1  - Gray (uniform)")
        print("    2  - Intensity (lane lines)")
        print("    3  - Height Z (jet) [default]")
        print("    4  - Distance X (viridis)")
        print("    5  - Zone (stop/slow/safe)")
        print()
        print("  [View]")
        print("    R  - Top view")
        print("    F  - Front view")
        print("    T  - Side view")
        print()
        print("  [Mouse]")
        print("    Left   - Rotate")
        print("    Middle - Pan")
        print("    Scroll - Zoom")
        print()
        print("  [Zone]")
        print(f"    Red    - STOP (< {self.stop_distance}m)")
        print(f"    Orange - SLOW (< {self.slow_distance}m)")
        print(f"    Green  - SAFE (>= {self.slow_distance}m)")
        print()
        if self.x_min < float('inf'):
            zone = "STOP" if self.x_min < self.stop_distance else \
                   "SLOW" if self.x_min < self.slow_distance else "SAFE"
            print(f"  [Nearest: {self.x_min:.2f}m - {zone}]")
        print("=" * 55 + "\n")
