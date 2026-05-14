"""
Point Cloud Viewer: Interactive visualization using Open3D GUI
Features: View mode switching, reflectivity display, ground grid, point picking, info panel
Interface: set_pcd, set_ground_pcd, set_detection_result, visualize
"""
import os
import sys
import threading
import numpy as np
from typing import Optional, Dict
import weakref

# Package root directory (calibration_tool)
_CALIB_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CALIB_ROOT not in sys.path:
    sys.path.insert(0, _CALIB_ROOT)


# Global application thread manager for Open3D GUI
# 根据搜索结果，Filament 引擎要求所有窗口在同一线程中创建
# 使用单一应用线程可以避免 "thread not adopted" 错误
class Open3DAppThread:
    """管理 Open3D GUI 应用线程，确保所有窗口在同一线程中创建"""
    _instance = None
    _lock = threading.Lock()
    _app_thread = None
    _request_queue = None
    _app_initialized = False
    _app = None
    
    def __init__(self):
        self._windows: Dict[str, weakref.ref] = {}
        self._window_titles: Dict[str, str] = {}
    
    @classmethod
    def instance(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance
    
    def _ensure_app_thread(self):
        """确保应用线程已启动"""
        if self._app_thread is None or not self._app_thread.is_alive():
            import queue
            self._request_queue = queue.Queue()
            self._app_initialized = False
            
            def app_thread_main():
                """应用线程主函数 - 所有窗口都在此线程中创建"""
                import open3d.visualization.gui as gui
                import queue as queue_module
                try:
                    app = gui.Application.instance
                    app.initialize()
                    self._app = app
                    self._app_initialized = True
                    
                    # 处理窗口创建请求
                    # 根据搜索结果，Open3D 的 app.run() 会阻塞直到所有窗口关闭
                    # 所以我们需要在创建窗口后立即运行 app.run()
                    # 每次只能处理一个窗口，窗口关闭后才能创建下一个
                    while True:
                        try:
                            # 等待窗口创建请求
                            request = self._request_queue.get()
                            if request is None:  # 退出信号
                                break
                            
                            request_type, args = request
                            if request_type == 'create_window':
                                viewer_id, title, width, height, viewer_obj = args
                                try:
                                    # 在应用线程中创建窗口
                                    window = app.create_window(title, width, height)
                                    
                                    # 设置窗口内容
                                    self._setup_window_content(window, viewer_obj)
                                    
                                    # 运行事件循环（阻塞直到窗口关闭）
                                    # 这是关键：在应用线程中运行，确保 Filament 引擎正确初始化
                                    app.run()
                                    
                                    # 窗口关闭后，清理并继续处理下一个请求
                                    if viewer_obj._viewer_id:
                                        self.unregister_window(viewer_obj._viewer_id)
                                    viewer_obj._window = None
                                    viewer_obj._app_instance = None
                                    
                                except Exception as e:
                                    print(f"窗口创建/运行错误: {e}")
                                    import traceback
                                    traceback.print_exc()
                                    # 清理
                                    if viewer_obj._viewer_id:
                                        self.unregister_window(viewer_obj._viewer_id)
                                    viewer_obj._window = None
                                    viewer_obj._app_instance = None
                        except Exception as e:
                            print(f"应用线程错误: {e}")
                            import traceback
                            traceback.print_exc()
                except Exception as e:
                    print(f"应用初始化错误: {e}")
                    import traceback
                    traceback.print_exc()
            
            self._app_thread = threading.Thread(target=app_thread_main, daemon=True)
            self._app_thread.start()
            
            # 等待初始化完成
            import time
            timeout = 5.0
            start_time = time.time()
            while not self._app_initialized and (time.time() - start_time) < timeout:
                time.sleep(0.1)
    
    def _setup_window_content(self, window, viewer_obj):
        """在应用线程中设置窗口内容"""
        # 这个方法会在应用线程中调用，设置窗口的所有内容
        # 由于在应用线程中，可以直接访问 viewer_obj 的所有属性
        print(f"[Open3DAppThread._setup_window_content] 开始设置窗口内容，viewer_id={viewer_obj._viewer_id}")
        viewer_obj._window = window
        viewer_obj._app_instance = self._app
        
        # 注册窗口
        if viewer_obj._viewer_id:
            self.register_window(viewer_obj._viewer_id, window, window.title)
            print(f"[Open3DAppThread._setup_window_content] 窗口已注册: {viewer_obj._viewer_id}")
        
        # 调用 viewer 的窗口设置方法
        viewer_obj._setup_window_in_app_thread(window)
        
        # 通知主窗体窗口已打开
        if viewer_obj._on_window_opened_callback is not None:
            print(f"[Open3DAppThread._setup_window_content] 调用 on_window_opened_callback")
            try:
                # 使用 Qt 的 postEvent 或信号机制来跨线程通信
                from PyQt5.QtWidgets import QApplication
                app = QApplication.instance()
                if app is not None:
                    # 使用 QApplication.postEvent 或直接调用（如果回调是线程安全的）
                    # 这里先尝试直接调用，如果不行再用 postEvent
                    viewer_obj._on_window_opened_callback()
                    print(f"[Open3DAppThread._setup_window_content] on_window_opened_callback 调用成功")
                else:
                    print(f"[Open3DAppThread._setup_window_content] 警告: 没有 QApplication 实例，无法通知主窗体")
            except Exception as e:
                print(f"[Open3DAppThread._setup_window_content] 调用 on_window_opened_callback 失败: {e}")
                import traceback
                traceback.print_exc()
    
    def create_window_in_app_thread(self, viewer_id, title, width, height, viewer_obj):
        """在应用线程中创建窗口"""
        # 在创建窗口之前再次检查是否有窗口打开（双重检查）
        with self._lock:
            active_windows = []
            for vid, window_ref in list(self._windows.items()):
                w = window_ref()
                if w is not None:
                    active_windows.append(vid)
                else:
                    # 清理失效的引用
                    if vid in self._windows:
                        del self._windows[vid]
                    if vid in self._window_titles:
                        del self._window_titles[vid]
            
            if len(active_windows) > 0:
                # 已有窗口打开，不创建新窗口
                return False
        
        self._ensure_app_thread()
        if self._request_queue is not None:
            self._request_queue.put(('create_window', (viewer_id, title, width, height, viewer_obj)))
            return True
        else:
            print("错误: 应用线程未正确初始化")
            return False
    
    def register_window(self, viewer_id: str, window, title: str):
        """注册窗口"""
        with self._lock:
            # 关闭同名的旧窗口
            if viewer_id in self._windows:
                old_ref = self._windows[viewer_id]
                old_window = old_ref()
                if old_window is not None:
                    try:
                        old_window.close()
                    except:
                        pass
            
            self._windows[viewer_id] = weakref.ref(window)
            self._window_titles[viewer_id] = title
    
    def unregister_window(self, viewer_id: str):
        """注销窗口"""
        with self._lock:
            if viewer_id in self._windows:
                del self._windows[viewer_id]
            if viewer_id in self._window_titles:
                del self._window_titles[viewer_id]
    
    def close_all(self):
        """关闭所有窗口"""
        with self._lock:
            for viewer_id, window_ref in list(self._windows.items()):
                window = window_ref()
                if window is not None:
                    try:
                        window.close()
                    except:
                        pass
            self._windows.clear()
            self._window_titles.clear()


# 保持向后兼容
WindowManager = Open3DAppThread


class PointCloudViewer:
    """
    Point Cloud Viewer: Interactive visualization using Open3D GUI.
    
    Features:
        - View mode switching (default/reflectivity/height)
        - Z=0 ground grid display
        - Point picking to view XYZ coordinates
        - Info panel with statistics
        - Selected point highlighting (enlarged + different color)
    """

    def __init__(self):
        self._pcd = None
        self._points = None
        self._reflectivity = None
        self._ground_pcd = None
        self._roi_pcd = None
        self._obstacle_pcd = None
        self._x_min = float("inf")
        self._stop_distance = 5.0
        self._slow_distance = 15.0
        # Color backup
        self._original_colors = None
        # Application instance tracking
        self._app_instance = None
        self._window = None
        # Window manager (使用单线程应用管理器)
        self._window_manager = Open3DAppThread.instance()
        self._viewer_id = None
        # Memory management
        self._max_points_for_visualization = 500000  # 超过此数量将下采样
        self._downsampled = False
        # Callback for notifying main window about window state changes
        self._on_window_opened_callback = None
        self._on_window_closed_callback = None

    def set_pcd(self, pcd, reflectivity: Optional[np.ndarray] = None):
        """Set point cloud (Open3D or compatible object)."""
        import open3d as o3d
        self._pcd = o3d.geometry.PointCloud(pcd) if not isinstance(pcd, o3d.geometry.PointCloud) else pcd
        self._points = np.asarray(self._pcd.points)
        self._reflectivity = reflectivity
        if reflectivity is None and self._pcd.has_colors():
            self._reflectivity = (np.asarray(self._pcd.colors)[:, 0] * 255).astype(np.uint8)
        
        # Memory management: downsample if too many points
        self._downsampled = False
        original_point_count = len(self._points)
        if original_point_count > self._max_points_for_visualization:
            self._downsampled = True
            # Use voxel downsampling for better performance
            # Calculate voxel size based on point cloud extent
            bounds = self._pcd.get_axis_aligned_bounding_box()
            extent = bounds.get_extent()
            max_extent = max(extent)
            # Target: reduce to max_points_for_visualization
            # Estimate voxel size to achieve target point count
            voxel_size = max_extent / np.power(self._max_points_for_visualization, 1.0/3.0) * 1.2
            self._pcd = self._pcd.voxel_down_sample(voxel_size)
            self._points = np.asarray(self._pcd.points)
            # Note: Voxel downsampling doesn't preserve point-to-point mapping
            # For reflectivity, we'll clear it and let the user know
            # This is acceptable for visualization purposes
            if self._reflectivity is not None and len(self._reflectivity) == original_point_count:
                # Clear reflectivity as we can't accurately map it after downsampling
                # User can still use height mode for visualization
                self._reflectivity = None
                print(f"注意: 点云已下采样 ({original_point_count} -> {len(self._points)} 点)，反射率数据已清除")

    def set_ground_pcd(self, ground_pcd):
        """Set ground point cloud."""
        self._ground_pcd = ground_pcd

    def set_detection_result(self, roi_pcd, obstacle_pcd, x_min: float,
                            stop_distance: float = 5.0, slow_distance: float = 15.0,
                            reflectivity=None):
        """Set detection result (ROI + obstacles)."""
        import open3d as o3d
        self._roi_pcd = o3d.geometry.PointCloud(roi_pcd)
        self._obstacle_pcd = o3d.geometry.PointCloud(obstacle_pcd)
        self._x_min = x_min
        self._stop_distance = stop_distance
        self._slow_distance = slow_distance
        self._pcd = self._roi_pcd
        self._points = np.asarray(roi_pcd.points)
        self._reflectivity = reflectivity
        self._ground_pcd = None

    def set_window_callbacks(self, on_opened=None, on_closed=None):
        """设置窗口打开/关闭的回调函数，用于通知主窗体"""
        self._on_window_opened_callback = on_opened
        self._on_window_closed_callback = on_closed
    
    def visualize(self, title: str = "Point Cloud Viewer"):
        """Display point cloud using Open3D GUI in a dedicated application thread."""
        print(f"[PointCloudViewer.visualize] 开始创建窗口，title={title}")
        if self._pcd is None:
            print("[PointCloudViewer.visualize] 错误: 没有点云数据")
            return
        
         # 检查是否已有预览窗口打开（检查所有窗口，包括原图和标定结果）
        app_manager = Open3DAppThread.instance()
        with app_manager._lock:
            active_windows = []
            # 清理已失效的weakref引用
            for viewer_id, window_ref in list(app_manager._windows.items()):
                window = window_ref()
                if window is not None:
                    active_windows.append(viewer_id)
                    print(f"[PointCloudViewer.visualize] 发现活动窗口: {viewer_id}")
                else:
                    # 清理失效的引用
                    if viewer_id in app_manager._windows:
                        del app_manager._windows[viewer_id]
                    if viewer_id in app_manager._window_titles:
                        del app_manager._window_titles[viewer_id]
            
            if len(active_windows) > 0:
                print(f"[PointCloudViewer.visualize] 已有 {len(active_windows)} 个窗口打开，阻止创建新窗口")
                # 已有窗口打开，提示用户
                # 尝试使用Qt消息框（如果可用）
                try:
                    from PyQt5.QtWidgets import QMessageBox, QApplication
                    app = QApplication.instance()
                    if app is not None:
                        QMessageBox.information(
                            None,
                            "预览窗口已打开",
                            "当前已有预览窗口正在运行。\n请先关闭现有预览窗口后再打开新的预览。"
                        )
                    else:
                        raise ImportError("No QApplication instance")
                except:
                    # 如果Qt不可用，尝试使用tkinter
                    try:
                        import tkinter.messagebox as msgbox
                        msgbox.showinfo(
                            "预览窗口已打开",
                            "当前已有预览窗口正在运行。\n请先关闭现有预览窗口后再打开新的预览。"
                        )
                    except:
                        # 如果都不可用，使用print
                        print("提示: 当前已有预览窗口正在运行，请先关闭现有预览窗口后再打开新的预览。")
                return
        
        # Generate unique viewer ID
        import time
        self._viewer_id = f"viewer_{id(self)}_{int(time.time() * 1000)}"
        print(f"[PointCloudViewer.visualize] 生成viewer_id: {self._viewer_id}")
        
        # Close previous window if exists
        if self._window is not None:
            print(f"[PointCloudViewer.visualize] 关闭旧窗口")
            try:
                self._window.close()
            except:
                pass
            self._window = None
            # Unregister old window
            if self._viewer_id:
                self._window_manager.unregister_window(self._viewer_id)
        
        # Clear app instance
        self._app_instance = None
        
        # 根据搜索结果，使用单线程应用管理器创建窗口
        # 所有窗口都在同一个应用线程中创建，避免 Filament 引擎的线程问题
        print(f"[PointCloudViewer.visualize] 调用 create_window_in_app_thread")
        success = app_manager.create_window_in_app_thread(
            self._viewer_id,
            title,
            1400,
            900,
            self
        )
        
        print(f"[PointCloudViewer.visualize] create_window_in_app_thread 返回: {success}")
        if not success:
            # 窗口创建失败（可能已有窗口打开）
            print("[PointCloudViewer.visualize] 窗口创建失败")
            return
        
        print(f"[PointCloudViewer.visualize] 窗口创建请求已提交，等待窗口实际创建...")

    def _create_ground_grid(self, size=50, spacing=5):
        """Create Z=0 ground grid."""
        import open3d as o3d
        
        lines = []
        points = []
        
        # Generate grid lines
        n = int(size / spacing)
        for i in range(-n, n + 1):
            # X direction lines
            points.append([i * spacing, -size, 0])
            points.append([i * spacing, size, 0])
            lines.append([len(points) - 2, len(points) - 1])
            
            # Y direction lines
            points.append([-size, i * spacing, 0])
            points.append([size, i * spacing, 0])
            lines.append([len(points) - 2, len(points) - 1])
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        
        # Gray grid
        colors = [[0.4, 0.4, 0.4] for _ in range(len(lines))]
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set

    def _create_axes(self, size=3):
        """Create XYZ coordinate axes."""
        import open3d as o3d
        
        points = [
            [0, 0, 0], [size, 0, 0],  # X axis
            [0, 0, 0], [0, size, 0],  # Y axis
            [0, 0, 0], [0, 0, size],  # Z axis
        ]
        lines = [[0, 1], [2, 3], [4, 5]]
        colors = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]  # R, G, B
        
        line_set = o3d.geometry.LineSet()
        line_set.points = o3d.utility.Vector3dVector(points)
        line_set.lines = o3d.utility.Vector2iVector(lines)
        line_set.colors = o3d.utility.Vector3dVector(colors)
        
        return line_set

    def _create_highlight_sphere(self, center, radius=0.15):
        """Create a sphere to highlight the selected point."""
        import open3d as o3d
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        sphere.translate(center)
        sphere.paint_uniform_color([1.0, 1.0, 0.0])  # Yellow highlight
        return sphere

    def _jet_colormap(self, values):
        """Jet colormap implementation."""
        colors = np.zeros((len(values), 3))
        for i, v in enumerate(values):
            if v < 0.25:
                colors[i] = [0, 4*v, 1]
            elif v < 0.5:
                colors[i] = [0, 1, 1 - 4*(v-0.25)]
            elif v < 0.75:
                colors[i] = [4*(v-0.5), 1, 0]
            else:
                colors[i] = [1, 1 - 4*(v-0.75), 0]
        return colors

    def _apply_color_mode(self, pcd, mode):
        """Apply color mode to point cloud."""
        import open3d as o3d
        points = np.asarray(pcd.points)
        n_points = len(points)
        
        if mode == 0:  # Default color
            if self._original_colors is not None and len(self._original_colors) == n_points:
                pcd.colors = o3d.utility.Vector3dVector(self._original_colors)
            else:
                colors = np.zeros((n_points, 3))
                colors[:, 2] = 0.7
                colors[:, 1] = 0.3
                pcd.colors = o3d.utility.Vector3dVector(colors)
                
        elif mode == 1:  # Reflectivity mode
            if self._reflectivity is not None and len(self._reflectivity) == n_points:
                ref = self._reflectivity.astype(np.float64)
                ref_norm = (ref - ref.min()) / (ref.max() - ref.min() + 1e-6)
                colors = self._jet_colormap(ref_norm)
                pcd.colors = o3d.utility.Vector3dVector(colors)
            else:
                self._apply_color_mode(pcd, 0)
                
        elif mode == 2:  # Height (Z) mode
            z = points[:, 2]
            z_norm = (z - z.min()) / (z.max() - z.min() + 1e-6)
            colors = self._jet_colormap(z_norm)
            pcd.colors = o3d.utility.Vector3dVector(colors)
        
        elif mode == 3:  # X mode
            x = points[:, 0]
            x_norm = (x - x.min()) / (x.max() - x.min() + 1e-6)
            colors = self._jet_colormap(x_norm)
            pcd.colors = o3d.utility.Vector3dVector(colors)
        
        elif mode == 4:  # Y mode
            y = points[:, 1]
            y_norm = (y - y.min()) / (y.max() - y.min() + 1e-6)
            colors = self._jet_colormap(y_norm)
            pcd.colors = o3d.utility.Vector3dVector(colors)

    def _setup_window_in_app_thread(self, window):
        """在应用线程中设置窗口内容（此方法在应用线程中执行）"""
        import open3d as o3d
        import open3d.visualization.gui as gui
        import open3d.visualization.rendering as rendering
        
        # 窗口已在应用线程中创建，这里只需要设置内容
        # 所有 GUI 操作都在应用线程中，避免 Filament 引擎的线程问题
        
        # Create 3D scene
        scene = gui.SceneWidget()
        scene.scene = rendering.Open3DScene(window.renderer)
        scene.scene.set_background([0.1, 0.1, 0.15, 1.0])
        
        # ============ Create Top-Left Banner for Selected Point Info ============
        # 左上角显示选中点信息的banner，初始隐藏
        banner_panel = gui.Vert(0, gui.Margins(12, 12, 12, 12))
        banner_panel.background_color = gui.Color(0.2, 0.2, 0.25, 0.9)  # 半透明深色背景
        banner_panel.visible = False  # 初始隐藏
        
        # 只显示数值，不显示中文
        banner_x = gui.Label("X: --")
        banner_x.text_color = gui.Color(1.0, 1.0, 1.0)  # 白色
        banner_panel.add_child(banner_x)
        
        banner_y = gui.Label("Y: --")
        banner_y.text_color = gui.Color(1.0, 1.0, 1.0)  # 白色
        banner_panel.add_child(banner_y)
        
        banner_z = gui.Label("Z: --")
        banner_z.text_color = gui.Color(1.0, 1.0, 1.0)  # 白色
        banner_panel.add_child(banner_z)
        
        banner_ref = gui.Label("R: --")
        banner_ref.text_color = gui.Color(1.0, 1.0, 1.0)  # 白色
        banner_panel.add_child(banner_ref)
        
        # Prepare point cloud
        pcd = o3d.geometry.PointCloud(self._pcd)
        if pcd.has_colors():
            self._original_colors = np.asarray(pcd.colors).copy()
        # 初始使用 Z（高度）模式，而不是默认的灰色
        self._apply_color_mode(pcd, 2)
        
        # Calculate highlight sphere radius based on point cloud extent
        # Use 2x the estimated point size (based on bounding box) for a more subtle highlight
        bbox = pcd.get_axis_aligned_bounding_box()
        bbox_extent = bbox.get_extent()
        min_extent = np.min(bbox_extent)
        # Estimate point spacing as a fraction of the minimum extent
        # For typical point clouds, use ~1/1000 of min extent as point spacing
        estimated_point_spacing = min_extent / 1000.0
        # Highlight radius = 2x point size (in spatial units) - reduced for subtler highlighting
        highlight_radius = estimated_point_spacing * 2.0
        # Clamp to reasonable range (0.005 to 0.2 meters) - reduced upper limit
        highlight_radius = max(0.005, min(0.2, highlight_radius))
        
        # Point cloud material
        mat = rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.point_size = 3.0
        
        # Line material
        line_mat = rendering.MaterialRecord()
        line_mat.shader = "unlitLine"
        line_mat.line_width = 1.0
        
        # Add geometry
        scene.scene.add_geometry("point_cloud", pcd, mat)
        
        # Add ground grid
        grid = self._create_ground_grid()
        scene.scene.add_geometry("grid", grid, line_mat)
        
        # Add coordinate axes
        axes = self._create_axes()
        axes_mat = rendering.MaterialRecord()
        axes_mat.shader = "unlitLine"
        axes_mat.line_width = 3.0
        scene.scene.add_geometry("axes", axes, axes_mat)
        
        # Add ground point cloud (if available)
        ground_mat = rendering.MaterialRecord()
        ground_mat.shader = "defaultUnlit"
        ground_mat.point_size = 3.0
        if self._ground_pcd is not None:
            ground = o3d.geometry.PointCloud(self._ground_pcd)
            ground.paint_uniform_color([0.2, 0.8, 0.2])
            scene.scene.add_geometry("ground_pcd", ground, ground_mat)
        
        # Add obstacle point cloud (if available)
        obs_mat = rendering.MaterialRecord()
        obs_mat.shader = "defaultUnlit"
        obs_mat.point_size = 4.0
        if self._obstacle_pcd is not None:
            obstacle = o3d.geometry.PointCloud(self._obstacle_pcd)
            obstacle.paint_uniform_color([1.0, 0.2, 0.2])
            scene.scene.add_geometry("obstacle_pcd", obstacle, obs_mat)
        
        # Highlight sphere material
        highlight_mat = rendering.MaterialRecord()
        highlight_mat.shader = "defaultLit"
        highlight_mat.base_color = [1.0, 1.0, 0.0, 1.0]  # Yellow
        
        # Setup camera
        bounds = pcd.get_axis_aligned_bounding_box()
        scene.setup_camera(60, bounds, bounds.get_center())
        
        # ============ Create Control Panel with Scrollable Area ============
        # Use a scrollable panel to prevent buttons from going outside
        scroll_panel = gui.ScrollableVert(5, gui.Margins(10, 10, 10, 10))
        scroll_panel.preferred_width = 300  # UI面板宽度
        
        # === Statistics ===
        stats_label = gui.Label("[Statistics]")
        stats_label.text_color = gui.Color(0.5, 0.8, 1.0)
        scroll_panel.add_child(stats_label)
        
        points_arr = np.asarray(pcd.points)
        point_count_text = f"  Points: {len(points_arr):,}"
        if self._downsampled:
            point_count_text += " (下采样)"
        scroll_panel.add_child(gui.Label(point_count_text))
        scroll_panel.add_child(gui.Label(f"  X: [{points_arr[:,0].min():.2f}, {points_arr[:,0].max():.2f}]"))
        scroll_panel.add_child(gui.Label(f"  Y: [{points_arr[:,1].min():.2f}, {points_arr[:,1].max():.2f}]"))
        scroll_panel.add_child(gui.Label(f"  Z: [{points_arr[:,2].min():.2f}, {points_arr[:,2].max():.2f}]"))
        
        if self._reflectivity is not None:
            scroll_panel.add_child(gui.Label(f"  Reflectivity: [{self._reflectivity.min()}, {self._reflectivity.max()}]"))
        
        scroll_panel.add_child(gui.Label(""))
        
        # === View Mode ===
        mode_label = gui.Label("[View Mode]")
        mode_label.text_color = gui.Color(0.5, 0.8, 1.0)
        scroll_panel.add_child(mode_label)
        
        color_mode = [2]  # 初始使用 Z（高度）模式
        
        def on_reflectivity_mode():
            if self._reflectivity is None:
                mode_status.text = "Mode: Reflectivity N/A"
                return
            color_mode[0] = 1
            self._apply_color_mode(pcd, 1)
            scene.scene.remove_geometry("point_cloud")
            scene.scene.add_geometry("point_cloud", pcd, mat)
            mode_status.text = "Mode: Reflectivity"
        
        def on_height_mode():
            color_mode[0] = 2
            self._apply_color_mode(pcd, 2)
            scene.scene.remove_geometry("point_cloud")
            scene.scene.add_geometry("point_cloud", pcd, mat)
            mode_status.text = "Mode: Height(Z)"
        
        def on_x_mode():
            color_mode[0] = 3
            self._apply_color_mode(pcd, 3)
            scene.scene.remove_geometry("point_cloud")
            scene.scene.add_geometry("point_cloud", pcd, mat)
            mode_status.text = "Mode: X"
        
        def on_y_mode():
            color_mode[0] = 4
            self._apply_color_mode(pcd, 4)
            scene.scene.remove_geometry("point_cloud")
            scene.scene.add_geometry("point_cloud", pcd, mat)
            mode_status.text = "Mode: Y"
        
        # Buttons with shortcuts displayed - 竖直排列
        btn_reflectivity = gui.Button("Reflectivity (1)")
        btn_reflectivity.set_on_clicked(on_reflectivity_mode)
        
        btn_height = gui.Button("Height(Z) (2)")
        btn_height.set_on_clicked(on_height_mode)
        
        btn_x = gui.Button("X (3)")
        btn_x.set_on_clicked(on_x_mode)
        
        btn_y = gui.Button("Y (4)")
        btn_y.set_on_clicked(on_y_mode)
        
        # 竖直排列按钮
        scroll_panel.add_child(btn_reflectivity)
        scroll_panel.add_child(btn_height)
        scroll_panel.add_child(btn_x)
        scroll_panel.add_child(btn_y)
        
        mode_status = gui.Label("Mode: Height(Z)")
        scroll_panel.add_child(mode_status)
        
        scroll_panel.add_child(gui.Label(""))
        
        # === Display Control ===
        display_label = gui.Label("[Display]")
        display_label.text_color = gui.Color(0.5, 0.8, 1.0)
        scroll_panel.add_child(display_label)
        
        show_grid = [True]
        show_ground = [True]
        show_obstacle = [True]
        
        def on_toggle_grid(checked):
            show_grid[0] = checked
            if checked:
                scene.scene.add_geometry("grid", grid, line_mat)
            else:
                scene.scene.remove_geometry("grid")
        
        def on_toggle_ground(checked):
            if self._ground_pcd is None:
                return
            show_ground[0] = checked
            if checked:
                ground = o3d.geometry.PointCloud(self._ground_pcd)
                ground.paint_uniform_color([0.2, 0.8, 0.2])
                scene.scene.add_geometry("ground_pcd", ground, ground_mat)
            else:
                scene.scene.remove_geometry("ground_pcd")
        
        def on_toggle_obstacle(checked):
            if self._obstacle_pcd is None:
                return
            show_obstacle[0] = checked
            if checked:
                obstacle = o3d.geometry.PointCloud(self._obstacle_pcd)
                obstacle.paint_uniform_color([1.0, 0.2, 0.2])
                scene.scene.add_geometry("obstacle_pcd", obstacle, obs_mat)
            else:
                scene.scene.remove_geometry("obstacle_pcd")
        
        grid_cb = gui.Checkbox("Show Grid (Z=0)")
        grid_cb.checked = True
        grid_cb.set_on_checked(on_toggle_grid)
        scroll_panel.add_child(grid_cb)
        
        if self._ground_pcd is not None:
            ground_cb = gui.Checkbox("Show Ground (Green)")
            ground_cb.checked = True
            ground_cb.set_on_checked(on_toggle_ground)
            scroll_panel.add_child(ground_cb)
        
        if self._obstacle_pcd is not None:
            obstacle_cb = gui.Checkbox("Show Obstacles (Red)")
            obstacle_cb.checked = True
            obstacle_cb.set_on_checked(on_toggle_obstacle)
            scroll_panel.add_child(obstacle_cb)
        
        scroll_panel.add_child(gui.Label(""))
        
        # === Point Size Control ===
        size_label = gui.Label("[Point Size]")
        size_label.text_color = gui.Color(0.5, 0.8, 1.0)
        scroll_panel.add_child(size_label)
        
        def on_point_size_changed(value):
            mat.point_size = value
            scene.scene.modify_geometry_material("point_cloud", mat)
        
        size_slider = gui.Slider(gui.Slider.DOUBLE)
        size_slider.set_limits(1.0, 10.0)
        size_slider.double_value = 3.0
        size_slider.set_on_value_changed(on_point_size_changed)
        scroll_panel.add_child(size_slider)
        
        scroll_panel.add_child(gui.Label(""))
        
        # Current highlight sphere reference
        current_highlight = [None]
        
        # Point selection callback - improved version
        def on_mouse(event):
            if event.type == gui.MouseEvent.Type.BUTTON_DOWN:
                if event.is_modifier_down(gui.KeyModifier.CTRL):
                    # Store event coordinates
                    click_x = event.x
                    click_y = event.y
                    
                    # Use pick_points for more accurate point selection
                    def pick_callback(depth_image):
                        try:
                            # Convert event coordinates to scene widget coordinates
                            scene_x = click_x - scene.frame.x
                            scene_y = click_y - scene.frame.y
                            
                            # Get image dimensions - Open3D Image uses width/height, not columns/rows
                            depth_array = np.asarray(depth_image)
                            img_height, img_width = depth_array.shape[:2]
                            
                            # Check bounds
                            if 0 <= scene_x < img_width and 0 <= scene_y < img_height:
                                points_arr = np.asarray(pcd.points)
                                camera = scene.scene.camera
                                
                                # Screen-space snapping: search for valid depth within 5 pixels
                                # This allows clicking near points even if not exactly on them
                                search_radius = 5
                                best_depth = None
                                best_dist2 = None
                                best_px = None
                                best_py = None
                                
                                # Search in a 5-pixel radius for valid depth values
                                for dy in range(-search_radius, search_radius + 1):
                                    py = int(scene_y) + dy
                                    if py < 0 or py >= img_height:
                                        continue
                                    for dx in range(-search_radius, search_radius + 1):
                                        px = int(scene_x) + dx
                                        if px < 0 or px >= img_width:
                                            continue
                                        
                                        depth = float(depth_array[py, px])
                                        # Valid depth: must be finite and > 0 (Open3D depth is in meters)
                                        if np.isfinite(depth) and depth > 0.0:
                                            dist2 = dx * dx + dy * dy
                                            if best_depth is None or (best_dist2 is not None and dist2 < best_dist2):
                                                best_depth = depth
                                                best_dist2 = dist2
                                                best_px = px
                                                best_py = py
                                
                                if best_depth is not None and best_px is not None and best_py is not None and best_dist2 is not None:
                                    # Found valid depth within 5 pixels, use it for point selection
                                    print(f"[pick_callback] 找到有效深度: {best_depth:.3f}m, 距离: {np.sqrt(best_dist2):.1f}px")
                                    world_pt = camera.unproject(
                                        float(best_px), float(best_py), best_depth,
                                        scene.frame.width, scene.frame.height
                                    )
                                    
                                    # Find nearest point in point cloud
                                    try:
                                        from scipy.spatial import cKDTree
                                        tree = cKDTree(points_arr)
                                        dist, nearest_idx = tree.query(world_pt, k=1)
                                        nearest_idx = int(nearest_idx)
                                    except ImportError:
                                        distances = np.linalg.norm(points_arr - world_pt, axis=1)
                                        nearest_idx = int(np.argmin(distances))
                                    
                                    nearest_pt = points_arr[nearest_idx]
                                    print(f"[pick_callback] 选中点索引: {nearest_idx}, 坐标: {nearest_pt}")
                                else:
                                    # No valid depth found in 5-pixel radius - clear selection
                                    print(f"[pick_callback] 5像素范围内未找到有效深度，清除选择")
                                    def clear_selection():
                                        banner_x.text = "X: --"
                                        banner_y.text = "Y: --"
                                        banner_z.text = "Z: --"
                                        banner_ref.text = "R: --"
                                        banner_panel.visible = False
                                        if current_highlight[0] is not None:
                                            try:
                                                scene.scene.remove_geometry("highlight_sphere")
                                            except:
                                                pass
                                            current_highlight[0] = None
                                    
                                    gui.Application.instance.post_to_main_thread(window, clear_selection)
                                    return  # Early return for no valid depth
                                
                                # Update display and highlight
                                def update_ui():
                                    # Update banner (only values, no Chinese)
                                    banner_x.text = f"X: {nearest_pt[0]:.3f}"
                                    banner_y.text = f"Y: {nearest_pt[1]:.3f}"
                                    banner_z.text = f"Z: {nearest_pt[2]:.3f}"
                                    if self._reflectivity is not None and nearest_idx < len(self._reflectivity):
                                        banner_ref.text = f"R: {self._reflectivity[nearest_idx]}"
                                    else:
                                        banner_ref.text = "R: --"
                                    banner_panel.visible = True  # 显示banner
                                    
                                    # Remove previous highlight
                                    if current_highlight[0] is not None:
                                        try:
                                            scene.scene.remove_geometry("highlight_sphere")
                                        except:
                                            pass
                                    
                                    # Add new highlight sphere with dynamic radius
                                    sphere = self._create_highlight_sphere(nearest_pt, radius=highlight_radius)
                                    scene.scene.add_geometry("highlight_sphere", sphere, highlight_mat)
                                    current_highlight[0] = sphere
                                
                                gui.Application.instance.post_to_main_thread(window, update_ui)
                            else:
                                # Out of bounds - clear selection
                                def clear_selection():
                                    banner_x.text = "X: --"
                                    banner_y.text = "Y: --"
                                    banner_z.text = "Z: --"
                                    banner_ref.text = "R: --"
                                    banner_panel.visible = False
                                    if current_highlight[0] is not None:
                                        try:
                                            scene.scene.remove_geometry("highlight_sphere")
                                        except:
                                            pass
                                        current_highlight[0] = None
                                
                                gui.Application.instance.post_to_main_thread(window, clear_selection)
                        except Exception as e:
                            print(f"Point selection error: {e}")
                            import traceback
                            traceback.print_exc()
                    
                    # Request depth image for picking
                    scene.scene.scene.render_to_depth_image(pick_callback)
                    return True  # HANDLED
            return False  # IGNORED
        
        scene.set_on_mouse(on_mouse)
        
        scroll_panel.add_child(gui.Label(""))
        
        # === Camera Presets ===
        camera_label = gui.Label("[Camera Presets]")
        camera_label.text_color = gui.Color(0.5, 0.8, 1.0)
        scroll_panel.add_child(camera_label)
        
        def set_camera_preset(preset_name):
            """设置相机预设视角"""
            bounds = pcd.get_axis_aligned_bounding_box()
            center = bounds.get_center()
            extent = bounds.get_extent()
            max_extent = max(extent)
            
            # 计算合适的相机距离
            distance = max_extent * 2.5
            
            if preset_name == "Top":
                # 俯视图：从上方看
                eye = [center[0], center[1], center[2] + distance]
                target = center
                up = [0, 1, 0]
            elif preset_name == "Front":
                # 前视图：从前方看
                eye = [center[0] + distance, center[1], center[2]]
                target = center
                up = [0, 0, 1]
            elif preset_name == "Side":
                # 侧视图：从侧面看
                eye = [center[0], center[1] + distance, center[2]]
                target = center
                up = [0, 0, 1]
            elif preset_name == "Iso":
                # 等轴测图：45度视角
                eye = [center[0] + distance * 0.7, center[1] + distance * 0.7, center[2] + distance * 0.7]
                target = center
                up = [0, 0, 1]
            elif preset_name == "Reset":
                # 重置到默认视角
                scene.setup_camera(60, bounds, center)
                return
            
            # 设置相机
            scene.scene.camera.look_at(target, eye, up)
            scene.force_redraw()
        
        camera_presets = [
            ("Top (T)", "Top"),
            ("Front (F)", "Front"),
            ("Side (S)", "Side"),
            ("Iso (I)", "Iso"),
            ("Reset (R)", "Reset")
        ]
        
        camera_row1 = gui.Horiz(5)
        for label, preset in camera_presets[:3]:
            btn = gui.Button(label.split()[0])
            btn.set_on_clicked(lambda p=preset: set_camera_preset(p))
            camera_row1.add_child(btn)
        scroll_panel.add_child(camera_row1)
        
        camera_row2 = gui.Horiz(5)
        for label, preset in camera_presets[3:]:
            btn = gui.Button(label.split()[0])
            btn.set_on_clicked(lambda p=preset: set_camera_preset(p))
            camera_row2.add_child(btn)
        scroll_panel.add_child(camera_row2)
        
        # Add keyboard shortcuts for camera presets
        def on_key_with_camera(event):
            try:
                if event.type == gui.KeyEvent.Type.DOWN:
                    if event.key == gui.KeyName.ONE:
                        on_reflectivity_mode()
                        return True  # HANDLED
                    elif event.key == gui.KeyName.TWO:
                        on_height_mode()
                        return True  # HANDLED
                    elif event.key == gui.KeyName.THREE:
                        on_x_mode()
                        return True  # HANDLED
                    elif event.key == gui.KeyName.FOUR:
                        on_y_mode()
                        return True  # HANDLED
                    elif event.key == gui.KeyName.T:
                        set_camera_preset("Top")
                        return True  # HANDLED
                    elif event.key == gui.KeyName.F:
                        set_camera_preset("Front")
                        return True  # HANDLED
                    elif event.key == gui.KeyName.S:
                        set_camera_preset("Side")
                        return True  # HANDLED
                    elif event.key == gui.KeyName.I:
                        set_camera_preset("Iso")
                        return True  # HANDLED
                    elif event.key == gui.KeyName.R:
                        set_camera_preset("Reset")
                        return True  # HANDLED
                return False  # IGNORED
            except Exception as e:
                print(f"Keyboard event error: {e}")
                return False
        
        # Update keyboard handler
        window.set_on_key(on_key_with_camera)
        
        scroll_panel.add_child(gui.Label(""))
        
        # === Keyboard Shortcuts ===
        help_label = gui.Label("[Controls]")
        help_label.text_color = gui.Color(0.5, 0.8, 1.0)
        scroll_panel.add_child(help_label)
        scroll_panel.add_child(gui.Label("  Left drag: Rotate"))
        scroll_panel.add_child(gui.Label("  Right drag: Pan"))
        scroll_panel.add_child(gui.Label("  Scroll: Zoom"))
        scroll_panel.add_child(gui.Label("  Ctrl+Click: Select"))
        scroll_panel.add_child(gui.Label("  1/2/3/4: View modes"))
        scroll_panel.add_child(gui.Label("  T/F/S/I/R: Camera"))
        
        # ============ Layout ============
        window.add_child(scene)
        window.add_child(scroll_panel)
        window.add_child(banner_panel)  # 添加banner到窗口
        
        def on_layout(ctx):
            r = window.content_rect
            # 确保面板宽度不超过窗口宽度，并留出最小空间给场景
            panel_width = min(scroll_panel.preferred_width, max(200, r.width * 0.25))
            scene_width = max(400, r.width - panel_width)  # 场景最小宽度400
            scene.frame = gui.Rect(0, 0, scene_width, r.height)
            scroll_panel.frame = gui.Rect(scene_width, 0, panel_width, r.height)
            
            # Banner位置：左上角，固定大小（增大尺寸以显示完整信息）
            banner_width = 220
            banner_height = 120  # 增加高度以显示R
            banner_panel.frame = gui.Rect(10, 10, banner_width, banner_height)
        
        window.set_on_layout(on_layout)
        
        # Handle window close - cleanup function
        def on_window_close():
            """窗口关闭时的清理工作"""
            print(f"[PointCloudViewer.on_window_close] 窗口关闭回调被调用，viewer_id={self._viewer_id}")
            try:
                # Unregister from window manager
                if self._viewer_id:
                    self._window_manager.unregister_window(self._viewer_id)
                    print(f"[PointCloudViewer.on_window_close] 窗口已注销: {self._viewer_id}")
                # Clear window reference
                self._window = None
                # Clear app instance to allow re-initialization in next thread
                self._app_instance = None
                # Clear large data to free memory (optional, for very large point clouds)
                # We keep the data in case user wants to reopen
                
                # 通知主窗体窗口已关闭
                if self._on_window_closed_callback is not None:
                    print(f"[PointCloudViewer.on_window_close] 调用 on_window_closed_callback")
                    try:
                        from PyQt5.QtWidgets import QApplication
                        app = QApplication.instance()
                        if app is not None:
                            self._on_window_closed_callback()
                            print(f"[PointCloudViewer.on_window_close] on_window_closed_callback 调用成功")
                        else:
                            print(f"[PointCloudViewer.on_window_close] 警告: 没有 QApplication 实例，无法通知主窗体")
                    except Exception as e:
                        print(f"[PointCloudViewer.on_window_close] 调用 on_window_closed_callback 失败: {e}")
                        import traceback
                        traceback.print_exc()
            except Exception as e:
                print(f"[PointCloudViewer.on_window_close] 错误: {e}")
                import traceback
                traceback.print_exc()
            return True  # Allow window to close
        
        # Register window close callback
        window.set_on_close(on_window_close)
        
        # Store cleanup function
        self._cleanup_func = on_window_close
        
        # 注意：app.run() 由应用线程管理器调用，这里不需要调用
        # 窗口关闭时会自动触发清理
