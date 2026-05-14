"""
大车防撞视觉标定工具 - 主程序
提供图形化界面用于标定像素坐标到实际距离的映射关系
通过二次多项式拟合计算参数 a, b, c
公式: dist = a * px^2 + b * px + c
"""
import sys
import os

# 添加 config_tools 到路径（供 common.theme 等）
config_tools_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if config_tools_dir not in sys.path:
    sys.path.insert(0, config_tools_dir)

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk

# 使用默认样式，不再使用自定义主题


class CalibrationPoint:
    """标定点数据"""
    def __init__(self, px_x: int, px_y: int, distance: float):
        self.px_x = px_x  # 像素坐标 x 值（用于显示）
        self.px_y = px_y  # 像素坐标 y 值（用于计算）
        self.distance = distance  # 实际距离（米）


class ImageViewer:
    """图像查看器，支持选点"""
    
    def __init__(self, parent, on_point_click_callback):
        self.parent = parent
        self.on_point_click_callback = on_point_click_callback
        self.original_image = None
        self.display_image = None
        self.photo = None
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.dragging = False
        self.drag_moved = False
        self.start_x = 0
        self.start_y = 0
        self.calibration_points = []  # 存储所有标定点
        self.result_panel = None  # 结果面板引用（用于获取畸变校正配置）
        
        # 测试模式相关
        self.test_mode = False  # 是否处于测试模式
        self.test_mode_callback = None  # 测试模式点击回调
        self.test_distance_callback = None  # 实时距离显示回调
        self.calc_distance_func = None  # 计算距离的函数
        
        # 创建框架
        self.frame = ttk.Frame(parent)
        self.frame.pack(fill=tk.BOTH, expand=True)
        
        # 工具栏
        toolbar = ttk.Frame(self.frame)
        toolbar.pack(fill=tk.X, pady=2)
        
        ttk.Button(toolbar, text="上传图片", command=self.upload_image).pack(side=tk.LEFT, padx=5)
        ttk.Button(toolbar, text="重置缩放", command=self.reset_zoom).pack(side=tk.LEFT, padx=5)
        ttk.Button(toolbar, text="清除图片", command=self.clear_image).pack(side=tk.LEFT, padx=5)
        
        # 坐标显示
        self.coord_label = ttk.Label(toolbar, text="坐标: (-, -)", font=('Consolas', 11, 'bold'), foreground='#e74c3c')
        self.coord_label.pack(side=tk.RIGHT, padx=10)
        
        # 提示标签
        self.hint_label = ttk.Label(toolbar, text="点击图片选择标定点（取红色横线上点的y值）", font=('Arial', 9), foreground='#3498db')
        self.hint_label.pack(side=tk.RIGHT, padx=10)
        
        # 画布
        self.canvas = tk.Canvas(self.frame, bg='#2c3e50', cursor='crosshair')
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # 占位符文本
        self.placeholder_text = self.canvas.create_text(
            0, 0, text="点击「上传图片」加载标定图像", fill='#95a5a6', font=('Arial', 14)
        )
        
        # 绑定事件
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Configure>", self.on_resize)
        self.canvas.bind("<Motion>", self.on_motion)
    
    def upload_image(self):
        """上传图片"""
        file_path = filedialog.askopenfilename(
            title="选择标定图像",
            filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")]
        )
        
        if not file_path:
            return
        
        try:
            # 使用支持中文路径的方式加载图像
            import numpy as np
            with open(file_path, 'rb') as f:
                image_data = np.frombuffer(f.read(), np.uint8)
                image = cv2.imdecode(image_data, cv2.IMREAD_COLOR)
            
            if image is None:
                messagebox.showerror("错误", "无法读取图像文件")
                return
            
            # 畸变校正（如果启用）
            if self.result_panel and self.result_panel.should_apply_distortion():
                camera_name = self.result_panel.get_selected_camera_name()
                config_manager = self.result_panel.get_config_manager()
                corrected = config_manager.undistort_image(image, camera_name)
                if corrected is not None:
                    image = corrected
                    
                    # FIXME: 临时功能 - 保存畸变后的图像到当前目录（用完会删除）
                    import datetime
                    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    save_path = os.path.join(os.path.dirname(file_path), f"undistorted_{timestamp}.jpg")
                    cv2.imwrite(save_path, corrected)
                    print(f"[FIXME] 已保存畸变校正后的图像: {save_path}")
            
            self.original_image = image
            self.display_image = image.copy()
            self.scale = 1.0
            self.offset_x = 0
            self.offset_y = 0
            self.calibration_points = []
            
            # 隐藏占位符
            self.canvas.itemconfig(self.placeholder_text, state='hidden')
            
            self.update_display()
            
        except Exception as e:
            messagebox.showerror("错误", f"加载图像失败: {str(e)}")
    
    def clear_image(self):
        """清除图像"""
        self.original_image = None
        self.display_image = None
        self.photo = None
        self.calibration_points = []
        self.canvas.delete("all")
        self.placeholder_text = self.canvas.create_text(
            self.canvas.winfo_width() // 2, self.canvas.winfo_height() // 2,
            text="点击「上传图片」加载标定图像", fill='#95a5a6', font=('Arial', 14)
        )
        self.coord_label.config(text="坐标: (-, -)")
    
    def on_resize(self, event):
        """窗口大小改变"""
        # 更新占位符位置
        self.canvas.coords(self.placeholder_text, event.width // 2, event.height // 2)
        if self.display_image is not None:
            self.update_display()
    
    def on_motion(self, event):
        """鼠标移动时显示实时坐标"""
        if self.original_image is None:
            return
        
        img_x, img_y = self._canvas_to_image_coords(event.x, event.y)
        if img_x is not None:
            self.coord_label.config(text=f"坐标: ({img_x}, {img_y})")
            
            # 测试模式下计算并显示距离
            if self.test_mode and self.calc_distance_func and self.test_distance_callback:
                distance = self.calc_distance_func(img_y)
                self.test_distance_callback(img_y, distance)
    
    def _canvas_to_image_coords(self, canvas_x, canvas_y):
        """将画布坐标转换为图像坐标"""
        if self.original_image is None:
            return None, None
        
        h, w = self.original_image.shape[:2]
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        center_x = canvas_w // 2 + self.offset_x
        center_y = canvas_h // 2 + self.offset_y
        
        rel_x = (canvas_x - center_x) / self.scale
        rel_y = (canvas_y - center_y) / self.scale
        
        img_x = int(w / 2 + rel_x)
        img_y = int(h / 2 + rel_y)
        
        if 0 <= img_x < w and 0 <= img_y < h:
            return img_x, img_y
        return None, None
    
    def _image_to_canvas_coords(self, img_x, img_y):
        """将图像坐标转换为画布坐标"""
        if self.original_image is None:
            return None, None
        
        h, w = self.original_image.shape[:2]
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        center_x = canvas_w // 2 + self.offset_x
        center_y = canvas_h // 2 + self.offset_y
        
        canvas_x = center_x + (img_x - w / 2) * self.scale
        canvas_y = center_y + (img_y - h / 2) * self.scale
        
        return canvas_x, canvas_y
    
    def update_display(self):
        """更新显示"""
        if self.original_image is None:
            return
        
        h, w = self.original_image.shape[:2]
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        if canvas_w <= 1 or canvas_h <= 1:
            return
        
        # 计算适合画布的初始缩放
        if self.scale == 1.0 and self.offset_x == 0 and self.offset_y == 0:
            fit_scale = min(canvas_w / w, canvas_h / h) * 0.95
            self.scale = fit_scale
        
        # 计算显示尺寸
        display_w = int(w * self.scale)
        display_h = int(h * self.scale)
        
        # 缩放图像
        resized = cv2.resize(self.original_image, (display_w, display_h))
        
        # 转换为PIL图像
        if len(resized.shape) == 2:
            pil_image = Image.fromarray(resized, mode='L')
        else:
            pil_image = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        
        self.photo = ImageTk.PhotoImage(image=pil_image)
        
        # 更新画布
        self.canvas.delete("all")
        x = canvas_w // 2 + self.offset_x
        y = canvas_h // 2 + self.offset_y
        self.canvas.create_image(x, y, image=self.photo, anchor=tk.CENTER, tags="image")
        
        # 绘制所有标定点
        self._draw_calibration_points()
    
    def _draw_calibration_points(self):
        """绘制所有标定点"""
        for i, point in enumerate(self.calibration_points):
            # 使用标定点存储的 x 和 y 坐标
            img_x = point.px_x
            img_y = point.px_y
            
            canvas_x, canvas_y = self._image_to_canvas_coords(img_x, img_y)
            if canvas_x is None:
                continue
            
            canvas_w = self.canvas.winfo_width()
            
            # 绘制红色水平线（表示该 y 坐标）
            self.canvas.create_line(0, canvas_y, canvas_w, canvas_y, 
                                   fill='#e74c3c', width=1, dash=(4, 2), tags="calibration")
            
            # 绘制点标记
            r = 6
            self.canvas.create_oval(
                canvas_x - r, canvas_y - r, canvas_x + r, canvas_y + r,
                fill='#e74c3c', outline='white', width=2, tags="calibration"
            )
            
            # 绘制标注文字
            label_text = f"#{i+1}: y={point.px_y}, d={point.distance}m"
            self.canvas.create_text(
                canvas_x + 15, canvas_y - 10,
                text=label_text, fill='#f1c40f', font=('Consolas', 9, 'bold'),
                anchor=tk.SW, tags="calibration"
            )
    
    def add_calibration_point(self, px_x: int, px_y: int, distance: float):
        """添加标定点"""
        point = CalibrationPoint(px_x, px_y, distance)
        self.calibration_points.append(point)
        self.update_display()
    
    def set_test_mode(self, enabled: bool, calc_func=None, distance_callback=None, click_callback=None):
        """设置测试模式"""
        self.test_mode = enabled
        self.calc_distance_func = calc_func
        self.test_distance_callback = distance_callback
        self.test_mode_callback = click_callback
        
        # 更新光标样式
        if enabled:
            self.canvas.config(cursor='target')
            self.hint_label.config(text="[测试模式] 移动鼠标查看距离，点击选择测试点", foreground='#e74c3c')
        else:
            self.canvas.config(cursor='crosshair')
            self.hint_label.config(text="点击图片选择标定点（取红色横线上点的y值）", foreground='#3498db')
    
    def remove_last_point(self):
        """移除最后一个标定点"""
        if self.calibration_points:
            self.calibration_points.pop()
            self.update_display()
    
    def clear_points(self):
        """清除所有标定点"""
        self.calibration_points = []
        self.update_display()
    
    def reset_zoom(self):
        """重置缩放"""
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.update_display()
    
    def on_press(self, event):
        """按下"""
        self.start_x = event.x
        self.start_y = event.y
        self.dragging = True
        self.drag_moved = False
    
    def on_drag(self, event):
        """拖拽"""
        if not self.dragging:
            return
        dx = event.x - self.start_x
        dy = event.y - self.start_y
        
        if abs(dx) > 3 or abs(dy) > 3:
            self.drag_moved = True
        
        self.offset_x += dx
        self.offset_y += dy
        self.start_x = event.x
        self.start_y = event.y
        self.update_display()
    
    def on_release(self, event):
        """释放鼠标"""
        self.dragging = False
        
        if not self.drag_moved and self.original_image is not None:
            self._select_point(event)
    
    def _select_point(self, event):
        """选择点"""
        img_x, img_y = self._canvas_to_image_coords(event.x, event.y)
        if img_x is not None:
            # 测试模式下调用测试回调
            if self.test_mode and self.test_mode_callback:
                self.test_mode_callback(img_x, img_y)
            else:
                self.on_point_click_callback(img_x, img_y)
    
    def on_wheel(self, event):
        """滚轮缩放"""
        if self.original_image is None:
            return
        
        if event.delta > 0:
            factor = 1.1
        else:
            factor = 0.9
        
        new_scale = self.scale * factor
        new_scale = max(0.1, min(10.0, new_scale))
        
        self.scale = new_scale
        self.update_display()


class CalibrationPanel:
    """标定点管理面板"""
    
    def __init__(self, parent, image_viewer, on_calculate_callback):
        self.parent = parent
        self.image_viewer = image_viewer
        self.on_calculate_callback = on_calculate_callback
        self.point_widgets = []  # 存储点的UI组件
        self.pending_x = None  # 待添加点的 x 坐标（用于显示）
        self.pending_y = None  # 待添加点的 y 坐标
        
        # 主框架（减少内边距，使用expand以适应小屏幕）
        self.frame = ttk.LabelFrame(parent, text="标定点管理", padding=8)
        self.frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=3)
        
        # 输入区域
        input_frame = ttk.Frame(self.frame)
        input_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(input_frame, text="坐标:", font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        self.coord_entry = ttk.Entry(input_frame, width=14, font=('Consolas', 10), state='readonly')
        self.coord_entry.pack(side=tk.LEFT, padx=5)
        
        ttk.Label(input_frame, text="实际距离(m):", font=('Arial', 10)).pack(side=tk.LEFT, padx=5)
        self.dist_entry = ttk.Entry(input_frame, width=10, font=('Consolas', 10))
        self.dist_entry.pack(side=tk.LEFT, padx=5)
        
        ttk.Button(input_frame, text="添加点", command=self.add_point).pack(side=tk.LEFT, padx=10)
        
        # 按钮区域
        btn_frame = ttk.Frame(self.frame)
        btn_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(btn_frame, text="撤销", command=self.remove_last).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="清空全部", command=self.clear_all).pack(side=tk.LEFT, padx=5)
        ttk.Button(btn_frame, text="计算参数", command=self.calculate).pack(side=tk.LEFT, padx=5)
        
        # 点列表显示区域（简化，固定高度，可滚动）
        list_frame = ttk.LabelFrame(self.frame, text="已添加的标定点", padding=5)
        list_frame.pack(fill=tk.BOTH, expand=True, pady=5)
        
        # 创建滚动区域（固定高度，避免占用过多空间）
        canvas = tk.Canvas(list_frame, height=80)
        scrollbar = ttk.Scrollbar(list_frame, orient="vertical", command=canvas.yview)
        self.scrollable_frame = ttk.Frame(canvas)
        
        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )
        
        canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)
        
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        
        self.points_canvas = canvas
        
        # 提示信息（简化）
        hint_frame = ttk.Frame(self.frame)
        hint_frame.pack(fill=tk.X, pady=2)
        ttk.Label(hint_frame, text="提示: 点击图像选点，输入距离后添加。至少3个点", 
                  font=('Arial', 8), foreground='#7f8c8d').pack()
    
    def set_point_from_image(self, x_value: int, y_value: int):
        """从图像点击设置坐标"""
        self.pending_x = x_value
        self.pending_y = y_value
        # 更新只读显示
        self.coord_entry.config(state='normal')
        self.coord_entry.delete(0, tk.END)
        self.coord_entry.insert(0, f"({x_value}, {y_value})")
        self.coord_entry.config(state='readonly')
        self.dist_entry.focus_set()
    
    def add_point(self):
        """添加标定点"""
        try:
            if self.pending_x is None or self.pending_y is None:
                messagebox.showwarning("警告", "请先在图像上点击选择一个点")
                return
            
            distance = float(self.dist_entry.get())
            
            if distance <= 0:
                messagebox.showwarning("警告", "距离必须大于0")
                return
            
            # 添加到图像查看器（包含 x 坐标用于显示）
            self.image_viewer.add_calibration_point(self.pending_x, self.pending_y, distance)
            
            # 更新列表显示
            self.update_points_list()
            
            # 清空输入框和状态
            self.pending_x = None
            self.pending_y = None
            self.coord_entry.config(state='normal')
            self.coord_entry.delete(0, tk.END)
            self.coord_entry.config(state='readonly')
            self.dist_entry.delete(0, tk.END)
            
        except ValueError:
            messagebox.showwarning("警告", "请输入有效的距离数值")
    
    def update_points_list(self):
        """更新点列表显示"""
        # 清除现有显示
        for widget in self.scrollable_frame.winfo_children():
            widget.destroy()
        
        # 显示所有点
        points = self.image_viewer.calibration_points
        for i, point in enumerate(points):
            frame = ttk.Frame(self.scrollable_frame)
            frame.pack(fill=tk.X, pady=1)
            
            label = ttk.Label(frame, 
                             text=f"  #{i+1}:  Y = {point.px_y:4d} px,  距离 = {point.distance:.2f} m",
                             font=('Consolas', 9))
            label.pack(side=tk.LEFT, padx=5)
        
        if not points:
            ttk.Label(self.scrollable_frame, text="  暂无标定点", font=('Arial', 9), 
                      foreground='#95a5a6').pack()
    
    def remove_last(self):
        """撤销最后一个点"""
        self.image_viewer.remove_last_point()
        self.update_points_list()
    
    def clear_all(self):
        """清空所有点"""
        if self.image_viewer.calibration_points:
            if messagebox.askyesno("确认", "确定要清空所有标定点吗？"):
                self.image_viewer.clear_points()
                self.update_points_list()
    
    def calculate(self):
        """计算参数"""
        points = self.image_viewer.calibration_points
        if len(points) < 3:
            messagebox.showwarning("警告", "至少需要 3 个标定点才能进行二次多项式拟合")
            return
        
        # 提取数据
        px_array = np.array([p.px_y for p in points])
        dist_array = np.array([p.distance for p in points])
        
        # 二次多项式拟合
        try:
            coeffs = np.polyfit(px_array, dist_array, 2)
            a, b, c = coeffs
            self.on_calculate_callback(a, b, c, px_array, dist_array)
        except Exception as e:
            messagebox.showerror("错误", f"拟合失败: {str(e)}")


class ResultPanel:
    """结果显示面板"""
    
    def __init__(self, parent, image_viewer=None):
        self.parent = parent
        self.image_viewer = image_viewer
        self.a = None
        self.b = None
        self.c = None
        self.test_mode_active = False  # 测试模式是否激活
        
        # 主框架（减少内边距）
        self.frame = ttk.LabelFrame(parent, text="计算结果", padding=8)
        self.frame.pack(fill=tk.X, padx=5, pady=3)
        
        # 摄像头ID选择（下拉框）
        id_frame = ttk.Frame(self.frame)
        id_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(id_frame, text="摄像头:", font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=5)
        
        # 从映射表加载大车防撞相机（ID: 29, 30, 31, 32）
        from common.device_mapping import get_camera_id_to_name
        camera_mapping = get_camera_id_to_name()
        gantry_camera_ids = ['29', '30', '31', '32']
        
        # 构建下拉框选项：相机名(相机ID)
        camera_options = []
        self.camera_id_to_display = {}  # 存储ID到显示文本的映射
        for cam_id in gantry_camera_ids:
            cam_name = camera_mapping.get(cam_id, f'C{cam_id}')
            display_text = f"{cam_name}({cam_id})"
            camera_options.append(display_text)
            self.camera_id_to_display[cam_id] = display_text
        
        self.camera_id_var = tk.StringVar()
        if camera_options:
            self.camera_id_var.set(camera_options[0])  # 默认选择第一个
        else:
            # 如果映射表加载失败，使用ID作为备选
            camera_options = [f"C{cam_id}({cam_id})" for cam_id in gantry_camera_ids]
            self.camera_id_var.set(camera_options[0])
            self.camera_id_to_display = {cam_id: f"C{cam_id}({cam_id})" for cam_id in gantry_camera_ids}
        
        self.camera_id_combo = ttk.Combobox(id_frame, textvariable=self.camera_id_var, 
                                           values=camera_options, state='readonly', width=15)
        self.camera_id_combo.pack(side=tk.LEFT, padx=5)
        
        # 机台选择
        ttk.Label(id_frame, text="机台:", font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=(10, 5))
        # 初始化配置管理器
        from common.camera_config import CameraConfigManager
        self.config_manager = CameraConfigManager(config_type='local')
        devices = self.config_manager.get_available_devices()
        self.device_combo = ttk.Combobox(id_frame, width=6, state='readonly', values=devices)
        self.device_combo.pack(side=tk.LEFT, padx=5)
        if devices:
            self.device_combo.current(0)
            self.config_manager.switch_device(devices[0])
        self.device_combo.bind('<<ComboboxSelected>>', self._on_device_change)
        
        # 畸变校正勾选框
        self.enable_distortion_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(id_frame, text="启用畸变校正", variable=self.enable_distortion_var).pack(side=tk.LEFT, padx=(10, 5))
        
        # 参数显示
        param_frame = ttk.Frame(self.frame)
        param_frame.pack(fill=tk.X, pady=10)
        
        # 公式说明
        ttk.Label(param_frame, text="拟合公式: dist = a × px² + b × px + c", 
                  font=('Arial', 10, 'italic'), foreground='#3498db').pack(anchor='w')
        
        # 参数值
        self.param_label = ttk.Label(param_frame, text="a = ?\nb = ?\nc = ?", 
                                     font=('Consolas', 11), foreground='#2c3e50')
        self.param_label.pack(anchor='w', pady=5)
        
        # 结果文本框
        result_frame = ttk.Frame(self.frame)
        result_frame.pack(fill=tk.X, pady=5)
        
        ttk.Label(result_frame, text="配置输出 (DIS_K 格式):", font=('Arial', 10, 'bold')).pack(anchor='w')
        
        self.result_text = tk.Text(result_frame, height=2, font=('Consolas', 10), bg='#ecf0f1', 
                                   relief='flat', wrap=tk.WORD)
        self.result_text.pack(fill=tk.X, pady=5)
        self.result_text.insert('1.0', '等待计算...')
        self.result_text.config(state='disabled')
        
        # 按钮区域
        btn_frame = ttk.Frame(self.frame)
        btn_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(btn_frame, text="复制配置", command=self.copy_config).pack(side=tk.LEFT, padx=5)
        
        # 测试模式按钮
        self.test_btn = ttk.Button(btn_frame, text="测试模式", command=self.toggle_test_mode)
        self.test_btn.pack(side=tk.LEFT, padx=5)
        self.test_btn.config(state='disabled')  # 初始禁用
        
        # 测试区域
        test_frame = ttk.LabelFrame(self.frame, text="测试计算", padding=5)
        test_frame.pack(fill=tk.X, pady=5)
        
        # 第一行：实时距离显示
        realtime_frame = ttk.Frame(test_frame)
        realtime_frame.pack(fill=tk.X, pady=2)
        
        ttk.Label(realtime_frame, text="实时:", font=('Arial', 9)).pack(side=tk.LEFT, padx=5)
        self.realtime_y_label = ttk.Label(realtime_frame, text="Y = -", font=('Consolas', 10), foreground='#7f8c8d')
        self.realtime_y_label.pack(side=tk.LEFT, padx=5)
        self.realtime_dist_label = ttk.Label(realtime_frame, text="-> 距离: -", font=('Consolas', 10, 'bold'),
                                              foreground='#e74c3c')
        self.realtime_dist_label.pack(side=tk.LEFT, padx=10)
        
        # 第二行：选中点结果显示
        selected_frame = ttk.Frame(test_frame)
        selected_frame.pack(fill=tk.X, pady=2)
        
        ttk.Label(selected_frame, text="选中:", font=('Arial', 9)).pack(side=tk.LEFT, padx=5)
        self.selected_y_label = ttk.Label(selected_frame, text="Y = -", font=('Consolas', 10), foreground='#7f8c8d')
        self.selected_y_label.pack(side=tk.LEFT, padx=5)
        self.test_result_label = ttk.Label(selected_frame, text="-> 距离: -", font=('Consolas', 10, 'bold'),
                                           foreground='#27ae60')
        self.test_result_label.pack(side=tk.LEFT, padx=10)
        
        # 测试模式提示
        self.test_hint_label = ttk.Label(test_frame, text="请先计算参数，然后点击「测试模式」按钮", 
                                         font=('Arial', 9), foreground='#95a5a6')
        self.test_hint_label.pack(anchor='w', pady=2)
        
        # 拟合质量信息
        self.quality_label = ttk.Label(self.frame, text="", font=('Arial', 9), foreground='#7f8c8d')
        self.quality_label.pack(anchor='w', pady=5)
    
    def set_image_viewer(self, image_viewer):
        """设置图像查看器引用"""
        self.image_viewer = image_viewer
    
    def update_result(self, a, b, c, px_array=None, dist_array=None):
        """更新计算结果"""
        self.a = a
        self.b = b
        self.c = c
        
        # 更新参数显示
        self.param_label.config(text=f"a = {a:.15e}\nb = {b:.15e}\nc = {c:.15e}")
        
        # 更新配置输出
        camera_id = self.get_selected_camera_id()
        config_text = f'"{camera_id}": [{a}, {b}, {c}]'
        
        self.result_text.config(state='normal')
        self.result_text.delete('1.0', tk.END)
        self.result_text.insert('1.0', config_text)
        self.result_text.config(state='disabled')
        
        # 启用测试模式按钮
        self.test_btn.config(state='normal')
        self.test_hint_label.config(text="点击「测试模式」在图上选点测试距离计算", foreground='#3498db')
        
        # 计算拟合质量 (R²)
        if px_array is not None and dist_array is not None:
            predicted = a * px_array**2 + b * px_array + c
            ss_res = np.sum((dist_array - predicted) ** 2)
            ss_tot = np.sum((dist_array - np.mean(dist_array)) ** 2)
            r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
            
            # 计算最大误差
            max_error = np.max(np.abs(dist_array - predicted))
            
            self.quality_label.config(
                text=f"拟合质量: R² = {r_squared:.6f} | 最大误差: {max_error:.4f} m | 点数: {len(px_array)}"
            )
    
    def _on_device_change(self, event=None):
        """设备切换"""
        device = self.device_combo.get()
        if device:
            self.config_manager.switch_device(device)
    
    def get_selected_camera_id(self):
        """获取选中的相机ID"""
        display_text = self.camera_id_var.get()
        # 从显示文本中提取ID（格式：相机名(ID)）
        if '(' in display_text and ')' in display_text:
            id_part = display_text.split('(')[1].split(')')[0]
            return id_part
        return "29"  # 默认值
    
    def get_selected_camera_name(self):
        """获取选中的相机名称"""
        display_text = self.camera_id_var.get()
        # 从显示文本中提取相机名（格式：相机名(ID)）
        if '(' in display_text:
            cam_name = display_text.split('(')[0]
            return cam_name
        return "C18"  # 默认值
    
    def should_apply_distortion(self):
        """是否应该应用畸变校正"""
        return self.enable_distortion_var.get()
    
    def get_config_manager(self):
        """获取配置管理器"""
        return self.config_manager
    
    def copy_config(self):
        """复制配置到剪贴板"""
        if self.a is None:
            messagebox.showwarning("警告", "请先计算参数")
            return
        
        camera_id = self.get_selected_camera_id()
        config_text = f'"{camera_id}": [{self.a}, {self.b}, {self.c}],'
        
        try:
            root = self.frame.winfo_toplevel()
            root.clipboard_clear()
            root.clipboard_append(config_text)
            root.update()
            messagebox.showinfo("成功", f"已复制到剪贴板:\n\n{config_text}")
        except Exception as e:
            messagebox.showerror("错误", f"复制失败: {e}")
    
    def calc_distance(self, px_y):
        """根据像素 Y 值计算距离"""
        if self.a is None:
            return None
        return self.a * px_y**2 + self.b * px_y + self.c
    
    def toggle_test_mode(self):
        """切换测试模式"""
        if self.a is None:
            messagebox.showwarning("警告", "请先计算参数")
            return
        
        self.test_mode_active = not self.test_mode_active
        
        if self.test_mode_active:
            # 启用测试模式
            self.test_btn.config(text="退出测试")
            self.test_hint_label.config(text="[测试模式] 移动鼠标实时显示距离，点击选择测试点", foreground='#e74c3c')
            
            if self.image_viewer:
                self.image_viewer.set_test_mode(
                    enabled=True,
                    calc_func=self.calc_distance,
                    distance_callback=self.on_realtime_distance,
                    click_callback=self.on_test_point_click
                )
        else:
            # 禁用测试模式
            self.test_btn.config(text="测试模式")
            self.test_hint_label.config(text="点击「测试模式」在图上选点测试距离计算", foreground='#3498db')
            
            # 清除实时显示
            self.realtime_y_label.config(text="Y = -")
            self.realtime_dist_label.config(text="-> 距离: -")
            
            if self.image_viewer:
                self.image_viewer.set_test_mode(enabled=False)
    
    def on_realtime_distance(self, px_y, distance):
        """实时距离回调"""
        self.realtime_y_label.config(text=f"Y = {px_y}")
        if distance is not None:
            self.realtime_dist_label.config(text=f"-> 距离: {distance:.4f} m")
        else:
            self.realtime_dist_label.config(text="-> 距离: -")
    
    def on_test_point_click(self, px_x, px_y):
        """测试点点击回调"""
        distance = self.calc_distance(px_y)
        self.selected_y_label.config(text=f"Y = {px_y}")
        if distance is not None:
            self.test_result_label.config(text=f"-> 距离: {distance:.4f} m")


class MainWindow:
    """主窗口"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("大车防撞视觉标定工具")
        # 设置更小的默认窗口大小，适配小屏幕
        self.root.geometry("1000x700")
        self.root.minsize(700, 500)  # 降低最小尺寸要求
        # 使用默认样式，不再使用自定义主题
        
        # 设置样式
        self.setup_styles()
        
        # 主框架
        main_frame = ttk.Frame(root)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 顶部标题（简化版）
        title_frame = ttk.Frame(main_frame)
        title_frame.pack(fill=tk.X, pady=5)
        
        ttk.Button(title_frame, text="返回", width=8, command=self.root.destroy).pack(side=tk.RIGHT, padx=5)
        title_label = ttk.Label(title_frame, text="大车防撞视觉标定工具", font=('Arial', 12, 'bold'))
        title_label.pack(side=tk.LEFT, padx=5)
        
        # 左右布局
        paned = ttk.PanedWindow(main_frame, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 左侧：图像查看器
        left_frame = ttk.Frame(paned)
        paned.add(left_frame, weight=3)
        
        self.image_viewer = ImageViewer(left_frame, self.on_image_click)
        
        # 右侧：控制面板
        right_frame = ttk.Frame(paned)
        paned.add(right_frame, weight=1)
        
        # 标定点管理面板
        self.calibration_panel = CalibrationPanel(right_frame, self.image_viewer, self.on_calculate)
        
        # 结果面板（传入 image_viewer 引用）
        self.result_panel = ResultPanel(right_frame, self.image_viewer)
        # 设置结果面板引用到图像查看器（用于畸变校正）
        self.image_viewer.result_panel = self.result_panel
    
    def setup_styles(self):
        """设置样式"""
        style = ttk.Style()
        style.configure('TButton', padding=5)
        style.configure('TLabel', padding=2)
        style.configure('TLabelframe.Label', font=('Arial', 10, 'bold'))
    
    
    def on_image_click(self, img_x, img_y):
        """图像点击回调"""
        # 将坐标填入输入框（x用于显示，y用于计算）
        self.calibration_panel.set_point_from_image(img_x, img_y)
    
    def on_calculate(self, a, b, c, px_array, dist_array):
        """计算完成回调"""
        self.result_panel.update_result(a, b, c, px_array, dist_array)
        messagebox.showinfo("成功", f"参数计算完成！\n\na = {a:.6e}\nb = {b:.6e}\nc = {c:.6e}")


def main():
    """主函数"""
    root = tk.Tk()
    
    # 设置图标（如果有的话）
    try:
        root.iconbitmap(default='')
    except:
        pass
    
    app = MainWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
