"""
集卡防砸标定工具 - 主程序
用于标定侧面和俯视相机的车头防砸区域边界
"""
import sys
import os

# 添加 common 包路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
from typing import Optional, Dict, List, Tuple

from common import (
    CameraConfigManager,
    SIDE_CAMERA_MAPPING,
    HIGHVIEW_CAMERA_MAPPING,
    ALL_CAMERA_MAPPING,
    SIDE_CAMERA_BOX_COMBINATIONS,
    BOX_TYPES,
    DIRECTIONS,
    RESOLUTION_2K_WIDTH,
    RESOLUTION_2K_HEIGHT,
    RESOLUTION_4K_WIDTH,
    RESOLUTION_4K_HEIGHT,
    get_camera_display_list,
    get_valid_box_types_for_side_camera,
    load_image_safe,
)
# 使用默认样式，不再使用自定义主题


class ImageViewer:
    """图像查看器，支持选点并绘制竖线"""
    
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
        
        # 选中的点 (x坐标)
        self.selected_x: Optional[int] = None
        
        # 创建框架
        self.frame = ttk.Frame(parent)
        self.frame.pack(fill=tk.BOTH, expand=True)
        
        # 工具栏
        toolbar = ttk.Frame(self.frame)
        toolbar.pack(fill=tk.X, pady=2)
        
        ttk.Button(toolbar, text="重置缩放", command=self.reset_zoom).pack(side=tk.LEFT, padx=5)
        ttk.Button(toolbar, text="清除选点", command=self.clear_selection).pack(side=tk.LEFT, padx=5)
        
        # 坐标显示
        self.coord_label = ttk.Label(toolbar, text="坐标: (-, -)", font=('Consolas', 11, 'bold'), foreground='#e74c3c')
        self.coord_label.pack(side=tk.RIGHT, padx=10)
        
        # 提示标签
        self.hint_label = ttk.Label(toolbar, text="点击图片选择边界位置", font=('Arial', 9), foreground='#3498db')
        self.hint_label.pack(side=tk.RIGHT, padx=10)
        
        # 画布
        self.canvas = tk.Canvas(self.frame, bg='#2c3e50', cursor='crosshair')
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # 占位符文本
        self.placeholder_text = self.canvas.create_text(
            0, 0, text="请先选择配置并加载图片", fill='#95a5a6', font=('Arial', 14)
        )
        
        # 绑定事件
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Configure>", self.on_resize)
        self.canvas.bind("<Motion>", self.on_motion)
    
    def load_image(self, image: np.ndarray):
        """加载图像"""
        self.original_image = image.copy()
        self.display_image = image.copy()
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.selected_x = None
        
        # 隐藏占位符
        self.canvas.itemconfig(self.placeholder_text, state='hidden')
        
        self.update_display()
    
    def clear_image(self):
        """清除图像"""
        self.original_image = None
        self.display_image = None
        self.photo = None
        self.selected_x = None
        self.canvas.delete("all")
        self.placeholder_text = self.canvas.create_text(
            self.canvas.winfo_width() // 2, self.canvas.winfo_height() // 2,
            text="请先选择配置并加载图片", fill='#95a5a6', font=('Arial', 14)
        )
        self.coord_label.config(text="坐标: (-, -)")
    
    def clear_selection(self):
        """清除选点"""
        self.selected_x = None
        self.update_display()
        self.on_point_click_callback(None)
    
    def on_resize(self, event):
        """窗口大小改变"""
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
        
        # 绘制选中的竖线
        self._draw_selection_line()
    
    def _draw_selection_line(self):
        """绘制选中的竖线"""
        if self.selected_x is None or self.original_image is None:
            return
        
        h = self.original_image.shape[0]
        
        # 计算竖线的画布坐标
        canvas_x_top, canvas_y_top = self._image_to_canvas_coords(self.selected_x, 0)
        canvas_x_bottom, canvas_y_bottom = self._image_to_canvas_coords(self.selected_x, h)
        
        if canvas_x_top is None or canvas_y_top is None or canvas_x_bottom is None or canvas_y_bottom is None:
            return
        
        # 绘制亮青色竖线
        self.canvas.create_line(
            canvas_x_top, canvas_y_top, canvas_x_bottom, canvas_y_bottom,
            fill='#00FFFF', width=2, tags="selection"
        )
        
        # 绘制 X 坐标标注
        label_text = f"X = {self.selected_x}"
        self.canvas.create_text(
            canvas_x_top + 10, canvas_y_top + 20,
            text=label_text, fill='#00FFFF', font=('Consolas', 11, 'bold'),
            anchor=tk.NW, tags="selection"
        )
    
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
            self.selected_x = img_x
            self.update_display()
            self.on_point_click_callback(img_x)
    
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
    
    def set_selected_x(self, x_value: Optional[int]):
        """设置选中的 X 值"""
        self.selected_x = x_value
        self.update_display()


class ConfigPanel:
    """配置面板"""
    
    def __init__(self, parent, on_config_change_callback, on_load_image_callback):
        self.parent = parent
        self.on_config_change_callback = on_config_change_callback
        self.on_load_image_callback = on_load_image_callback
        
        # 配置管理器 (使用本地配置获取相机内参)
        self.config_manager = CameraConfigManager(config_type='local')
        
        # 当前选择的配置
        self.current_view_type = 'side'  # 'side' or 'highview'
        self.current_camera = None
        self.current_camera_display = None  # 显示名如 C14(25)
        self.current_box_type = None
        self.current_direction = None  # 仅俯视需要
        
        # 主框架 - 配置选择
        self.frame = ttk.LabelFrame(parent, text="配置", padding=5)
        self.frame.pack(fill=tk.X, padx=5, pady=3)
        
        # 第一行: 机台 + 视图
        row1 = ttk.Frame(self.frame)
        row1.pack(fill=tk.X, pady=1)
        ttk.Label(row1, text="机台:").pack(side=tk.LEFT)
        self.device_combo = ttk.Combobox(row1, width=6, state='readonly')
        self.device_combo.pack(side=tk.LEFT, padx=(2, 10))
        self.device_combo.bind('<<ComboboxSelected>>', self._on_device_change)
        ttk.Label(row1, text="视图:").pack(side=tk.LEFT)
        self.view_type_var = tk.StringVar(value='side')
        ttk.Radiobutton(row1, text="侧面", variable=self.view_type_var, 
                       value='side', command=self._on_view_type_change).pack(side=tk.LEFT)
        ttk.Radiobutton(row1, text="俯视", variable=self.view_type_var,
                       value='highview', command=self._on_view_type_change).pack(side=tk.LEFT)
        
        # 第二行: 相机 + 箱型
        row2 = ttk.Frame(self.frame)
        row2.pack(fill=tk.X, pady=1)
        ttk.Label(row2, text="相机:").pack(side=tk.LEFT)
        self.camera_combo = ttk.Combobox(row2, width=9, state='readonly')
        self.camera_combo.pack(side=tk.LEFT, padx=(2, 10))
        self.camera_combo.bind('<<ComboboxSelected>>', self._on_camera_change)
        ttk.Label(row2, text="箱型:").pack(side=tk.LEFT)
        self.box_combo = ttk.Combobox(row2, width=6, state='readonly')
        self.box_combo.pack(side=tk.LEFT, padx=2)
        self.box_combo.bind('<<ComboboxSelected>>', self._on_box_change)
        
        # 第三行: 方向（仅俯视显示）
        self.direction_row = ttk.Frame(self.frame)
        ttk.Label(self.direction_row, text="方向:").pack(side=tk.LEFT)
        self.direction_combo = ttk.Combobox(self.direction_row, width=6, state='readonly', 
                                           values=['left', 'right'])
        self.direction_combo.pack(side=tk.LEFT, padx=2)
        self.direction_combo.bind('<<ComboboxSelected>>', self._on_direction_change)
        
        # 图片加载区域
        load_frame = ttk.LabelFrame(parent, text="图片", padding=5)
        load_frame.pack(fill=tk.X, padx=5, pady=3)
        
        # 按钮行
        btn_row = ttk.Frame(load_frame)
        btn_row.pack(fill=tk.X, pady=1)
        ttk.Button(btn_row, text="选择目录", width=10, command=self._select_directory).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_row, text="选择图片", width=10, command=self._load_single_image).pack(side=tk.LEFT, padx=2)
        
        # 目录输入框
        self.dir_entry = ttk.Entry(load_frame, font=('Consolas', 8))
        self.dir_entry.pack(fill=tk.X, pady=1)
        
        # 状态显示
        self.path_label = ttk.Label(load_frame, text="", font=('Arial', 8), foreground='#7f8c8d')
        self.path_label.pack(anchor='w')
        self.image_status_label = ttk.Label(load_frame, text="未加载", 
                                            font=('Arial', 8), foreground='#95a5a6')
        self.image_status_label.pack(anchor='w')
        
        # 初始化
        self._init_device_list()
        self._update_camera_list()
        self._update_direction_visibility()
    
    def _init_device_list(self):
        """初始化设备列表"""
        devices = self.config_manager.get_available_devices()
        self.device_combo['values'] = devices
        if devices:
            self.device_combo.current(0)
            self.config_manager.switch_device(devices[0])
    
    def _on_device_change(self, event=None):
        """设备切换"""
        device = self.device_combo.get()
        if device:
            self.config_manager.switch_device(device)
            self._try_auto_load()
    
    def _on_view_type_change(self):
        """视图类型切换"""
        self.current_view_type = self.view_type_var.get()
        self._update_camera_list()
        self._update_direction_visibility()
        # 视图切换后立即尝试加载
        self._try_auto_load()
    
    def _update_camera_list(self):
        """更新相机列表"""
        if self.current_view_type == 'side':
            cameras = get_camera_display_list(SIDE_CAMERA_MAPPING)
        else:
            cameras = get_camera_display_list(HIGHVIEW_CAMERA_MAPPING)
        
        display_names = [c[0] for c in cameras]
        self.camera_combo['values'] = display_names
        
        if display_names:
            self.camera_combo.current(0)
            self._on_camera_change(auto_trigger=False)
    
    def _on_camera_change(self, event=None, auto_trigger=True):
        """相机切换"""
        display_name = self.camera_combo.get()
        if not display_name:
            return
        
        # 保存显示名 (如 C14(25))
        self.current_camera_display = display_name
        # 从显示名提取相机名 (如 C14)
        self.current_camera = display_name.split('(')[0]
        
        self._update_box_list()
        if auto_trigger:
            self._try_auto_load()
    
    def _update_box_list(self):
        """更新箱型列表"""
        if self.current_view_type == 'side' and self.current_camera:
            valid_boxes = get_valid_box_types_for_side_camera(self.current_camera)
        else:
            valid_boxes = BOX_TYPES
        
        self.box_combo['values'] = valid_boxes
        if valid_boxes:
            self.box_combo.current(0)
            self.current_box_type = valid_boxes[0]
    
    def _on_box_change(self, event=None):
        """箱型切换"""
        self.current_box_type = self.box_combo.get()
        self._try_auto_load()
    
    def _update_direction_visibility(self):
        """更新方向选择的可见性"""
        if self.current_view_type == 'highview':
            self.direction_row.pack(fill=tk.X, pady=2)
            if not self.direction_combo.get():
                self.direction_combo.current(0)
            self.current_direction = self.direction_combo.get() or 'left'
        else:
            self.direction_row.pack_forget()
            self.current_direction = None
    
    def _on_direction_change(self, event=None):
        """方向切换"""
        self.current_direction = self.direction_combo.get()
        self._try_auto_load()
    
    def _select_directory(self):
        """选择目录"""
        directory = filedialog.askdirectory(title="选择标定图片根目录 (包含 side/highview 的目录)")
        if directory:
            directory = os.path.normpath(directory)
            self.dir_entry.delete(0, tk.END)
            self.dir_entry.insert(0, directory)
            self._try_auto_load()
    
    def _get_image_directory(self) -> str:
        """
        获取当前配置对应的图片目录路径
        
        目录结构（三段式）:
        - 侧面: {camera}/{box_type}/ (如 C15(26)/20ft/)
        - 俯视: {camera}/{box_type}/{direction}/ (如 C8(19)/20ft/left/)
        """
        if not self.current_camera_display or not self.current_box_type:
            return ""
        
        if self.current_view_type == 'side':
            # 侧面: {camera}/{box_type}/
            return os.path.join(self.current_camera_display, self.current_box_type)
        else:
            # 俯视: {camera}/{box_type}/{direction}/
            if not self.current_direction:
                return ""
            return os.path.join(self.current_camera_display, 
                              self.current_box_type, self.current_direction)
    
    def _try_auto_load(self):
        """尝试自动加载图片"""
        root_dir = self.dir_entry.get().strip()
        if not root_dir or not os.path.isdir(root_dir):
            self.path_label.config(text="路径: (请选择根目录)")
            return
        
        # 获取当前配置对应的子目录
        sub_path = self._get_image_directory()
        if not sub_path:
            self.path_label.config(text="路径: (配置不完整)")
            return
        
        # 构建完整路径
        full_path = os.path.normpath(os.path.join(root_dir, sub_path))
        self.path_label.config(text=f"路径: .../{sub_path}")
        
        if not os.path.isdir(full_path):
            self.image_status_label.config(text=f"目录不存在", foreground='#e74c3c')
            return
        
        # 在目录中查找图片文件
        image_file = self._find_image_in_directory(full_path)
        if image_file:
            self._load_image_file(image_file)
        else:
            self.image_status_label.config(text="目录中无图片", foreground='#e74c3c')
    
    def _find_image_in_directory(self, directory: str) -> Optional[str]:
        """在目录中查找第一张图片文件"""
        extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        try:
            for filename in os.listdir(directory):
                _, ext = os.path.splitext(filename.lower())
                if ext in extensions:
                    return os.path.normpath(os.path.join(directory, filename))
        except Exception:
            pass
        return None
    
    def _load_from_directory(self):
        """从目录加载"""
        directory = self.dir_entry.get().strip()
        if not directory:
            messagebox.showwarning("警告", "请先选择目录")
            return
        
        if not os.path.isdir(directory):
            messagebox.showwarning("警告", "目录不存在")
            return
        
        self._try_auto_load()
    
    def _load_single_image(self):
        """手动加载单张图片"""
        file_path = filedialog.askopenfilename(
            title="选择标定图像",
            filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")]
        )
        
        if file_path:
            self._load_image_file(file_path)
    
    def _load_image_file(self, file_path: str):
        """加载图片文件"""
        try:
            # 规范化路径
            file_path = os.path.normpath(file_path)
            image, err = load_image_safe(file_path)
            if image is None:
                messagebox.showerror("错误", err or "无法读取图像文件")
                self.image_status_label.config(text="加载失败", foreground='#e74c3c')
                return
            
            # 检查分辨率 - C22(38)是4K，其他是2K
            h, w = image.shape[:2]
            is_valid = False
            expected_res = ""
            
            if self.current_camera == 'C22':
                # C22是4K相机
                is_valid = (w == RESOLUTION_4K_WIDTH and h == RESOLUTION_4K_HEIGHT)
                expected_res = f"4K标准 ({RESOLUTION_4K_WIDTH}x{RESOLUTION_4K_HEIGHT})"
            else:
                # 其他相机是2K
                is_valid = (w == RESOLUTION_2K_WIDTH and h == RESOLUTION_2K_HEIGHT)
                expected_res = f"2K标准 ({RESOLUTION_2K_WIDTH}x{RESOLUTION_2K_HEIGHT})"
            
            if not is_valid:
                self.image_status_label.config(
                    text=f"警告: 分辨率 {w}x{h} 非{expected_res}", 
                    foreground='#e67e22'
                )
            else:
                self.image_status_label.config(
                    text=f"已加载: {os.path.basename(file_path)} ({w}x{h})", 
                    foreground='#27ae60'
                )
            
            # 畸变校正
            if self.current_camera:
                corrected = self.config_manager.undistort_image(image, self.current_camera)
                if corrected is not None:
                    image = corrected
            
            self.on_load_image_callback(image, is_valid)
            
        except Exception as e:
            messagebox.showerror("错误", f"加载图像失败: {str(e)}")
            self.image_status_label.config(text="加载失败", foreground='#e74c3c')
    
    def get_current_config(self) -> Dict:
        """获取当前配置"""
        return {
            'device': self.device_combo.get(),
            'view_type': self.current_view_type,
            'camera': self.current_camera,
            'box_type': self.current_box_type,
            'direction': self.current_direction,
        }
    
    def get_config_key(self) -> str:
        """获取当前配置的唯一键"""
        if self.current_view_type == 'side':
            return f"side_{self.current_camera}_{self.current_box_type}"
        else:
            return f"highview_{self.current_camera}_{self.current_box_type}_{self.current_direction}"


class DirectoryCreator:
    """
    目录创建器
    
    目录结构（三段式）:
    - 侧面: {camera}/{box_type}/ 
      例如: C15(26)/20ft/, C14(25)/40ft/
    - 俯视: {camera}/{box_type}/{direction}/
      例如: C8(19)/20ft/left/, C22(38)/40ft/right/
    """
    
    # 侧面配置: {camera_display: [box_types]}
    SIDE_CONFIG = {
        'C14(25)': ['40ft', '45ft'],
        'C15(26)': ['20ft'],
        'C16(27)': ['20ft'],
        'C17(28)': ['40ft', '45ft'],
    }
    
    # 俯视配置
    HIGHVIEW_CAMERAS = ['C8(19)', 'C9(20)', 'C22(38)']
    HIGHVIEW_BOX_TYPES = ['20ft', '40ft', '45ft']
    HIGHVIEW_DIRECTIONS = ['left', 'right']
    
    @classmethod
    def create_directory_structure(cls, base_path: str) -> tuple:
        """
        创建目录结构（三段式）
        
        Returns:
            (成功标志, 创建的目录路径)
        """
        try:
            base_path = os.path.normpath(base_path)
            
            # 创建主目录
            main_dir = os.path.normpath(os.path.join(base_path, 'anti_truck_cabin'))
            os.makedirs(main_dir, exist_ok=True)
            
            # 创建侧面目录结构: {camera}/{box_type}/
            for camera, box_types in cls.SIDE_CONFIG.items():
                for box_type in box_types:
                    dir_path = os.path.normpath(os.path.join(main_dir, camera, box_type))
                    os.makedirs(dir_path, exist_ok=True)
            
            # 创建俯视目录结构: {camera}/{box_type}/{direction}/
            for camera in cls.HIGHVIEW_CAMERAS:
                for box_type in cls.HIGHVIEW_BOX_TYPES:
                    for direction in cls.HIGHVIEW_DIRECTIONS:
                        dir_path = os.path.normpath(os.path.join(
                            main_dir, camera, box_type, direction
                        ))
                        os.makedirs(dir_path, exist_ok=True)
            
            return True, main_dir
            
        except Exception as e:
            print(f"创建目录失败: {e}")
            import traceback
            traceback.print_exc()
            return False, ""


class CalibrationDataManager:
    """标定数据管理器"""
    
    def __init__(self):
        # 存储所有标定值: {config_key: [x1, x2]}
        # 侧面: {camera_id: [start, end]}
        # 俯视: {'camera_id': {'box_type': [start, end]}}
        self.side_data: Dict[str, Dict[str, List[int]]] = {}  # {box_type: {camera_id: [start, end]}}
        self.highview_data: Dict[str, Dict[str, List[int]]] = {}  # {camera_id: {box_type: [start, end]}}
    
    def set_value(self, view_type: str, camera: str, box_type: str, 
                  direction: Optional[str], x_value: Optional[int]):
        """设置标定值"""
        # 获取相机ID
        camera_id = ALL_CAMERA_MAPPING.get(camera, '')
        if not camera_id:
            return
        
        if view_type == 'side':
            # 侧面配置: TRUCK_CABIN_SMASH_CONFIG[box_type][camera_id] = [start, end]
            # 根据实际配置逻辑：
            # - C14(25): [x_value, 2560] - 从x值到右边界
            # - C15(26): [x_value, 2560] - 从x值到右边界（或 [0, 2560] 整片区域）
            # - C16(27): [0, x_value] - 从左边界到x值
            # - C17(28): [0, x_value] - 从左边界到x值
            
            # 转换箱型：20ft -> 20f, 40ft -> 40f, 45ft -> 45f
            box_key = box_type.replace('ft', 'f') if box_type.endswith('ft') else box_type
            
            if box_key not in self.side_data:
                self.side_data[box_key] = {}
            
            if camera_id not in self.side_data[box_key]:
                self.side_data[box_key][camera_id] = [0, 0]
            
            if x_value is None:
                x_value = 0
            
            # 根据相机位置设置范围
            if camera in ['C14', 'C15']:
                # C14, C15: [x_value, 2560] - 从x值到右边界
                self.side_data[box_key][camera_id] = [x_value, 2560]
            else:  # C16, C17
                # C16, C17: [0, x_value] - 从左边界到x值
                self.side_data[box_key][camera_id] = [0, x_value]
        
        else:  # highview
            # 俯视配置: WORK_AREA[camera_id][box_size] = [start, end]
            if camera_id not in self.highview_data:
                self.highview_data[camera_id] = {}
            
            # 箱型转换: 20ft -> '20', 40ft -> '40', 45ft -> '45'
            box_size = box_type.replace('ft', '')
            
            if box_size not in self.highview_data[camera_id]:
                self.highview_data[camera_id][box_size] = [0, 0]
            
            if x_value is None:
                x_value = 0
            
            # 根据方向设置 start 或 end
            if direction == 'left':
                self.highview_data[camera_id][box_size][0] = x_value
            else:  # right
                self.highview_data[camera_id][box_size][1] = x_value
    
    def get_value(self, view_type: str, camera: str, box_type: str, 
                  direction: Optional[str]) -> Optional[int]:
        """获取标定值"""
        camera_id = ALL_CAMERA_MAPPING.get(camera, '')
        if not camera_id:
            return None
        
        if view_type == 'side':
            # 转换箱型：20ft -> 20f, 40ft -> 40f, 45ft -> 45f
            box_key = box_type.replace('ft', 'f') if box_type.endswith('ft') else box_type
            
            if box_key in self.side_data and camera_id in self.side_data[box_key]:
                values = self.side_data[box_key][camera_id]
                # 根据相机返回对应的值
                if camera in ['C14', 'C15']:
                    # C14, C15: 返回 start 值（x_value）
                    return values[0] if values[0] != 0 else None
                else:  # C16, C17
                    # C16, C17: 返回 end 值（x_value）
                    return values[1] if values[1] != 0 else None
        else:
            box_size = box_type.replace('ft', '')
            if camera_id in self.highview_data and box_size in self.highview_data[camera_id]:
                values = self.highview_data[camera_id][box_size]
                if direction == 'left':
                    return values[0] if values[0] != 0 else None
                else:
                    return values[1] if values[1] != 0 else None
        
        return None
    
    def generate_side_config(self) -> str:
        """生成侧面配置代码"""
        lines = ["TRUCK_CABIN_SMASH_CONFIG={"]
        
        for box_type in ['20f', '40f', '45f']:
            lines.append(f'    "{box_type}":{{')
            
            # 相机ID应该是整数，不是字符串
            for cam_id in [25, 26, 27, 28]:
                cam_id_str = str(cam_id)
                if box_type in self.side_data and cam_id_str in self.side_data[box_type]:
                    values = self.side_data[box_type][cam_id_str]
                else:
                    # 使用默认值
                    values = self._get_default_side_value(box_type, cam_id_str)
                
                lines.append(f'        {cam_id}: {values},')
            
            lines.append('    },')
        
        lines.append('},')
        return '\n'.join(lines)
    
    def _get_default_side_value(self, box_type: str, camera_id: str) -> List[int]:
        """获取侧面默认值"""
        # 根据配置文件中的默认规则
        if box_type == '20f':
            if camera_id in ['25', '28']:
                return [0, 0]  # 不考虑防砸
            else:
                return [0, 2560]
        else:  # 40f, 45f
            if camera_id in ['26', '27']:
                return [0, 2560]  # 整片区域
            else:
                return [0, 0]
    
    def generate_highview_config(self) -> str:
        """生成俯视配置代码"""
        lines = ["WORK_AREA = {"]
        
        for cam_id in ['19', '20', '38']:
            lines.append(f"    '{cam_id}':{{")
            
            for box_size in ['20', '40', '45']:
                if cam_id in self.highview_data and box_size in self.highview_data[cam_id]:
                    values = self.highview_data[cam_id][box_size]
                else:
                    values = [0, 0]
                
                lines.append(f"        '{box_size}':{values},")
            
            lines.append('    },')
        
        lines.append('},')
        return '\n'.join(lines)


class ResultPanel:
    """结果面板"""
    
    def __init__(self, parent, data_manager: CalibrationDataManager):
        self.parent = parent
        self.data_manager = data_manager
        
        # 主框架
        self.frame = ttk.LabelFrame(parent, text="结果", padding=5)
        self.frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=3)
        
        # 当前值 + 保存按钮
        row1 = ttk.Frame(self.frame)
        row1.pack(fill=tk.X, pady=2)
        ttk.Label(row1, text="X:").pack(side=tk.LEFT)
        self.current_x_label = ttk.Label(row1, text="-", font=('Consolas', 11, 'bold'),
                                         foreground='#00FFFF', width=6)
        self.current_x_label.pack(side=tk.LEFT, padx=2)
        ttk.Button(row1, text="保存", width=6, command=self._save_current).pack(side=tk.LEFT, padx=5)
        
        # 复制按钮
        row2 = ttk.Frame(self.frame)
        row2.pack(fill=tk.X, pady=2)
        ttk.Button(row2, text="复制侧面", width=10, command=self._copy_side_config).pack(side=tk.LEFT, padx=2)
        ttk.Button(row2, text="复制俯视", width=10, command=self._copy_highview_config).pack(side=tk.LEFT, padx=2)
        
        # 配置预览 - 占用剩余空间
        preview_frame = ttk.LabelFrame(self.frame, text="预览", padding=3)
        preview_frame.pack(fill=tk.BOTH, expand=True, pady=2)
        
        # 文本框
        text_frame = ttk.Frame(preview_frame)
        text_frame.pack(fill=tk.BOTH, expand=True)
        
        self.preview_text = tk.Text(text_frame, font=('Consolas', 8), bg='#f5f5f5',
                                    relief='flat', wrap=tk.NONE)
        
        scrollbar_y = ttk.Scrollbar(text_frame, orient='vertical', command=self.preview_text.yview)
        scrollbar_x = ttk.Scrollbar(text_frame, orient='horizontal', command=self.preview_text.xview)
        
        self.preview_text.configure(yscrollcommand=scrollbar_y.set, xscrollcommand=scrollbar_x.set)
        
        scrollbar_y.pack(side=tk.RIGHT, fill=tk.Y)
        scrollbar_x.pack(side=tk.BOTTOM, fill=tk.X)
        self.preview_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        self.preview_text.insert('1.0', '等待标定...')
        self.preview_text.config(state='disabled')
        
        # 当前配置引用
        self.current_config = None
        self.current_x_value = None
    
    def set_current_config(self, config: Dict):
        """设置当前配置"""
        self.current_config = config
        self._update_preview()
    
    def set_current_x(self, x_value: Optional[int]):
        """设置当前选中的 X 值"""
        self.current_x_value = x_value
        if x_value is not None:
            self.current_x_label.config(text=str(x_value))
        else:
            self.current_x_label.config(text="-")
    
    def _save_current(self):
        """保存当前值"""
        if self.current_config is None:
            messagebox.showwarning("警告", "请先选择配置")
            return
        
        self.data_manager.set_value(
            self.current_config['view_type'],
            self.current_config['camera'],
            self.current_config['box_type'],
            self.current_config['direction'],
            self.current_x_value
        )
        
        self._update_preview()
        messagebox.showinfo("成功", "已保存当前标定值")
    
    def _update_preview(self):
        """更新预览"""
        side_config = self.data_manager.generate_side_config()
        highview_config = self.data_manager.generate_highview_config()
        
        preview = f"# 侧面配置 (TRUCK_CABIN_SMASH_CONFIG)\n{side_config}\n\n"
        preview += f"# 俯视配置 (WORK_AREA)\n{highview_config}"
        
        self.preview_text.config(state='normal')
        self.preview_text.delete('1.0', tk.END)
        self.preview_text.insert('1.0', preview)
        self.preview_text.config(state='disabled')
    
    def _copy_side_config(self):
        """复制侧面配置"""
        config_text = self.data_manager.generate_side_config()
        self._copy_to_clipboard(config_text, "侧面配置")
    
    def _copy_highview_config(self):
        """复制俯视配置"""
        config_text = self.data_manager.generate_highview_config()
        self._copy_to_clipboard(config_text, "俯视配置")
    
    def _copy_to_clipboard(self, text: str, name: str):
        """复制到剪贴板"""
        try:
            root = self.frame.winfo_toplevel()
            root.clipboard_clear()
            root.clipboard_append(text)
            root.update()
            messagebox.showinfo("成功", f"已复制{name}到剪贴板")
        except Exception as e:
            messagebox.showerror("错误", f"复制失败: {e}")


class MainWindow:
    """主窗口"""
    
    # 使用说明文本
    HELP_TEXT = """
【集卡防砸标定工具 - 使用说明】

一、操作步骤:
1. 点击「一键创建标定目录」创建标准目录结构
2. 将标定图片放入对应的目录中 (文件名随意)
3. 选择机台、视图类型、相机、箱型等配置
4. 选择根目录后，切换配置会自动加载对应图片
5. 在图片上点击选择边界位置 (显示青色竖线)
6. 点击「保存当前值」记录标定结果
7. 完成后点击「复制配置」获取配置代码

二、目录结构 (图片文件名随意):
- 侧面: {相机}/{箱型}/
  例如: C15(26)/20ft/, C14(25)/40ft/
- 俯视: {相机}/{箱型}/{方向}/
  例如: C8(19)/20ft/left/, C22(38)/40ft/right/

三、配置代码存放位置:
- 侧面配置 -> src/algl_side_safety_package/algl_side_safety_package/configs/
- 俯视配置 -> src/algl_truck_detect_package/algl_truck_detect_package/configs/

四、注意事项:
- 图片分辨率要求:
  * C22(38) 相机: 4K分辨率 (3840x2160)
  * 其他相机: 2K分辨率 (2560x1440)
- 分辨率不正确的图片标定值将置为0
- 每个目录放一张标定图片即可
"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("车头防砸标定工具")
        self.root.minsize(1000, 700)
        # 使用默认样式，不再使用自定义主题
        
        # 设置全屏
        self.root.state('zoomed')  # Windows 全屏
        
        # 设置样式
        self.setup_styles()
        
        # 数据管理器
        self.data_manager = CalibrationDataManager()
        
        # 当前图片是否有效
        self.current_image_valid = False
        
        # 主框架
        main_frame = ttk.Frame(root)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 顶部标题和工具
        self._create_header(main_frame)
        
        # 分隔线
        ttk.Separator(main_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=10, pady=5)
        
        # 左右布局 - 使用 PanedWindow 可调整大小
        paned = ttk.PanedWindow(main_frame, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 左侧：图像查看器
        left_frame = ttk.Frame(paned)
        paned.add(left_frame, weight=3)
        
        self.image_viewer = ImageViewer(left_frame, self.on_point_selected)
        
        # 右侧：控制面板 - 直接使用Frame，不需要滚动（内容不会超出）
        right_frame = ttk.Frame(paned)
        paned.add(right_frame, weight=1)
        
        # 配置面板
        self.config_panel = ConfigPanel(
            right_frame, 
            self.on_config_change, 
            self.on_image_loaded
        )
        
        # 结果面板
        self.result_panel = ResultPanel(right_frame, self.data_manager)
    
    def setup_styles(self):
        """设置样式"""
        style = ttk.Style()
        style.configure('TButton', padding=5)
        style.configure('TLabel', padding=2)
        style.configure('TLabelframe.Label', font=('Arial', 10, 'bold'))
    
    def _create_header(self, parent):
        """创建标题栏"""
        header_frame = ttk.Frame(parent)
        header_frame.pack(fill=tk.X, pady=10, padx=10)
        
        # 标题
        title_label = ttk.Label(header_frame, text="车头防砸标定工具", 
                               font=('Arial', 16, 'bold'))
        title_label.pack(side=tk.LEFT)
        
        ttk.Button(header_frame, text="返回主界面", width=10, command=self.root.destroy).pack(side=tk.RIGHT, padx=5)
        # 帮助按钮 (?)
        help_btn = ttk.Button(header_frame, text="?", width=3, command=self._show_help)
        help_btn.pack(side=tk.RIGHT, padx=5)
        
        # 一键创建目录按钮
        ttk.Button(header_frame, text="一键创建标定目录", 
                  command=self._create_calibration_directory).pack(side=tk.RIGHT, padx=10)
    
    def _show_help(self):
        """显示使用说明"""
        # 创建帮助窗口
        help_window = tk.Toplevel(self.root)
        help_window.title("使用说明")
        help_window.geometry("600x500")
        help_window.transient(self.root)  # 设为主窗口的子窗口
        help_window.grab_set()  # 模态窗口
        
        # 居中显示
        help_window.update_idletasks()
        x = (help_window.winfo_screenwidth() - 600) // 2
        y = (help_window.winfo_screenheight() - 500) // 2
        help_window.geometry(f"+{x}+{y}")
        
        # 文本框
        text_frame = ttk.Frame(help_window, padding=10)
        text_frame.pack(fill=tk.BOTH, expand=True)
        
        text = tk.Text(text_frame, font=('Microsoft YaHei', 10), wrap=tk.WORD,
                      bg='#f5f5f5', relief='flat', padx=10, pady=10)
        text.pack(fill=tk.BOTH, expand=True)
        
        text.insert('1.0', self.HELP_TEXT.strip())
        text.config(state='disabled')
        
        # 关闭按钮
        ttk.Button(help_window, text="关闭", command=help_window.destroy).pack(pady=10)
    
    def _create_calibration_directory(self):
        """创建标定目录"""
        base_path = filedialog.askdirectory(title="选择创建位置")
        if not base_path:
            return
        
        success, result_path = DirectoryCreator.create_directory_structure(base_path)
        if success:
            messagebox.showinfo("成功", 
                f"已创建标定目录结构:\n{result_path}\n\n"
                "目录结构:\n"
                "- {相机}/{箱型}/ (侧面)\n"
                "- {相机}/{箱型}/{方向}/ (俯视)\n\n"
                "请将标定图片放入对应的目录中"
            )
            
            # 自动填入目录
            self.config_panel.dir_entry.delete(0, tk.END)
            self.config_panel.dir_entry.insert(0, result_path)
        else:
            messagebox.showerror("错误", "创建目录失败")
    
    def on_config_change(self, config: Dict):
        """配置变更回调"""
        self.result_panel.set_current_config(config)
        
        # 加载已有的标定值
        x_value = self.data_manager.get_value(
            config['view_type'],
            config['camera'],
            config['box_type'],
            config['direction']
        )
        
        self.image_viewer.set_selected_x(x_value)
        self.result_panel.set_current_x(x_value)
    
    def on_image_loaded(self, image: np.ndarray, is_valid: bool):
        """图片加载回调"""
        self.current_image_valid = is_valid
        self.image_viewer.load_image(image)
        
        # 更新当前配置
        config = self.config_panel.get_current_config()
        self.on_config_change(config)
    
    def on_point_selected(self, x_value: Optional[int]):
        """点选择回调"""
        if not self.current_image_valid and x_value is not None:
            # 图片无效时，提示并使用0
            camera = self.config_panel.current_camera
            expected = "4K标准 (3840x2160)" if camera == 'C22' else "2K标准 (2560x1440)"
            messagebox.showwarning("警告", 
                f"当前图片分辨率不符合{expected}，将使用0作为默认值")
            x_value = 0
        
        self.result_panel.set_current_x(x_value)
        
        # 自动保存当前配置
        config = self.config_panel.get_current_config()
        self.result_panel.set_current_config(config)


def main():
    """主函数"""
    root = tk.Tk()
    
    try:
        root.iconbitmap(default='')
    except:
        pass
    
    app = MainWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
