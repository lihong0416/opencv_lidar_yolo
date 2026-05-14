"""
相机图像处理工具 - 主程序
提供图形化界面用于配置相机参数和处理图像
"""
import sys
import os

# 添加 config_tools 到路径
config_tools_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if config_tools_dir not in sys.path:
    sys.path.insert(0, config_tools_dir)

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import cv2
import numpy as np
from PIL import Image, ImageTk
import json

from image_processor import ImageProcessor
from common import CameraConfigManager, load_image_safe
# 使用默认样式，不再使用自定义主题
# 如果需要颜色值，可以从 common.theme 导入：get_tk_canvas_bg, get_tk_placeholder_fg, get_tk_error_fg
from common.theme import get_tk_canvas_bg, get_tk_placeholder_fg, get_tk_error_fg


class ThumbnailPanel:
    """单个相机缩略图面板"""
    
    def __init__(self, parent, camera_name, position_name, config_manager, image_processor, on_click_callback, on_point_changed_callback=None):
        self.camera_name = camera_name
        self.position_name = position_name
        self.config_manager = config_manager
        self.image_processor = image_processor
        self.on_click_callback = on_click_callback
        self.on_point_changed_callback = on_point_changed_callback  # 选点变化回调
        self.original_image = None
        self.processed_image = None
        self.photo = None
        self.selected_point = None  # 存储选中的点 (x, y)
        
        # 创建框架
        self.frame = ttk.Frame(parent, relief="solid", borderwidth=1)
        self.frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2, pady=2)
        
        # 标题
        title_frame = ttk.Frame(self.frame)
        title_frame.pack(fill=tk.X)
        ttk.Label(title_frame, text=f"{camera_name} ({position_name})", font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=5)
        
        # 清除按钮（右上角）
        self.clear_btn = ttk.Button(title_frame, text="✕", width=2, command=self.clear_image)
        self.clear_btn.pack(side=tk.RIGHT, padx=2)
        self.clear_btn.pack_forget()  # 初始隐藏
        
        # 画布区域
        self.canvas = tk.Canvas(self.frame, bg=get_tk_canvas_bg(), cursor='hand2', height=200)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=2, pady=2)
        
        # 显示"点击上传"提示
        self.placeholder_text = self.canvas.create_text(
            0, 0, text="点击上传图像", fill=get_tk_placeholder_fg(), font=('Arial', 10)
        )
        
        # 绑定事件
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Configure>", self.on_resize)
        
    def on_resize(self, event):
        """窗口大小改变时更新"""
        # 更新占位符位置
        self.canvas.coords(self.placeholder_text, event.width // 2, event.height // 2)
        # 如果有图像，重新显示
        if self.processed_image is not None:
            self.update_thumbnail()
    
    def on_click(self, event):
        """点击事件"""
        if self.processed_image is None:
            # 没有图像时，上传图像
            self.upload_and_process()
        else:
            # 有图像时，放大显示
            self.on_click_callback(self)
    
    def upload_and_process(self):
        """上传并自动处理图像"""
        file_path = filedialog.askopenfilename(
            title=f"选择 {self.camera_name} 图像",
            filetypes=[("图像文件", "*.jpg *.jpeg *.png *.bmp"), ("所有文件", "*.*")]
        )
        
        if not file_path:
            return
            
        try:
            image, err = load_image_safe(file_path)
            if image is None:
                messagebox.showerror("错误", err or "无法读取图像文件")
                return
                
            self.original_image = image
            
            # 去畸变（和 stack_land 中的处理方式一致）
            config = self.config_manager.get_config(self.camera_name)
            if config:
                self.processed_image = self.image_processor.undistort_frame(
                    self.original_image,
                    self.config_manager.get_camera_id(self.camera_name),
                    config.matrix,
                    config.dist_coeffs
                )
            else:
                # 没有配置则显示原图
                self.processed_image = self.original_image.copy()
                messagebox.showwarning("警告", f"未找到 {self.camera_name} 的配置，显示原图")
            
            # 显示缩略图
            self.update_thumbnail()
            
            # 显示清除按钮
            self.clear_btn.pack(side=tk.RIGHT, padx=2)
            
        except Exception as e:
            messagebox.showerror("错误", f"处理图像失败: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def update_thumbnail(self):
        """更新缩略图显示"""
        if self.processed_image is None:
            return
            
        # 隐藏占位符
        self.canvas.itemconfig(self.placeholder_text, state='hidden')
        
        # 获取画布尺寸
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        if canvas_w <= 1 or canvas_h <= 1:
            return
        
        # 计算缩放比例
        h, w = self.processed_image.shape[:2]
        scale = min(canvas_w / w, canvas_h / h) * 0.95
        
        new_w = int(w * scale)
        new_h = int(h * scale)
        
        # 缩放图像
        resized = cv2.resize(self.processed_image, (new_w, new_h))
        
        # 转换为PIL图像
        if len(resized.shape) == 2:
            pil_image = Image.fromarray(resized, mode='L')
        else:
            pil_image = Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        
        self.photo = ImageTk.PhotoImage(image=pil_image)
        
        # 更新画布
        self.canvas.delete("image")
        self.canvas.create_image(canvas_w // 2, canvas_h // 2, image=self.photo, anchor=tk.CENTER, tags="image")
        
        # 如果有选中的点，绘制标记
        if self.selected_point:
            px, py = self.selected_point
            # 转换到缩略图坐标
            thumb_x = int(canvas_w / 2 - new_w / 2 + px * scale)
            thumb_y = int(canvas_h / 2 - new_h / 2 + py * scale)
            self._draw_marker(thumb_x, thumb_y, size=5)
    
    def _draw_marker(self, x, y, size=5):
        """绘制选点标记"""
        self.canvas.delete("marker")
        self.canvas.create_oval(
            x - size, y - size, x + size, y + size,
            outline='red', width=2, tags="marker"
        )
    
    def clear_image(self):
        """清除图像"""
        self.original_image = None
        self.processed_image = None
        self.photo = None
        self.selected_point = None
        
        # 清除画布
        self.canvas.delete("image")
        self.canvas.delete("marker")
        self.canvas.itemconfig(self.placeholder_text, state='normal')
        
        # 隐藏清除按钮
        self.clear_btn.pack_forget()
        
        # 清除图像处理器中的映射缓存
        cam_id = self.config_manager.get_camera_id(self.camera_name)
        if cam_id in self.image_processor.maps:
            del self.image_processor.maps[cam_id]
        
        # 通知配置面板清除对应的坐标
        if self.on_point_changed_callback:
            self.on_point_changed_callback(self.camera_name, None, None)


class FullImageViewer:
    """全屏图像查看器"""
    
    def __init__(self, parent, on_close_callback, on_point_selected_callback):
        self.parent = parent
        self.on_close_callback = on_close_callback
        self.on_point_selected_callback = on_point_selected_callback
        self.current_panel = None
        self.photo = None
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        self.dragging = False
        self.drag_moved = False  # 用于区分点击和拖拽
        self.start_x = 0
        self.start_y = 0
        self.crosshair_img_x = None  # 十字线在图像上的坐标
        self.crosshair_img_y = None
        
        # 创建框架（初始隐藏）
        self.frame = ttk.Frame(parent)
        
        # 顶部工具栏
        toolbar = ttk.Frame(self.frame)
        toolbar.pack(fill=tk.X, pady=2)
        
        self.title_label = ttk.Label(toolbar, text="", font=('Arial', 12, 'bold'))
        self.title_label.pack(side=tk.LEFT, padx=10)
        
        ttk.Button(toolbar, text="← 返回", command=self.close).pack(side=tk.RIGHT, padx=5)
        ttk.Button(toolbar, text="重置缩放", command=self.reset_zoom).pack(side=tk.RIGHT, padx=5)
        ttk.Button(toolbar, text="清除标记", command=self.clear_crosshair).pack(side=tk.RIGHT, padx=5)
        ttk.Button(toolbar, text="确认选点", command=self.confirm_point).pack(side=tk.RIGHT, padx=5)
        
        # 坐标标签（更大更明显）
        self.coord_label = ttk.Label(toolbar, text="坐标: (-, -)", font=('Consolas', 12, 'bold'), foreground=get_tk_error_fg())
        self.coord_label.pack(side=tk.RIGHT, padx=10)
        
        # 画布
        self.canvas = tk.Canvas(self.frame, bg=get_tk_canvas_bg(), cursor='crosshair')
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        # 绑定事件
        self.canvas.bind("<ButtonPress-1>", self.on_press)
        self.canvas.bind("<B1-Motion>", self.on_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_release)
        self.canvas.bind("<MouseWheel>", self.on_wheel)
        self.canvas.bind("<Configure>", self.on_resize)
        self.canvas.bind("<Motion>", self.on_motion)  # 鼠标移动时更新十字线预览
    
    def show(self, panel):
        """显示面板的图像"""
        self.current_panel = panel
        self.scale = 1.0
        self.offset_x = 0
        self.offset_y = 0
        
        # 如果面板已有选中的点，恢复显示
        if panel.selected_point:
            self.crosshair_img_x, self.crosshair_img_y = panel.selected_point
            self.coord_label.config(text=f"坐标: ({self.crosshair_img_x}, {self.crosshair_img_y})")
        else:
            self.crosshair_img_x = None
            self.crosshair_img_y = None
            self.coord_label.config(text="坐标: (-, -)")
        
        self.title_label.config(text=f"{panel.camera_name} ({panel.position_name}) - 点击选点")
        self.frame.pack(fill=tk.BOTH, expand=True)
        self.update_display()
    
    def close(self):
        """关闭查看器"""
        self.frame.pack_forget()
        self.on_close_callback()
    
    def confirm_point(self):
        """确认选中的点"""
        if self.crosshair_img_x is not None and self.crosshair_img_y is not None:
            if self.current_panel:
                self.current_panel.selected_point = (self.crosshair_img_x, self.crosshair_img_y)
                # 通知主窗口更新
                self.on_point_selected_callback(
                    self.current_panel.camera_name,
                    self.crosshair_img_x,
                    self.crosshair_img_y
                )
                messagebox.showinfo("成功", f"已选择坐标: ({self.crosshair_img_x}, {self.crosshair_img_y})")
        else:
            messagebox.showwarning("警告", "请先点击图像选择一个点")
    
    def clear_crosshair(self):
        """清除十字标记"""
        self.crosshair_img_x = None
        self.crosshair_img_y = None
        self.coord_label.config(text="坐标: (-, -)")
        if self.current_panel:
            self.current_panel.selected_point = None
            self.on_point_selected_callback(self.current_panel.camera_name, None, None)
        self.update_display()
    
    def on_resize(self, event):
        """窗口大小改变"""
        if self.current_panel and self.current_panel.processed_image is not None:
            self.update_display()
    
    def on_motion(self, event):
        """鼠标移动时显示实时坐标"""
        if self.current_panel is None or self.current_panel.processed_image is None:
            return
        
        img_x, img_y = self._canvas_to_image_coords(event.x, event.y)
        if img_x is not None:
            self.coord_label.config(text=f"坐标: ({img_x}, {img_y})")
    
    def _canvas_to_image_coords(self, canvas_x, canvas_y):
        """将画布坐标转换为图像坐标"""
        if self.current_panel is None or self.current_panel.processed_image is None:
            return None, None
            
        image = self.current_panel.processed_image
        h, w = image.shape[:2]
        
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        # 计算图像中心位置
        center_x = canvas_w // 2 + self.offset_x
        center_y = canvas_h // 2 + self.offset_y
        
        # 计算点击位置相对于图像的坐标
        rel_x = (canvas_x - center_x) / self.scale
        rel_y = (canvas_y - center_y) / self.scale
        
        img_x = int(w / 2 + rel_x)
        img_y = int(h / 2 + rel_y)
        
        if 0 <= img_x < w and 0 <= img_y < h:
            return img_x, img_y
        return None, None
    
    def _image_to_canvas_coords(self, img_x, img_y):
        """将图像坐标转换为画布坐标"""
        if self.current_panel is None or self.current_panel.processed_image is None:
            return None, None
            
        image = self.current_panel.processed_image
        h, w = image.shape[:2]
        
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        center_x = canvas_w // 2 + self.offset_x
        center_y = canvas_h // 2 + self.offset_y
        
        canvas_x = center_x + (img_x - w / 2) * self.scale
        canvas_y = center_y + (img_y - h / 2) * self.scale
        
        return canvas_x, canvas_y
    
    def update_display(self):
        """更新显示"""
        if self.current_panel is None or self.current_panel.processed_image is None:
            return
            
        image = self.current_panel.processed_image
        h, w = image.shape[:2]
        
        # 获取画布尺寸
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
        resized = cv2.resize(image, (display_w, display_h))
        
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
        
        # 绘制选中点的十字标记
        if self.crosshair_img_x is not None and self.crosshair_img_y is not None:
            self._draw_crosshair(self.crosshair_img_x, self.crosshair_img_y)
    
    def _draw_crosshair(self, img_x, img_y):
        """在图像上绘制十字标记"""
        canvas_x, canvas_y = self._image_to_canvas_coords(img_x, img_y)
        if canvas_x is None:
            return
        
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        
        # 绘制红色十字线（贯穿整个画布）
        self.canvas.create_line(0, canvas_y, canvas_w, canvas_y, fill='#FF0000', width=1, tags="crosshair")
        self.canvas.create_line(canvas_x, 0, canvas_x, canvas_h, fill='#FF0000', width=1, tags="crosshair")
        
        # 绘制坐标文字
        self.canvas.create_text(
            canvas_x + 15, canvas_y - 15,
            text=f"({img_x}, {img_y})",
            fill='#FFFF00', font=('Consolas', 10, 'bold'),
            anchor=tk.SW, tags="crosshair"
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
        self.drag_moved = False  # 重置拖拽标记
    
    def on_drag(self, event):
        """拖拽"""
        if not self.dragging:
            return
        dx = event.x - self.start_x
        dy = event.y - self.start_y
        
        # 如果移动超过阈值，认为是拖拽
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
        
        # 如果没有拖拽（是点击），则选点
        if not self.drag_moved:
            self._select_point(event)
    
    def _select_point(self, event):
        """选择点"""
        img_x, img_y = self._canvas_to_image_coords(event.x, event.y)
        if img_x is not None:
            self.crosshair_img_x = img_x
            self.crosshair_img_y = img_y
            self.coord_label.config(text=f"坐标: ({img_x}, {img_y})")
            self.update_display()
    
    def on_wheel(self, event):
        """滚轮缩放"""
        if self.current_panel is None:
            return
            
        if event.delta > 0:
            factor = 1.1
        else:
            factor = 0.9
            
        new_scale = self.scale * factor
        new_scale = max(0.1, min(10.0, new_scale))
        
        self.scale = new_scale
        self.update_display()


class CompactConfigPanel:
    """紧凑的配置面板"""
    
    def __init__(self, parent, config_manager):
        self.config_manager = config_manager
        self.entries = {}
        self.expanded = False
        
        # 主框架
        self.frame = ttk.Frame(parent)
        self.frame.pack(fill=tk.X, padx=5, pady=5)
        
        # 标题栏（可折叠）
        header = ttk.Frame(self.frame)
        header.pack(fill=tk.X)
        
        self.toggle_btn = ttk.Button(header, text="▶ 相机参数配置", width=20, command=self.toggle_expand)
        self.toggle_btn.pack(side=tk.LEFT)
        
        # 配置内容框架（初始隐藏）
        self.content_frame = ttk.Frame(self.frame)
        
        # 创建相机配置（紧凑布局）
        self.create_compact_config()
    
    def toggle_expand(self):
        """切换展开/折叠"""
        self.expanded = not self.expanded
        if self.expanded:
            self.toggle_btn.config(text="▼ 相机参数配置")
            self.content_frame.pack(fill=tk.X, pady=5)
        else:
            self.toggle_btn.config(text="▶ 相机参数配置")
            self.content_frame.pack_forget()
    
    def create_compact_config(self):
        """创建紧凑配置界面"""
        # 按钮区域
        btn_frame = ttk.Frame(self.content_frame)
        btn_frame.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(btn_frame, text="保存配置", width=10, command=self.save_config).pack(side=tk.LEFT, padx=2)
        ttk.Button(btn_frame, text="重载配置", width=10, command=self.reload_config).pack(side=tk.LEFT, padx=2)
        
        notebook = ttk.Notebook(self.content_frame)
        notebook.pack(fill=tk.X)
        
        cameras = [('C4', '左下'), ('C5', '右下'), ('C6', '右上'), ('C7', '左上')]
        
        for camera, pos in cameras:
            tab = ttk.Frame(notebook, padding=5)
            notebook.add(tab, text=f"{camera}")
            
            entries = {}
            
            # 内参矩阵（3行紧凑显示）
            ttk.Label(tab, text="内参矩阵:", font=('Arial', 8)).grid(row=0, column=0, sticky='w')
            matrix_entries = []
            for i in range(3):
                row_frame = ttk.Frame(tab)
                row_frame.grid(row=i+1, column=0, columnspan=6, sticky='w', pady=1)
                row_entries = []
                for j in range(3):
                    e = ttk.Entry(row_frame, width=14, font=('Consolas', 8))
                    e.pack(side=tk.LEFT, padx=1)
                    row_entries.append(e)
                matrix_entries.append(row_entries)
            entries['matrix'] = matrix_entries
            
            # 畸变系数（1行）
            ttk.Label(tab, text="畸变系数:", font=('Arial', 8)).grid(row=4, column=0, sticky='w', pady=(5,0))
            dist_frame = ttk.Frame(tab)
            dist_frame.grid(row=5, column=0, columnspan=6, sticky='w', pady=1)
            dist_entries = []
            for i in range(5):
                e = ttk.Entry(dist_frame, width=14, font=('Consolas', 8))
                e.pack(side=tk.LEFT, padx=1)
                dist_entries.append(e)
            entries['dist_coeffs'] = dist_entries
            
            self.entries[camera] = entries
        
        # 加载当前配置
        self.load_current_config()
    
    def load_current_config(self):
        """加载当前配置到界面"""
        for camera_name in ['C4', 'C5', 'C6', 'C7']:
            config = self.config_manager.get_config(camera_name)
            if config and camera_name in self.entries:
                for i in range(3):
                    for j in range(3):
                        self.entries[camera_name]['matrix'][i][j].delete(0, tk.END)
                        self.entries[camera_name]['matrix'][i][j].insert(0, f"{config.matrix[i, j]:.6e}")
                
                # 确保 dist_coeffs 正确处理
                dist = config.dist_coeffs
                if dist.ndim == 1:
                    dist = dist.reshape(1, -1)
                for i in range(min(5, dist.shape[1])):
                    self.entries[camera_name]['dist_coeffs'][i].delete(0, tk.END)
                    self.entries[camera_name]['dist_coeffs'][i].insert(0, f"{dist[0, i]:.6e}")
    
    def save_config(self):
        """保存配置到 camera_config.py"""
        try:
            # 先更新内存中的配置
            for camera_name in ['C4', 'C5', 'C6', 'C7']:
                matrix = np.zeros((3, 3), dtype=np.float32)
                for i in range(3):
                    for j in range(3):
                        matrix[i, j] = float(self.entries[camera_name]['matrix'][i][j].get())
                
                dist_coeffs = np.zeros((1, 5), dtype=np.float32)
                for i in range(5):
                    dist_coeffs[0, i] = float(self.entries[camera_name]['dist_coeffs'][i].get())
                
                self.config_manager.update_config(camera_name, matrix, dist_coeffs)
            
            # 保存到文件
            if self.config_manager.save_to_file():
                messagebox.showinfo("成功", f"配置已保存到: {self.config_manager.config_file}")
            else:
                messagebox.showerror("错误", "保存配置失败")
                
        except ValueError as e:
            messagebox.showerror("错误", f"配置格式错误: {str(e)}")
        except Exception as e:
            messagebox.showerror("错误", f"保存配置失败: {str(e)}")
    
    def reload_config(self):
        """重新加载配置文件"""
        self.config_manager.reload()
        self.load_current_config()
        messagebox.showinfo("成功", "已重新加载配置")


class SelectedPointsPanel:
    """已选择点的显示面板"""
    
    # 相机位置映射
    CAMERA_POSITION_MAP = {
        'C7': 'LU',  # 左上
        'C6': 'RU',  # 右上
        'C4': 'LD',  # 左下
        'C5': 'RD',  # 右下
    }
    
    def __init__(self, parent):
        self.points = {
            'C4': None,  # 左下 (LD)
            'C5': None,  # 右下 (RD)
            'C6': None,  # 右上 (RU)
            'C7': None,  # 左上 (LU)
        }
        self.labels = {}
        self.expanded = True
        
        # 主框架
        self.frame = ttk.Frame(parent)
        self.frame.pack(fill=tk.X, padx=5, pady=5)
        
        # 标题栏（可折叠）
        header = ttk.Frame(self.frame)
        header.pack(fill=tk.X)
        
        self.toggle_btn = ttk.Button(header, text="▼ 已选择的点", width=20, command=self.toggle_expand)
        self.toggle_btn.pack(side=tk.LEFT)
        
        # 复制按钮
        ttk.Button(header, text="复制配置", width=10, command=self.copy_config).pack(side=tk.RIGHT, padx=2)
        
        # 内容框架
        self.content_frame = ttk.Frame(self.frame)
        self.content_frame.pack(fill=tk.X, pady=5)
        
        # 创建标签显示
        self.create_point_labels()
    
    def toggle_expand(self):
        """切换展开/折叠"""
        self.expanded = not self.expanded
        if self.expanded:
            self.toggle_btn.config(text="▼ 已选择的点")
            self.content_frame.pack(fill=tk.X, pady=5)
        else:
            self.toggle_btn.config(text="▶ 已选择的点")
            self.content_frame.pack_forget()
    
    def create_point_labels(self):
        """创建坐标标签"""
        # 2x2 布局
        cameras = [
            ('C7', '左上 (LU)', 0, 0),
            ('C6', '右上 (RU)', 0, 1),
            ('C4', '左下 (LD)', 1, 0),
            ('C5', '右下 (RD)', 1, 1),
        ]
        
        for camera, name, row, col in cameras:
            frame = ttk.Frame(self.content_frame, relief="groove", borderwidth=1)
            frame.grid(row=row, column=col, padx=5, pady=2, sticky='ew')
            
            ttk.Label(frame, text=f"{name}:", font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=5)
            label = ttk.Label(frame, text="未选择", font=('Consolas', 9), foreground='gray')
            label.pack(side=tk.LEFT, padx=5)
            
            self.labels[camera] = label
        
        # 让列平均分配
        self.content_frame.columnconfigure(0, weight=1)
        self.content_frame.columnconfigure(1, weight=1)
    
    def update_point(self, camera_name, x, y):
        """更新某个相机的选点"""
        if camera_name in self.labels:
            if x is not None and y is not None:
                self.points[camera_name] = (x, y)
                self.labels[camera_name].config(text=f"[{x}, {y}]", foreground='green')
            else:
                self.points[camera_name] = None
                self.labels[camera_name].config(text="未选择", foreground='gray')
    
    def copy_config(self):
        """复制配置到剪贴板"""
        lines = []
        
        # 按照目标格式输出
        # 'FIXED_LU_CAMERA': [1026, 429],
        # 'FIXED_LD_CAMERA': [1028, 669], 
        # 'FIXED_RU_CAMERA': [933, 424],
        # 'FIXED_RD_CAMERA': [956, 615],
        
        order = [
            ('C7', 'LU'),  # 左上
            ('C4', 'LD'),  # 左下
            ('C6', 'RU'),  # 右上
            ('C5', 'RD'),  # 右下
        ]
        
        for camera, pos in order:
            point = self.points.get(camera)
            if point:
                lines.append(f"            'FIXED_{pos}_CAMERA': [{point[0]}, {point[1]}],")
            else:
                lines.append(f"            'FIXED_{pos}_CAMERA': [0, 0],  # 未选择")
        
        config_text = "\n".join(lines)
        
        # 复制到剪贴板
        try:
            import tkinter as tk
            root = self.frame.winfo_toplevel()
            root.clipboard_clear()
            root.clipboard_append(config_text)
            root.update()  # 确保剪贴板更新
            messagebox.showinfo("成功", f"已复制到剪贴板:\n\n{config_text}")
        except Exception as e:
            messagebox.showerror("错误", f"复制失败: {e}")
    
    def get_points_dict(self):
        """获取所有点的字典"""
        return self.points.copy()


class MainWindow:
    """主窗口"""
    
    def __init__(self, root):
        self.root = root
        self.root.title("着箱标定工具")
        self.root.geometry("1000x800")
        # 使用默认样式，不再使用自定义主题
        
        # 创建配置管理器和图像处理器
        self.config_manager = CameraConfigManager()
        self.image_processor = ImageProcessor()
        
        # 主框架
        main_frame = ttk.Frame(root)
        main_frame.pack(fill=tk.BOTH, expand=True)
        
        # 顶部：设备选择面板
        self.create_device_selector(main_frame)
        
        # 分隔线
        ttk.Separator(main_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=5, pady=2)
        
        # 相机参数配置面板
        self.config_panel = CompactConfigPanel(main_frame, self.config_manager)
        
        # 分隔线
        ttk.Separator(main_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=5, pady=2)
        
        # 已选择点的面板
        self.selected_points_panel = SelectedPointsPanel(main_frame)
        
        # 分隔线
        ttk.Separator(main_frame, orient=tk.HORIZONTAL).pack(fill=tk.X, padx=5, pady=2)
        
        # 图像面板容器
        self.image_container = ttk.Frame(main_frame)
        self.image_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # 缩略图网格框架
        self.thumbnail_frame = ttk.Frame(self.image_container)
        self.thumbnail_frame.pack(fill=tk.BOTH, expand=True)
        
        # 全屏查看器（初始隐藏）
        self.full_viewer = FullImageViewer(
            self.image_container, 
            self.show_thumbnails,
            self.on_point_selected
        )
        
        # 创建2x2缩略图布局
        self.panels = {}
        self.create_thumbnail_grid()
    
    def create_device_selector(self, parent):
        """创建设备选择器"""
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, padx=5, pady=5)
        
        ttk.Button(frame, text="返回主界面", width=10, command=self.root.destroy).pack(side=tk.RIGHT, padx=5)
        ttk.Label(frame, text="设备编号:", font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=(0, 5))
        
        # 下拉列表
        self.device_var = tk.StringVar()
        devices = self.config_manager.get_available_devices()
        
        self.device_combo = ttk.Combobox(
            frame, 
            textvariable=self.device_var,
            values=devices,
            state='readonly',
            width=10,
            font=('Arial', 10)
        )
        self.device_combo.pack(side=tk.LEFT, padx=5)
        
        # 设置当前选中的设备，并初始化加载配置（避免 stackland 参数未初始化需“切两下”才正常）
        if self.config_manager.current_device:
            self.device_var.set(self.config_manager.current_device)
        elif devices:
            initial_device = devices[0]
            self.device_var.set(initial_device)
            self.config_manager.switch_device(initial_device)
        
        # 绑定选择变化事件
        self.device_combo.bind('<<ComboboxSelected>>', self.on_device_changed)
        
        # 显示当前配置文件路径
        self.config_path_label = ttk.Label(
            frame, 
            text=f"配置文件: {os.path.basename(self.config_manager.config_file) if self.config_manager.config_file else '无'}",
            font=('Arial', 9),
            foreground='gray'
        )
        self.config_path_label.pack(side=tk.LEFT, padx=10)
    
    def on_device_changed(self, event=None):
        """设备选择变化时的回调"""
        device_id = self.device_var.get()
        if device_id and device_id != self.config_manager.current_device:
            # 切换设备
            if self.config_manager.switch_device(device_id):
                # 更新配置文件路径标签
                self.config_path_label.config(
                    text=f"配置文件: {os.path.basename(self.config_manager.config_file)}"
                )
                # 刷新配置面板
                self.config_panel.load_current_config()
                # 清除图像处理器的缓存映射（因为畸变参数可能变了）
                self.image_processor.clear_maps()
                # 清除所有已加载的图像
                self.clear_all_images()
                messagebox.showinfo("成功", f"已切换到设备 {device_id}")
    
    def clear_all_images(self):
        """清除所有面板的图像"""
        for panel in self.panels.values():
            panel.clear_image()
    
    def create_thumbnail_grid(self):
        """创建2x2缩略图网格"""
        # 配置信息：相机名、位置、布局位置
        cameras = [
            ('C7', '左上', 0, 0),
            ('C6', '右上', 0, 1),
            ('C4', '左下', 1, 0),
            ('C5', '右下', 1, 1),
        ]
        
        # 第一行
        row1 = ttk.Frame(self.thumbnail_frame)
        row1.pack(fill=tk.BOTH, expand=True)
        
        # 第二行
        row2 = ttk.Frame(self.thumbnail_frame)
        row2.pack(fill=tk.BOTH, expand=True)
        
        for i, (camera, position, r, c) in enumerate(cameras):
            parent = row1 if r == 0 else row2
            panel = ThumbnailPanel(
                parent, camera, position,
                self.config_manager, self.image_processor,
                self.on_thumbnail_click,
                self.on_point_selected  # 传递选点回调，清除图像时也会调用
            )
            self.panels[camera] = panel
    
    def on_thumbnail_click(self, panel):
        """缩略图被点击"""
        self.thumbnail_frame.pack_forget()
        self.full_viewer.show(panel)
    
    def show_thumbnails(self):
        """显示缩略图网格"""
        self.thumbnail_frame.pack(fill=tk.BOTH, expand=True)
        # 刷新所有缩略图
        for panel in self.panels.values():
            if panel.processed_image is not None:
                panel.update_thumbnail()
    
    def on_point_selected(self, camera_name, x, y):
        """当选点时更新面板"""
        self.selected_points_panel.update_point(camera_name, x, y)


def main():
    """主函数"""
    root = tk.Tk()
    app = MainWindow(root)
    root.mainloop()


if __name__ == "__main__":
    main()
