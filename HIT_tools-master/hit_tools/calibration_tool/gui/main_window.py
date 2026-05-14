"""
PyQt5 GUI主界面
雷达标定工具 v2.0
"""

import sys
import os
import numpy as np
from typing import Optional
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QLineEdit, QPushButton, QFileDialog,
    QTabWidget, QTextEdit, QSpinBox, QDoubleSpinBox, QCheckBox,
    QComboBox, QMessageBox, QProgressBar, QSplitter, QFrame,
    QScrollArea, QGridLayout, QToolBox, QSizePolicy, QStatusBar
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal
from PyQt5.QtGui import QFont, QColor, QPalette

# 添加父目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.lvx_converter import LvxConverter, LvxFrame
from core.calibrator import GroundCalibrator, CalibrationParams, CalibrationResult
from core.detector import ObstacleDetector, DetectionParams, DetectionResult
import open3d as o3d


class CollapsibleBox(QWidget):
    """可折叠的面板"""
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        
        self.toggle_button = QPushButton(f"▼ {title}")
        self.toggle_button.setCheckable(True)
        self.toggle_button.setChecked(True)
        # 使用默认样式
        self.toggle_button.clicked.connect(self._toggle)
        
        self.content_widget = QWidget()
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(5, 5, 5, 5)
        
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.toggle_button)
        layout.addWidget(self.content_widget)
        
        self._title = title
        
    def _toggle(self):
        checked = self.toggle_button.isChecked()
        self.content_widget.setVisible(checked)
        arrow = "▼" if checked else "▶"
        self.toggle_button.setText(f"{arrow} {self._title}")
    
    def addWidget(self, widget):
        self.content_layout.addWidget(widget)
    
    def addLayout(self, layout):
        self.content_layout.addLayout(layout)


class MainWindow(QMainWindow):
    """主窗口"""
    
    def __init__(self):
        super().__init__()
        self.setWindowTitle("大车防撞雷达标定工具")
        self.setMinimumSize(1100, 750)
        
        # 设置应用程序在主窗口关闭时退出
        self.setAttribute(Qt.WA_DeleteOnClose, True)
        
        # 核心组件
        self.converter = LvxConverter()
        self.calibrator = GroundCalibrator()
        self.detector = ObstacleDetector()
        
        # 数据
        self.current_frame: Optional[LvxFrame] = None
        self.current_pcd = None
        self.calibration_result: Optional[CalibrationResult] = None
        self.detection_result: Optional[DetectionResult] = None
        
        # 设备ID
        self.device_id = 0
        
        # 预览窗口状态标志
        self._preview_window_open = False
        
        # 记住上次选择的文件目录
        self.last_file_dir = os.path.expanduser("~")
        
        self._init_ui()
        self._connect_signals()
        self._apply_style()
        
    def _apply_style(self):
        """应用默认样式（使用 PyQt5 默认配色）"""
        # 使用 PyQt5 默认样式，不设置自定义样式表
        pass
        
    def _init_ui(self):
        """初始化UI"""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(10)
        
        # ====== 左侧：参数面板 ======
        left_panel = QWidget()
        left_panel.setFixedWidth(350)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(5, 5, 5, 5)
        left_layout.setSpacing(5)
        
        # 文件选择（可折叠）
        file_box = CollapsibleBox("文件加载")
        self._create_file_panel(file_box)
        left_layout.addWidget(file_box)
        
        # Step1参数（可折叠）
        step1_box = CollapsibleBox("地面标定参数")
        self._create_step1_panel(step1_box)
        left_layout.addWidget(step1_box)
        
        # Step2参数（可折叠）
        step2_box = CollapsibleBox("偏航角校正参数")
        self._create_step2_panel(step2_box)
        left_layout.addWidget(step2_box)
        
        # 检测参数（可折叠）
        detect_box = CollapsibleBox("障碍物检测区域参数")
        self._create_detection_panel(detect_box)
        left_layout.addWidget(detect_box)
        
        # 配置导出（可折叠）
        export_box = CollapsibleBox("配置导出")
        self._create_export_panel(export_box)
        left_layout.addWidget(export_box)
        
        left_layout.addStretch()
        
        # ====== 右侧：主操作区 ======
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(5, 5, 5, 5)
        
        # 主要操作按钮区
        action_frame = QFrame()
        # 使用默认样式
        action_layout = QVBoxLayout(action_frame)
        
        # 一键执行
        self.btn_run_all = QPushButton("▶ 一键执行全流程")
        self.btn_run_all.setEnabled(False)
        self.btn_run_all.setMinimumHeight(45)
        # 使用默认样式
        action_layout.addWidget(self.btn_run_all)
        
        # 分步执行按钮
        step_btn_layout = QHBoxLayout()
        self.btn_step1 = QPushButton("地面标定")
        self.btn_step1.setEnabled(False)
        self.btn_step1.setToolTip("地面标定")
        step_btn_layout.addWidget(self.btn_step1)
        
        self.btn_step2 = QPushButton("偏航角校正")
        self.btn_step2.setEnabled(False)
        self.btn_step2.setToolTip("偏航角校正")
        step_btn_layout.addWidget(self.btn_step2)
        
        self.btn_detect = QPushButton("障碍物检测")
        self.btn_detect.setEnabled(False)
        self.btn_detect.setToolTip("障碍物检测")
        step_btn_layout.addWidget(self.btn_detect)
        action_layout.addLayout(step_btn_layout)
        
        # 可视化按钮
        vis_layout = QHBoxLayout()
        self.btn_visualize_raw = QPushButton("🔍 原始点云")
        self.btn_visualize_raw.setEnabled(False)
        vis_layout.addWidget(self.btn_visualize_raw)
        
        self.btn_visualize_calib = QPushButton("🔍 标定结果")
        self.btn_visualize_calib.setEnabled(False)
        vis_layout.addWidget(self.btn_visualize_calib)
        
        self.btn_visualize_detect = QPushButton("🔍 检测结果")
        self.btn_visualize_detect.setEnabled(False)
        vis_layout.addWidget(self.btn_visualize_detect)
        action_layout.addLayout(vis_layout)
        
        right_layout.addWidget(action_frame)
        
        # 进度条
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        # 使用默认样式
        right_layout.addWidget(self.progress_bar)
        
        # 标签页
        tabs = QTabWidget()
        
        # 日志标签（默认显示）
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Consolas", 10))
        self.log_text.setPlaceholderText("操作日志将显示在这里...")
        tabs.addTab(self.log_text, "日志")
        
        # 结果标签
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setFont(QFont("Consolas", 10))
        self.result_text.setPlaceholderText("标定结果将显示在这里...")
        tabs.addTab(self.result_text, "标定结果")
        
        # 配置导出标签
        self.config_text = QTextEdit()
        self.config_text.setReadOnly(True)
        self.config_text.setFont(QFont("Consolas", 10))
        self.config_text.setPlaceholderText("生成的配置将显示在这里...")
        tabs.addTab(self.config_text, "配置输出")
        
        right_layout.addWidget(tabs, 1)
        
        # 添加到主布局
        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, 1)
        
        # 状态栏
        self.statusBar().showMessage("就绪 - 请加载LVX或PCD文件")
        
    def _create_file_panel(self, parent: CollapsibleBox):
        """创建文件选择面板：选择一个文件（PCD 或 LVX），根据扩展名显示「加载」或「转换并加载」。"""
        try:
            import config_loader
            default_frames = config_loader.get_lvx_merge_frames()
        except Exception:
            default_frames = 20
        
        # 单一路径
        file_layout = QHBoxLayout()
        self.file_path_edit = QLineEdit()
        self.file_path_edit.setPlaceholderText("选择 PCD 或 LVX 文件...")
        self.file_path_edit.textChanged.connect(self._on_file_path_changed)
        file_layout.addWidget(self.file_path_edit)
        self.btn_browse_file = QPushButton("...")
        self.btn_browse_file.setFixedWidth(30)
        file_layout.addWidget(self.btn_browse_file)
        parent.addLayout(file_layout)
        
        # 叠加帧数（LVX 时使用，默认从 common/config 读取）
        frame_layout = QHBoxLayout()
        frame_layout.addWidget(QLabel("叠加帧数:"))
        self.frame_num_spin = QSpinBox()
        self.frame_num_spin.setRange(1, 100)
        self.frame_num_spin.setValue(default_frames)
        self.frame_num_spin.setFixedWidth(60)
        self.frame_num_spin.setToolTip("LVX 转换时合并的帧数，默认来自 common/config/calibration_tool_config.json")
        frame_layout.addWidget(self.frame_num_spin)
        frame_layout.addStretch()
        parent.addLayout(frame_layout)
        
        # 统一加载按钮：PCD 时为「加载PCD」，LVX 时为「转换并加载」
        self.btn_load_file = QPushButton("加载PCD")
        self.btn_load_file.setEnabled(False)
        parent.addWidget(self.btn_load_file)
    
    def _create_step1_panel(self, parent: CollapsibleBox):
        """创建Step1参数面板"""
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        
        row = 0
        grid.addWidget(QLabel("距离阈值:"), row, 0)
        self.distance_threshold_spin = QDoubleSpinBox()
        self.distance_threshold_spin.setRange(0.01, 1.0)
        self.distance_threshold_spin.setSingleStep(0.01)
        self.distance_threshold_spin.setValue(0.1)
        self.distance_threshold_spin.setDecimals(3)
        grid.addWidget(self.distance_threshold_spin, row, 1)
        
        row += 1
        grid.addWidget(QLabel("X偏移:"), row, 0)
        self.x_offset_spin = QDoubleSpinBox()
        self.x_offset_spin.setRange(-5.0, 5.0)
        self.x_offset_spin.setSingleStep(0.01)
        self.x_offset_spin.setValue(-0.4)
        self.x_offset_spin.setDecimals(4)
        grid.addWidget(self.x_offset_spin, row, 1)
        
        row += 1
        grid.addWidget(QLabel("Y偏移:"), row, 0)
        self.y_offset_spin = QDoubleSpinBox()
        self.y_offset_spin.setRange(-5.0, 5.0)
        self.y_offset_spin.setSingleStep(0.01)
        self.y_offset_spin.setValue(0.0)
        self.y_offset_spin.setDecimals(4)
        grid.addWidget(self.y_offset_spin, row, 1)
        
        row += 1
        grid.addWidget(QLabel("Z偏移:"), row, 0)
        self.z_offset_spin = QDoubleSpinBox()
        self.z_offset_spin.setRange(-5.0, 5.0)
        self.z_offset_spin.setSingleStep(0.01)
        self.z_offset_spin.setValue(0.0)
        self.z_offset_spin.setDecimals(4)
        grid.addWidget(self.z_offset_spin, row, 1)
        
        # 隐藏的高级参数
        self.ransac_n_spin = QSpinBox()
        self.ransac_n_spin.setValue(20)
        self.num_iterations_spin = QSpinBox()
        self.num_iterations_spin.setValue(1000)
        
        parent.addLayout(grid)
    
    def _create_step2_panel(self, parent: CollapsibleBox):
        """创建Step2参数面板"""
        grid = QGridLayout()
        
        row = 0
        grid.addWidget(QLabel("偏航角(°):"), row, 0)
        self.yaw_deg_spin = QDoubleSpinBox()
        self.yaw_deg_spin.setRange(-180.0, 180.0)
        self.yaw_deg_spin.setSingleStep(0.1)
        self.yaw_deg_spin.setValue(0.0)
        self.yaw_deg_spin.setDecimals(2)
        grid.addWidget(self.yaw_deg_spin, row, 1)
        
        row += 1
        self.auto_yaw_check = QCheckBox("自动检测车道线")
        grid.addWidget(self.auto_yaw_check, row, 0, 1, 2)
        
        row += 1
        grid.addWidget(QLabel("反射率阈值:"), row, 0)
        self.reflectivity_threshold_spin = QSpinBox()
        self.reflectivity_threshold_spin.setRange(0, 255)
        self.reflectivity_threshold_spin.setValue(100)
        grid.addWidget(self.reflectivity_threshold_spin, row, 1)
        
        # 隐藏的车道线参数
        self.lane_x_min_spin = QDoubleSpinBox()
        self.lane_x_min_spin.setValue(1.0)
        self.lane_x_max_spin = QDoubleSpinBox()
        self.lane_x_max_spin.setValue(2.0)
        
        parent.addLayout(grid)
    
    def _create_detection_panel(self, parent: CollapsibleBox):
        """创建检测参数面板"""
        grid = QGridLayout()
        
        row = 0
        grid.addWidget(QLabel("X范围:"), row, 0)
        x_layout = QHBoxLayout()
        self.roi_x_min_spin = QDoubleSpinBox()
        self.roi_x_min_spin.setRange(0, 50)
        self.roi_x_min_spin.setValue(0.2)
        self.roi_x_min_spin.setMinimumWidth(70)
        self.roi_x_min_spin.setDecimals(2)
        x_layout.addWidget(self.roi_x_min_spin)
        x_layout.addWidget(QLabel("~"))
        self.roi_x_max_spin = QDoubleSpinBox()
        self.roi_x_max_spin.setRange(0, 50)
        self.roi_x_max_spin.setValue(25.0)
        self.roi_x_max_spin.setMinimumWidth(70)
        self.roi_x_max_spin.setDecimals(2)
        x_layout.addWidget(self.roi_x_max_spin)
        grid.addLayout(x_layout, row, 1)
        
        row += 1
        grid.addWidget(QLabel("Y范围:"), row, 0)
        y_layout = QHBoxLayout()
        self.roi_y1_spin = QDoubleSpinBox()
        self.roi_y1_spin.setRange(-10, 10)
        self.roi_y1_spin.setValue(-1.0)
        self.roi_y1_spin.setMinimumWidth(70)
        self.roi_y1_spin.setDecimals(2)
        y_layout.addWidget(self.roi_y1_spin)
        y_layout.addWidget(QLabel("~"))
        self.roi_y2_spin = QDoubleSpinBox()
        self.roi_y2_spin.setRange(-10, 10)
        self.roi_y2_spin.setValue(1.0)
        self.roi_y2_spin.setMinimumWidth(70)
        self.roi_y2_spin.setDecimals(2)
        y_layout.addWidget(self.roi_y2_spin)
        grid.addLayout(y_layout, row, 1)
        
        row += 1
        grid.addWidget(QLabel("Z最小:"), row, 0)
        self.roi_z_min_spin = QDoubleSpinBox()
        self.roi_z_min_spin.setRange(0, 5)
        self.roi_z_min_spin.setValue(0.1)
        self.roi_z_min_spin.setDecimals(2)
        grid.addWidget(self.roi_z_min_spin, row, 1)
        
        # 区域阈值说明（固定值）
        row += 1
        zone_label = QLabel("检测区域: 停止区<5m(红) 减速区<15m(橙)")
        # 使用默认样式
        grid.addWidget(zone_label, row, 0, 1, 2)
        
        # 隐藏的高级参数
        self.front_x_threshold_spin = QDoubleSpinBox()
        self.front_x_threshold_spin.setValue(3.0)
        self.front_z_threshold_spin = QDoubleSpinBox()
        self.front_z_threshold_spin.setValue(0.2)
        self.split_x_spin = QDoubleSpinBox()
        self.split_x_spin.setValue(0.6)
        self.left_nb_points_spin = QSpinBox()
        self.left_nb_points_spin.setValue(10)
        self.left_radius_spin = QDoubleSpinBox()
        self.left_radius_spin.setValue(0.05)
        self.right_nb_points_spin = QSpinBox()
        self.right_nb_points_spin.setValue(5)
        self.right_radius_spin = QDoubleSpinBox()
        self.right_radius_spin.setValue(0.1)
        self.obstacle_z_min_spin = QDoubleSpinBox()
        self.obstacle_z_min_spin.setValue(0.3)
        
        parent.addLayout(grid)
    
    def _create_export_panel(self, parent: CollapsibleBox):
        """创建配置导出面板"""
        # 加载设备映射
        try:
            from common.device_mapping import get_all_id_to_name, load_device_mapping
            load_device_mapping()
            device_mapping = get_all_id_to_name()
        except Exception:
            device_mapping = {}
        
        # 只显示大车防撞的雷达设备：10, 11, 36, 37
        gantry_lidar_ids = ['10', '11', '36', '37']
        lidar_devices = {}
        for dev_id in gantry_lidar_ids:
            if dev_id in device_mapping:
                lidar_devices[dev_id] = device_mapping[dev_id]
            else:
                # 如果映射表中没有，使用默认名称
                lidar_devices[dev_id] = f'L{dev_id}'
        
        layout = QHBoxLayout()
        layout.addWidget(QLabel("设备:"))
        
        # 使用下拉框替代SpinBox
        self.device_id_combo = QComboBox()
        self.device_id_combo.setFixedWidth(150)
        
        # 添加设备选项：设备名(设备ID)
        device_options = []
        self.device_id_to_display = {}  # 存储ID到显示文本的映射
        
        # 按ID排序
        sorted_ids = sorted(gantry_lidar_ids, key=lambda x: int(x) if x.isdigit() else 999)
        for dev_id in sorted_ids:
            dev_name = lidar_devices.get(dev_id, f'L{dev_id}')
            display_text = f"{dev_name}({dev_id})"
            device_options.append(display_text)
            self.device_id_to_display[dev_id] = display_text
        
        # 如果没有映射，使用默认值
        if not device_options:
            device_options = [f"L10(10)", "L11(11)", "L36(36)", "L37(37)"]
            for dev_id in gantry_lidar_ids:
                self.device_id_to_display[dev_id] = f"L{dev_id}({dev_id})"
        
        self.device_id_combo.addItems(device_options)
        layout.addWidget(self.device_id_combo)
        
        self.btn_generate_config = QPushButton("生成")
        self.btn_generate_config.setEnabled(False)
        layout.addWidget(self.btn_generate_config)
        
        self.btn_copy_config = QPushButton("复制")
        self.btn_copy_config.setEnabled(False)
        layout.addWidget(self.btn_copy_config)
        
        parent.addLayout(layout)
        
    def _connect_signals(self):
        """连接信号"""
        # 文件操作（统一：选文件 + 一个加载/转换并加载按钮）
        self.btn_browse_file.clicked.connect(self._browse_file)
        self.btn_load_file.clicked.connect(self._load_or_convert_file)
        
        # 标定操作
        self.btn_step1.clicked.connect(self._run_step1)
        self.btn_step2.clicked.connect(self._run_step2)
        self.btn_detect.clicked.connect(self._run_detection)
        self.btn_run_all.clicked.connect(self._run_all)
        
        # 可视化
        self.btn_visualize_raw.clicked.connect(self._visualize_raw)
        self.btn_visualize_calib.clicked.connect(self._visualize_calib)
        self.btn_visualize_detect.clicked.connect(self._visualize_detect)
        
        # 配置导出
        self.btn_generate_config.clicked.connect(self._generate_config)
        self.btn_copy_config.clicked.connect(self._copy_config)
        
    def _log(self, msg: str):
        """输出日志"""
        self.log_text.append(msg)
        self.log_text.verticalScrollBar().setValue(
            self.log_text.verticalScrollBar().maximum()
        )
        QApplication.processEvents()
        
    def _on_file_path_changed(self, text: str):
        """根据当前路径扩展名更新加载按钮文字与可用状态。"""
        text = (text or "").strip()
        if not text:
            self.btn_load_file.setEnabled(False)
            self.btn_load_file.setText("加载PCD")
            return
        if not os.path.exists(text):
            self.btn_load_file.setEnabled(False)
            return
        low = text.lower()
        if low.endswith(".pcd"):
            self.btn_load_file.setText("加载PCD")
            self.btn_load_file.setEnabled(True)
        elif low.endswith(".lvx") or low.endswith(".lvx2"):
            self.btn_load_file.setText("转换并加载")
            self.btn_load_file.setEnabled(True)
        else:
            self.btn_load_file.setEnabled(False)
            self.btn_load_file.setText("加载PCD")
    
    def _browse_file(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择点云文件", self.last_file_dir,
            "点云文件 (*.pcd *.lvx *.lvx2);;PCD (*.pcd);;LVX (*.lvx *.lvx2);;所有 (*.*)"
        )
        if path:
            self.file_path_edit.setText(path)
            # 更新上次选择的目录
            self.last_file_dir = os.path.dirname(path)
    
    def _load_or_convert_file(self):
        """根据当前选择文件扩展名执行「加载PCD」或「转换并加载」LVX。"""
        path = self.file_path_edit.text().strip()
        if not path or not os.path.exists(path):
            QMessageBox.warning(self, "错误", "请选择有效的文件")
            return
        low = path.lower()
        if low.endswith(".pcd"):
            self._load_pcd(path)
        elif low.endswith(".lvx") or low.endswith(".lvx2"):
            self._convert_and_load_lvx(path)
        else:
            QMessageBox.warning(self, "错误", "仅支持 .pcd 或 .lvx/.lvx2 文件")
    
    def _load_pcd(self, path: str):
        self._log(f"加载: {os.path.basename(path)}")
        self.statusBar().showMessage("正在加载PCD文件...")
        try:
            self.calibrator.load_pcd(path)
            self.current_frame = None
            self.current_pcd = self.calibrator.raw_pcd
            points = np.asarray(self.current_pcd.points)
            self._log(f"完成! 点数: {len(points)}")
            self.statusBar().showMessage(f"加载完成 - {len(points)} 点")
            self._enable_calibration_buttons()
        except Exception as e:
            self._log(f"错误: {str(e)}")
            QMessageBox.critical(self, "错误", f"加载失败: {str(e)}")
    
    def _convert_and_load_lvx(self, path: str):
        self._log(f"转换并加载: {os.path.basename(path)}")
        self.statusBar().showMessage("正在转换LVX文件...")
        self.progress_bar.setVisible(True)
        self.progress_bar.setRange(0, 0)
        try:
            frame_num = self.frame_num_spin.value()
            frames = self.converter.convert_file(path, frame_num)
            if frames:
                self.current_frame = frames[0]
                self.current_pcd = self.converter.get_frame_as_pcd(self.current_frame)
                self._log(f"完成! 点数: {len(self.current_frame.points)}")
                self.statusBar().showMessage(f"加载完成 - {len(self.current_frame.points)} 点")
                self._enable_calibration_buttons()
            else:
                self._log("转换失败")
                self.statusBar().showMessage("转换失败")
        except Exception as e:
            self._log(f"错误: {str(e)}")
            QMessageBox.critical(self, "错误", f"转换失败: {str(e)}")
        finally:
            self.progress_bar.setVisible(False)
            
    def _enable_calibration_buttons(self):
        self.btn_step1.setEnabled(True)
        # 只有在预览窗口未打开时才启用预览按钮
        if not self._preview_window_open:
            self.btn_visualize_raw.setEnabled(True)
        self.btn_run_all.setEnabled(True)
        
    def _get_calibration_params(self) -> CalibrationParams:
        params = CalibrationParams()
        params.distance_threshold = self.distance_threshold_spin.value()
        params.ransac_n = self.ransac_n_spin.value()
        params.num_iterations = self.num_iterations_spin.value()
        params.x_offset = self.x_offset_spin.value()
        params.y_offset = self.y_offset_spin.value()
        params.z_offset = self.z_offset_spin.value()
        params.radar_yaw_deg = self.yaw_deg_spin.value()
        params.auto_yaw = self.auto_yaw_check.isChecked()
        params.lane_x_min = self.lane_x_min_spin.value()
        params.lane_x_max = self.lane_x_max_spin.value()
        params.lane_reflectivity_threshold = self.reflectivity_threshold_spin.value()
        return params
    
    def _get_detection_params(self) -> DetectionParams:
        params = DetectionParams()
        params.roi_x_min = self.roi_x_min_spin.value()
        params.roi_x_max = self.roi_x_max_spin.value()
        params.roi_y1 = self.roi_y1_spin.value()
        params.roi_y2 = self.roi_y2_spin.value()
        params.roi_z_min = self.roi_z_min_spin.value()
        params.front_x_threshold = self.front_x_threshold_spin.value()
        params.front_z_threshold = self.front_z_threshold_spin.value()
        params.split_x = self.split_x_spin.value()
        params.left_nb_points = self.left_nb_points_spin.value()
        params.left_radius = self.left_radius_spin.value()
        params.right_nb_points = self.right_nb_points_spin.value()
        params.right_radius = self.right_radius_spin.value()
        params.obstacle_z_min = self.obstacle_z_min_spin.value()
        return params
        
    def _run_step1(self):
        if self.current_pcd is None:
            QMessageBox.warning(self, "错误", "请先加载点云数据")
            return
        
        self._log("地面标定...")
        self.statusBar().showMessage("执行地面标定...")
        
        try:
            if self.current_frame is not None:
                self.calibrator.load_points(
                    self.current_frame.points,
                    self.current_frame.reflectivity
                )
            elif self.calibrator.raw_pcd is None:
                self.calibrator.raw_pcd = self.current_pcd
                self.calibrator.raw_points = np.asarray(self.current_pcd.points)
            
            params = self._get_calibration_params()
            self.calibrator.params = params
            self.calibrator.detect_ground_plane()
            self.calibrator.compute_ground_transform()
            
            a, b, c, d = self.calibrator.result.ground_plane
            self._log(f"地面: {a:.4f}x + {b:.4f}y + {c:.4f}z + {d:.4f} = 0")
            
            self.btn_step2.setEnabled(True)
            self.statusBar().showMessage("地面标定完成")
            
        except Exception as e:
            self._log(f"Step1 错误: {str(e)}")
            QMessageBox.critical(self, "错误", f"Step1 失败: {str(e)}")
            
    def _run_step2(self):
        self._log("偏航角校正...")
        self.statusBar().showMessage("执行偏航角校正...")
        
        try:
            params = self._get_calibration_params()
            self.calibrator.params = params
            
            T_ground = self.calibrator.result.T_ground
            
            if params.auto_yaw:
                yaw_angle = self.calibrator.detect_lane_yaw(T_ground)
                self.yaw_deg_spin.setValue(np.degrees(yaw_angle))
            else:
                yaw_angle = np.radians(params.radar_yaw_deg)
            
            self.calibrator.apply_yaw_correction(T_ground, yaw_angle)
            self.calibrator._verify_calibration()
            
            self.calibration_result = self.calibrator.result
            
            self._log(f"偏航角: {self.calibration_result.yaw_angle_deg:.2f}°")
            self._log(f"质量: {self.calibration_result.quality}")
            
            self._update_result_display()
            
            # 只有在预览窗口未打开时才启用预览按钮
            if not self._preview_window_open:
                self.btn_visualize_calib.setEnabled(True)
            self.btn_detect.setEnabled(True)
            self.btn_generate_config.setEnabled(True)
            self.statusBar().showMessage("偏航角校正完成")
            
        except Exception as e:
            self._log(f"Step2 错误: {str(e)}")
            QMessageBox.critical(self, "错误", f"Step2 失败: {str(e)}")
            
    def _run_detection(self):
        if self.calibration_result is None:
            QMessageBox.warning(self, "错误", "请先完成标定")
            return
        
        self._log("障碍物检测...")
        self.statusBar().showMessage("执行障碍物检测...")
        
        try:
            params = self._get_detection_params()
            
            self.detection_result = self.detector.detect(
                self.current_pcd,
                self.calibration_result.T_final,
                params
            )
            
            # 判断区域（固定阈值）
            x_min = self.detection_result.x_min
            stop_dist = 5.0  # 固定5m
            slow_dist = 15.0  # 固定15m
            
            if x_min < stop_dist:
                zone = "停止区"
            elif x_min < slow_dist:
                zone = "减速区"
            else:
                zone = "安全"
            
            self._log(f"最近障碍物: {x_min:.2f}m [{zone}]")
            self.statusBar().showMessage(f"检测完成 - 最近障碍物: {x_min:.2f}m")
            
            # 只有在预览窗口未打开时才启用预览按钮
            if not self._preview_window_open:
                self.btn_visualize_detect.setEnabled(True)
            
        except Exception as e:
            self._log(f"检测错误: {str(e)}")
            QMessageBox.critical(self, "错误", f"检测失败: {str(e)}")
            
    def _run_all(self):
        self._log("=" * 40)
        self._log("执行全流程")
        self._run_step1()
        if self.calibrator.result.T_ground is not None:
            self._run_step2()
            if self.calibration_result is not None:
                self._run_detection()
                self._generate_config()
                
    def _visualize_raw(self):
        if self.current_pcd is None:
            return
        
        self._log("打开原始点云查看器...")
        self.statusBar().showMessage("打开可视化窗口...")
        
        # 关闭之前的查看器
        if hasattr(self, '_pcd_viewer') and self._pcd_viewer is not None:
            try:
                if self._pcd_viewer._window is not None:
                    self._pcd_viewer._window.close()
            except:
                pass
        
        reflectivity = None
        if self.current_frame is not None:
            reflectivity = self.current_frame.reflectivity
        elif self.calibrator.raw_reflectivity is not None:
            reflectivity = self.calibrator.raw_reflectivity
        
        from gui.q3d_visualizer import PointCloudViewer
        # 保存为成员变量，防止被垃圾回收导致窗口闪退
        self._pcd_viewer = PointCloudViewer()
        self._pcd_viewer.set_pcd(self.current_pcd, reflectivity)
        
        # 设置窗口打开/关闭回调，用于禁用/启用按钮
        def on_window_opened():
            print("[MainWindow._visualize_raw] 窗口已打开，禁用所有预览按钮")
            self._preview_window_open = True
            self.btn_visualize_raw.setEnabled(False)
            self.btn_visualize_calib.setEnabled(False)
            self.btn_visualize_detect.setEnabled(False)
        
        def on_window_closed():
            print("[MainWindow._visualize_raw] 窗口已关闭，根据条件启用预览按钮")
            self._preview_window_open = False
            # 根据数据状态重新启用按钮
            if self.current_pcd is not None:
                self.btn_visualize_raw.setEnabled(True)
            if self.calibration_result is not None:
                self.btn_visualize_calib.setEnabled(True)
            if self.detection_result is not None:
                self.btn_visualize_detect.setEnabled(True)
        
        self._pcd_viewer.set_window_callbacks(on_window_opened, on_window_closed)
        self._pcd_viewer.visualize(title="原始点云")
        
    def _visualize_calib(self):
        if self.calibrator.raw_pcd is None or self.calibration_result is None:
            return
        
        self._log("打开标定结果查看器...")
        
        # 关闭之前的查看器
        if hasattr(self, '_pcd_viewer') and self._pcd_viewer is not None:
            try:
                if self._pcd_viewer._window is not None:
                    self._pcd_viewer._window.close()
            except:
                pass
        
        calibrated_pcd = self.calibrator.get_transformed_pcd()
        ground_pcd = self.calibrator.get_ground_pcd_transformed()
        
        reflectivity = None
        if self.current_frame is not None:
            reflectivity = self.current_frame.reflectivity
        elif self.calibrator.raw_reflectivity is not None:
            reflectivity = self.calibrator.raw_reflectivity
        
        from gui.q3d_visualizer import PointCloudViewer
        # 保存为成员变量，防止被垃圾回收导致窗口闪退
        self._pcd_viewer = PointCloudViewer()
        self._pcd_viewer.set_pcd(calibrated_pcd, reflectivity)
        self._pcd_viewer.set_ground_pcd(ground_pcd)
        
        # 设置窗口打开/关闭回调，用于禁用/启用按钮
        def on_window_opened():
            print("[MainWindow._visualize_calib] 窗口已打开，禁用所有预览按钮")
            self._preview_window_open = True
            self.btn_visualize_raw.setEnabled(False)
            self.btn_visualize_calib.setEnabled(False)
            self.btn_visualize_detect.setEnabled(False)
        
        def on_window_closed():
            print("[MainWindow._visualize_calib] 窗口已关闭，根据条件启用预览按钮")
            self._preview_window_open = False
            # 根据数据状态重新启用按钮
            if self.current_pcd is not None:
                self.btn_visualize_raw.setEnabled(True)
            if self.calibration_result is not None:
                self.btn_visualize_calib.setEnabled(True)
            if self.detection_result is not None:
                self.btn_visualize_detect.setEnabled(True)
        
        self._pcd_viewer.set_window_callbacks(on_window_opened, on_window_closed)
        self._pcd_viewer.visualize(title="标定结果")
        
    def _visualize_detect(self):
        if self.detection_result is None or self.detector.pcd_roi is None:
            return
        
        self._log("打开检测结果查看器...")
        
        # 关闭之前的查看器
        if hasattr(self, '_pcd_viewer') and self._pcd_viewer is not None:
            try:
                if self._pcd_viewer._window is not None:
                    self._pcd_viewer._window.close()
            except:
                pass
        
        reflectivity = None
        if self.current_frame is not None:
            reflectivity = self.current_frame.reflectivity
        
        from gui.q3d_visualizer import PointCloudViewer
        # 保存为成员变量，防止被垃圾回收导致窗口闪退
        self._pcd_viewer = PointCloudViewer()
        self._pcd_viewer.set_detection_result(
            self.detector.pcd_roi,
            self.detector.pcd_filtered,
            self.detection_result.x_min,
            stop_distance=5.0,
            slow_distance=15.0,
            reflectivity=reflectivity
        )
        
        # 设置窗口打开/关闭回调，用于禁用/启用按钮
        def on_window_opened():
            print("[MainWindow._visualize_detect] 窗口已打开，禁用所有预览按钮")
            self._preview_window_open = True
            self.btn_visualize_raw.setEnabled(False)
            self.btn_visualize_calib.setEnabled(False)
            self.btn_visualize_detect.setEnabled(False)
        
        def on_window_closed():
            print("[MainWindow._visualize_detect] 窗口已关闭，根据条件启用预览按钮")
            self._preview_window_open = False
            # 根据数据状态重新启用按钮
            if self.current_pcd is not None:
                self.btn_visualize_raw.setEnabled(True)
            if self.calibration_result is not None:
                self.btn_visualize_calib.setEnabled(True)
            if self.detection_result is not None:
                self.btn_visualize_detect.setEnabled(True)
        
        self._pcd_viewer.set_window_callbacks(on_window_opened, on_window_closed)
        self._pcd_viewer.visualize(title="检测结果")
        
    def _update_result_display(self):
        if self.calibration_result is None:
            return
        
        text = []
        text.append("=" * 45)
        text.append("标定结果")
        text.append("=" * 45)
        
        a, b, c, d = self.calibration_result.ground_plane
        text.append(f"\n地面平面: {a:.4f}x + {b:.4f}y + {c:.4f}z + {d:.4f} = 0")
        text.append(f"偏航角: {self.calibration_result.yaw_angle_deg:.2f}")
        text.append(f"地面高度: {self.calibration_result.ground_mean_z:.4f} +/- {self.calibration_result.ground_std_z:.4f}")
        text.append(f"质量: {self.calibration_result.quality}")
        
        text.append("\n变换矩阵:")
        T = self.calibration_result.T_final
        for row in T:
            text.append(f"  [{row[0]:10.6f}, {row[1]:10.6f}, {row[2]:10.6f}, {row[3]:10.6f}]")
        
        self.result_text.setText("\n".join(text))
        
    def _generate_config(self):
        if self.calibration_result is None:
            return
        
        # 从下拉框获取选中的设备ID
        display_text = self.device_id_combo.currentText()
        # 从显示文本中提取ID（格式：设备名(ID)）
        if '(' in display_text and ')' in display_text:
            device_id = display_text.split('(')[1].split(')')[0]
        else:
            device_id = "10"  # 默认值
        
        T = self.calibration_result.T_final
        y1 = self.roi_y1_spin.value()
        y2 = self.roi_y2_spin.value()
        
        lines = []
        lines.append(f"# 设备 {device_id} 配置")
        lines.append(f"        {device_id}: (")
        lines.append("            np.array(")
        lines.append("                [")
        lines.append(f"                    [{T[0,0]:.8f}, {T[0,1]:.8f}, {T[0,2]:.8f}, {T[0,3]:.8f}],")
        lines.append(f"                    [{T[1,0]:.8f}, {T[1,1]:.8f}, {T[1,2]:.8f}, {T[1,3]:.8f}],")
        lines.append(f"                    [{T[2,0]:.8f}, {T[2,1]:.8f}, {T[2,2]:.8f}, {T[2,3]:.8f}],")
        lines.append(f"                    [{T[3,0]:.8f}, {T[3,1]:.8f}, {T[3,2]:.8f}, {T[3,3]:.8f}],")
        lines.append("                ]")
        lines.append("            ),")
        lines.append(f"            {y1},")
        lines.append(f"            {y2},")
        lines.append("        ),")
        
        self.config_text.setText("\n".join(lines))
        self.btn_copy_config.setEnabled(True)
        self._log("配置已生成")
        
    def _copy_config(self):
        clipboard = QApplication.clipboard()
        clipboard.setText(self.config_text.toPlainText())
        self.statusBar().showMessage("配置已复制到剪贴板")
        QMessageBox.information(self, "成功", "配置已复制到剪贴板")


    def closeEvent(self, event):
        """主窗口关闭事件 - 确保所有子窗口关闭"""
        # 尝试关闭Open3D GUI
        try:
            import open3d.visualization.gui as gui
            if gui.Application.instance.is_initialized:
                gui.Application.instance.quit()
        except:
            pass
        
        # 退出应用
        QApplication.quit()
        event.accept()


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    # 设置应用程序在最后一个窗口关闭时退出
    app.setQuitOnLastWindowClosed(True)
    
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
