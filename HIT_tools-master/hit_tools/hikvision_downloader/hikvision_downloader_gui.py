"""
海康威视视频/帧下载工具 - GUI版本
使用PyQt5创建图形界面
"""
import sys
import os
import json
from datetime import datetime
from pathlib import Path
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QLineEdit, QPushButton, QComboBox,
                             QGroupBox, QRadioButton, QTextEdit, QFileDialog,
                             QMessageBox, QSpinBox, QDoubleSpinBox, QDateTimeEdit)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QDateTime
from PyQt5.QtGui import QFont

# 确保可以导入核心模块
_this_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _this_dir)

from hikvision_downloader_core import HikvisionDownloader, CHAN_MAP


def get_desktop_path():
    """获取当前用户的桌面路径"""
    try:
        import winreg
        key = winreg.OpenKey(
            winreg.HKEY_CURRENT_USER,
            r"Software\Microsoft\Windows\CurrentVersion\Explorer\Shell Folders"
        )
        desktop = winreg.QueryValueEx(key, "Desktop")[0]
        winreg.CloseKey(key)
        return desktop
    except:
        # 如果获取失败，使用默认路径
        return os.path.join(os.path.expanduser("~"), "Desktop")


# 相机编号映射 C1-C23
CAMERA_MAP = {i: f"C{i}" for i in range(1, 24)}  # C1到C23


class DownloadThread(QThread):
    """下载线程"""
    progress = pyqtSignal(str)
    finished = pyqtSignal(bool, str)
    
    def __init__(self, downloader, config):
        super().__init__()
        self.downloader = downloader
        self.config = config
    
    def run(self):
        try:
            # 登录
            self.progress.emit("正在登录设备...")
            if not self.downloader.login(rtg_no=self.config.get('rtg_no'), 
                                        device_ip=self.config.get('device_ip')):
                self.finished.emit(False, "登录失败")
                return
            
            # 创建会话文件夹
            session_folder = self.downloader.create_session_folder(
                self.config.get('session_name')
            )
            self.progress.emit(f"会话文件夹: {session_folder}")
            
            channels = self.config['channels']
            download_type = self.config['download_type']
            
            if download_type == 'video':
                # 下载视频：直接下载整个时间段
                start_time = self.config['start_time']
                end_time = self.config['end_time']
                
                self.progress.emit(f"开始下载视频: {start_time} -> {end_time}")
                files = []
                for channel in channels:
                    filepath = self.downloader.download_video(channel, start_time, end_time, session_folder)
                    if filepath:
                        files.append(filepath)
            else:
                # 下载帧：根据模式选择
                mode = self.config['mode']
                if mode == "mode1":
                    # 模式1：开始时间 + 帧数 + 间隔
                    start_time = self.config['start_time']
                    frame_count = self.config['frame_count']
                    interval = self.config['interval']
                    
                    self.progress.emit(f"开始下载（模式1）: {frame_count}个时间点，间隔{interval}秒")
                    files = self.downloader.download_videos_by_mode1(
                        channels, start_time, frame_count, interval, session_folder, download_type
                    )
                else:
                    # 模式2：开始时间 + 间隔 + 结束时间
                    start_time = self.config['start_time']
                    end_time = self.config['end_time']
                    interval = self.config['interval']
                    
                    self.progress.emit(f"开始下载（模式2）: {start_time} -> {end_time}，间隔{interval}秒")
                    files = self.downloader.download_videos_by_mode2(
                        channels, start_time, end_time, interval, session_folder, download_type
                    )
            
            # 整理文件
            self.progress.emit("正在整理文件...")
            self.downloader.organize_files(session_folder)
            
            self.progress.emit(f"下载完成！共 {len(files)} 个文件")
            self.finished.emit(True, f"下载完成！\n会话文件夹: {session_folder}\n共 {len(files)} 个文件")
            
        except Exception as e:
            self.finished.emit(False, f"错误: {str(e)}")
        finally:
            self.downloader.cleanup()


class MainWindow(QMainWindow):
    """主窗口"""
    
    def __init__(self):
        super().__init__()
        self.downloader = None
        self.download_thread = None
        self.init_ui()
    
    def init_ui(self):
        """初始化UI"""
        self.setWindowTitle("海康威视视频/帧下载工具")
        self.setGeometry(100, 100, 850, 750)
        
        # 中央部件
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        layout = QVBoxLayout(central_widget)
        
        # 菜单栏 - 配置保存/加载
        menubar = self.menuBar()
        config_menu = menubar.addMenu("配置")
        save_config_action = config_menu.addAction("保存配置")
        save_config_action.triggered.connect(self.save_config)
        load_config_action = config_menu.addAction("加载配置")
        load_config_action.triggered.connect(self.load_config)
        
        # 设备配置组 - 合并到一行
        device_group = QGroupBox("设备配置")
        device_layout = QHBoxLayout()
        
        # RTG编号
        device_layout.addWidget(QLabel("RTG编号:"))
        self.rtg_combo = QComboBox()
        self.rtg_combo.addItems(["", "652", "653", "654", "655"])
        self.rtg_combo.setEditable(True)
        self.rtg_combo.setCurrentText("")
        device_layout.addWidget(self.rtg_combo)
        
        device_layout.addWidget(QLabel("或"))
        device_layout.addWidget(QLabel("设备IP:"))
        self.device_ip_edit = QLineEdit()
        self.device_ip_edit.setPlaceholderText("如: 10.141.52.50")
        self.device_ip_edit.setMaximumWidth(150)
        device_layout.addWidget(self.device_ip_edit)
        
        device_layout.addStretch()  # 添加弹性空间
        
        # 相机编号 - 改为下拉框（单选，默认C1）
        device_layout.addWidget(QLabel("相机编号:"))
        self.channel_combo = QComboBox()
        for ch_num, ch_name in CAMERA_MAP.items():
            self.channel_combo.addItem(f"{ch_name}", ch_num)
        self.channel_combo.setCurrentIndex(0)  # 默认选中C1
        device_layout.addWidget(self.channel_combo)
        
        device_group.setLayout(device_layout)
        layout.addWidget(device_group)
        
        # 下载类型
        type_group = QGroupBox("下载类型")
        type_layout = QHBoxLayout()
        self.video_radio = QRadioButton("下载视频")
        self.video_radio.setChecked(True)
        self.frame_radio = QRadioButton("下载帧")
        self.video_radio.toggled.connect(self.on_download_type_changed)
        self.frame_radio.toggled.connect(self.on_download_type_changed)
        type_layout.addWidget(self.video_radio)
        type_layout.addWidget(self.frame_radio)
        type_group.setLayout(type_layout)
        layout.addWidget(type_group)
        
        # 视频下载参数（仅下载视频时显示）
        self.video_params_group = QGroupBox("视频下载参数")
        video_params_layout = QVBoxLayout()
        
        video_start_time_layout = QHBoxLayout()
        video_start_time_layout.addWidget(QLabel("开始时间:"))
        self.video_start_time_edit = QDateTimeEdit()
        self.video_start_time_edit.setDateTime(QDateTime.currentDateTime())
        self.video_start_time_edit.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        video_start_time_layout.addWidget(self.video_start_time_edit)
        video_params_layout.addLayout(video_start_time_layout)
        
        video_end_time_layout = QHBoxLayout()
        video_end_time_layout.addWidget(QLabel("结束时间:"))
        self.video_end_time_edit = QDateTimeEdit()
        self.video_end_time_edit.setDateTime(QDateTime.currentDateTime().addSecs(60))
        self.video_end_time_edit.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        video_end_time_layout.addWidget(self.video_end_time_edit)
        video_params_layout.addLayout(video_end_time_layout)
        
        self.video_params_group.setLayout(video_params_layout)
        layout.addWidget(self.video_params_group)
        
        # 下载模式（仅下载帧时显示）
        self.mode_group = QGroupBox("下载模式")
        mode_layout = QVBoxLayout()
        
        self.mode1_radio = QRadioButton("模式1: 开始时间 + 帧数 + 间隔")
        self.mode1_radio.setChecked(True)
        self.mode2_radio = QRadioButton("模式2: 开始时间 + 间隔 + 结束时间")
        
        mode_layout.addWidget(self.mode1_radio)
        mode_layout.addWidget(self.mode2_radio)
        
        # 模式1参数
        mode1_layout = QVBoxLayout()
        mode1_layout.setContentsMargins(30, 0, 0, 0)
        
        start_time_layout = QHBoxLayout()
        start_time_layout.addWidget(QLabel("开始时间:"))
        self.start_time_edit = QDateTimeEdit()
        self.start_time_edit.setDateTime(QDateTime.currentDateTime())
        self.start_time_edit.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        start_time_layout.addWidget(self.start_time_edit)
        mode1_layout.addLayout(start_time_layout)
        
        frame_count_layout = QHBoxLayout()
        frame_count_layout.addWidget(QLabel("帧数:"))
        self.frame_count_spin = QSpinBox()
        self.frame_count_spin.setMinimum(1)
        self.frame_count_spin.setMaximum(10000)
        self.frame_count_spin.setValue(10)
        frame_count_layout.addWidget(self.frame_count_spin)
        mode1_layout.addLayout(frame_count_layout)
        
        interval_layout = QHBoxLayout()
        interval_layout.addWidget(QLabel("间隔(秒):"))
        self.interval_spin = QDoubleSpinBox()
        self.interval_spin.setMinimum(0.1)
        self.interval_spin.setMaximum(3600)
        self.interval_spin.setValue(10.0)
        self.interval_spin.setDecimals(1)
        interval_layout.addWidget(self.interval_spin)
        mode1_layout.addLayout(interval_layout)
        
        self.mode1_widget = QWidget()
        self.mode1_widget.setLayout(mode1_layout)
        mode_layout.addWidget(self.mode1_widget)
        
        # 模式2参数
        mode2_layout = QVBoxLayout()
        mode2_layout.setContentsMargins(30, 0, 0, 0)
        
        start_time2_layout = QHBoxLayout()
        start_time2_layout.addWidget(QLabel("开始时间:"))
        self.start_time2_edit = QDateTimeEdit()
        self.start_time2_edit.setDateTime(QDateTime.currentDateTime())
        self.start_time2_edit.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        start_time2_layout.addWidget(self.start_time2_edit)
        mode2_layout.addLayout(start_time2_layout)
        
        end_time_layout = QHBoxLayout()
        end_time_layout.addWidget(QLabel("结束时间:"))
        self.end_time_edit = QDateTimeEdit()
        self.end_time_edit.setDateTime(QDateTime.currentDateTime().addSecs(60))
        self.end_time_edit.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
        end_time_layout.addWidget(self.end_time_edit)
        mode2_layout.addLayout(end_time_layout)
        
        interval2_layout = QHBoxLayout()
        interval2_layout.addWidget(QLabel("间隔(秒):"))
        self.interval2_spin = QDoubleSpinBox()
        self.interval2_spin.setMinimum(0.1)
        self.interval2_spin.setMaximum(3600)
        self.interval2_spin.setValue(10.0)
        self.interval2_spin.setDecimals(1)
        interval2_layout.addWidget(self.interval2_spin)
        mode2_layout.addLayout(interval2_layout)
        
        self.mode2_widget = QWidget()
        self.mode2_widget.setLayout(mode2_layout)
        mode_layout.addWidget(self.mode2_widget)
        
        # 连接信号
        self.mode1_radio.toggled.connect(self.on_mode_changed)
        self.mode2_radio.toggled.connect(self.on_mode_changed)
        self.on_mode_changed()
        
        self.mode_group.setLayout(mode_layout)
        layout.addWidget(self.mode_group)
        
        # 初始状态：下载视频时不显示下载模式
        self.on_download_type_changed()
        
        # 保存路径
        path_group = QGroupBox("保存路径")
        path_layout = QHBoxLayout()
        path_layout.addWidget(QLabel("基础路径:"))
        desktop_path = get_desktop_path()
        self.save_path_edit = QLineEdit(desktop_path)
        path_layout.addWidget(self.save_path_edit)
        browse_btn = QPushButton("浏览...")
        browse_btn.clicked.connect(self.browse_path)
        path_layout.addWidget(browse_btn)
        path_group.setLayout(path_layout)
        layout.addWidget(path_group)
        
        # 会话名称
        session_layout = QHBoxLayout()
        session_layout.addWidget(QLabel("会话名称(可选):"))
        self.session_name_edit = QLineEdit()
        self.session_name_edit.setPlaceholderText("留空则使用时间戳")
        session_layout.addWidget(self.session_name_edit)
        layout.addLayout(session_layout)
        
        # 按钮
        button_layout = QHBoxLayout()
        self.start_btn = QPushButton("开始下载")
        self.start_btn.clicked.connect(self.start_download)
        self.start_btn.setStyleSheet("QPushButton { background-color: #4CAF50; color: white; font-weight: bold; padding: 10px; }")
        button_layout.addWidget(self.start_btn)
        
        self.stop_btn = QPushButton("停止")
        self.stop_btn.clicked.connect(self.stop_download)
        self.stop_btn.setEnabled(False)
        button_layout.addWidget(self.stop_btn)
        
        layout.addLayout(button_layout)
        
        # 日志输出
        log_group = QGroupBox("日志输出")
        log_layout = QVBoxLayout()
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.log_text.setFont(QFont("Consolas", 9))
        log_layout.addWidget(self.log_text)
        log_group.setLayout(log_layout)
        layout.addWidget(log_group)
    
    def on_mode_changed(self):
        """模式切换"""
        self.mode1_widget.setVisible(self.mode1_radio.isChecked())
        self.mode2_widget.setVisible(self.mode2_radio.isChecked())
    
    def on_download_type_changed(self):
        """下载类型切换"""
        # 只有下载帧时才显示下载模式
        is_frame = self.frame_radio.isChecked()
        self.mode_group.setVisible(is_frame)
        # 只有下载视频时才显示视频参数
        is_video = self.video_radio.isChecked()
        self.video_params_group.setVisible(is_video)
    
    def browse_path(self):
        """浏览路径"""
        path = QFileDialog.getExistingDirectory(self, "选择保存路径", self.save_path_edit.text())
        if path:
            self.save_path_edit.setText(path)
    
    def log(self, message):
        """添加日志"""
        self.log_text.append(f"[{datetime.now().strftime('%H:%M:%S')}] {message}")
        # 自动滚动到底部
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())
    
    def get_selected_channels(self):
        """获取选中的相机编号列表"""
        # 从下拉框获取选中的相机编号
        ch_num = self.channel_combo.currentData()
        return [ch_num] if ch_num else []
    
    def save_config(self):
        """保存配置到文件"""
        file_path, _ = QFileDialog.getSaveFileName(
            self, "保存配置", "", "JSON文件 (*.json)"
        )
        if not file_path:
            return
        
        download_type = 'video' if self.video_radio.isChecked() else 'frame'
        config = {
            'rtg_no': self.rtg_combo.currentText().strip() or None,
            'device_ip': self.device_ip_edit.text().strip() or None,
            'channels': self.get_selected_channels(),
            'download_type': download_type,
            'base_save_path': self.save_path_edit.text().strip(),
            'session_name': self.session_name_edit.text().strip() or None,
        }
        
        if download_type == 'video':
            config['mode'] = 'mode2'  # 视频下载使用mode2逻辑
            config['start_time'] = self.video_start_time_edit.dateTime().toPyDateTime().strftime("%Y-%m-%d %H:%M:%S")
            config['end_time'] = self.video_end_time_edit.dateTime().toPyDateTime().strftime("%Y-%m-%d %H:%M:%S")
        else:
            if self.mode1_radio.isChecked():
                config['start_time'] = self.start_time_edit.dateTime().toPyDateTime().strftime("%Y-%m-%d %H:%M:%S")
                config['frame_count'] = self.frame_count_spin.value()
                config['interval'] = self.interval_spin.value()
            else:
                config['start_time'] = self.start_time2_edit.dateTime().toPyDateTime().strftime("%Y-%m-%d %H:%M:%S")
                config['end_time'] = self.end_time_edit.dateTime().toPyDateTime().strftime("%Y-%m-%d %H:%M:%S")
                config['interval'] = self.interval2_spin.value()
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=4, ensure_ascii=False)
            QMessageBox.information(self, "成功", f"配置已保存到: {file_path}")
        except Exception as e:
            QMessageBox.warning(self, "错误", f"保存配置失败: {str(e)}")
    
    def load_config(self):
        """从文件加载配置"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "加载配置", "", "JSON文件 (*.json)"
        )
        if not file_path:
            return
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
            
            # 加载RTG编号或IP
            if config.get('rtg_no'):
                self.rtg_combo.setCurrentText(config['rtg_no'])
            else:
                self.rtg_combo.setCurrentText("")
            
            if config.get('device_ip'):
                self.device_ip_edit.setText(config['device_ip'])
            else:
                self.device_ip_edit.clear()
            
            # 加载相机编号
            channels = config.get('channels', [1])
            if channels:
                ch_num = channels[0]  # 取第一个相机编号
                # 找到对应的索引
                for i in range(self.channel_combo.count()):
                    if self.channel_combo.itemData(i) == ch_num:
                        self.channel_combo.setCurrentIndex(i)
                        break
            
            # 加载下载类型
            download_type = config.get('download_type', 'video')
            if download_type == 'video':
                self.video_radio.setChecked(True)
            else:
                self.frame_radio.setChecked(True)
            
            # 加载模式
            mode = config.get('mode', 'mode2')
            if mode == 'mode1':
                self.mode1_radio.setChecked(True)
                if 'start_time' in config:
                    start_time = datetime.strptime(config['start_time'], "%Y-%m-%d %H:%M:%S")
                    self.start_time_edit.setDateTime(QDateTime.fromString(config['start_time'], "yyyy-MM-dd HH:mm:ss"))
                if 'frame_count' in config:
                    self.frame_count_spin.setValue(config['frame_count'])
                if 'interval' in config:
                    self.interval_spin.setValue(config['interval'])
            else:
                self.mode2_radio.setChecked(True)
                if 'start_time' in config:
                    self.start_time2_edit.setDateTime(QDateTime.fromString(config['start_time'], "yyyy-MM-dd HH:mm:ss"))
                if 'end_time' in config:
                    self.end_time_edit.setDateTime(QDateTime.fromString(config['end_time'], "yyyy-MM-dd HH:mm:ss"))
                if 'interval' in config:
                    self.interval2_spin.setValue(config['interval'])
            
            # 加载保存路径
            if 'base_save_path' in config:
                self.save_path_edit.setText(config['base_save_path'])
            
            # 加载会话名称
            if 'session_name' in config and config['session_name']:
                self.session_name_edit.setText(config['session_name'])
            else:
                self.session_name_edit.clear()
            
            self.on_mode_changed()
            QMessageBox.information(self, "成功", f"配置已加载: {file_path}")
            
        except Exception as e:
            QMessageBox.warning(self, "错误", f"加载配置失败: {str(e)}")
    
    def start_download(self):
        """开始下载"""
        # 验证输入
        rtg_no = self.rtg_combo.currentText().strip()
        device_ip = self.device_ip_edit.text().strip()
        
        if not rtg_no and not device_ip:
            QMessageBox.warning(self, "错误", "请填写RTG编号或设备IP")
            return
        
        channels = self.get_selected_channels()
        if not channels:
            QMessageBox.warning(self, "错误", "请选择相机编号")
            return
        
        save_path = self.save_path_edit.text().strip()
        if not save_path:
            QMessageBox.warning(self, "错误", "请填写保存路径")
            return
        
        # 准备配置
        download_type = 'video' if self.video_radio.isChecked() else 'frame'
        config = {
            'rtg_no': rtg_no if rtg_no else None,
            'device_ip': device_ip if device_ip else None,
            'channels': channels,
            'download_type': download_type,
        }
        
        if download_type == 'video':
            # 下载视频：只需要开始时间和结束时间
            config['start_time'] = self.video_start_time_edit.dateTime().toPyDateTime()
            config['end_time'] = self.video_end_time_edit.dateTime().toPyDateTime()
            config['mode'] = 'mode2'  # 视频下载使用mode2逻辑
            config['interval'] = 0  # 视频下载不需要间隔
        else:
            # 下载帧：需要模式选择
            config['mode'] = 'mode1' if self.mode1_radio.isChecked() else 'mode2'
            if self.mode1_radio.isChecked():
                config['start_time'] = self.start_time_edit.dateTime().toPyDateTime()
                config['frame_count'] = self.frame_count_spin.value()
                config['interval'] = self.interval_spin.value()
            else:
                config['start_time'] = self.start_time2_edit.dateTime().toPyDateTime()
                config['end_time'] = self.end_time_edit.dateTime().toPyDateTime()
                config['interval'] = self.interval2_spin.value()
        
        session_name = self.session_name_edit.text().strip()
        if session_name:
            config['session_name'] = session_name
        else:
            config['session_name'] = None
        
        # 创建下载器
        self.downloader = HikvisionDownloader(base_save_path=save_path)
        
        # 创建下载线程
        self.download_thread = DownloadThread(self.downloader, config)
        self.download_thread.progress.connect(self.log)
        self.download_thread.finished.connect(self.on_download_finished)
        
        # 更新UI
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.log_text.clear()
        self.log("开始下载任务...")
        
        # 启动线程
        self.download_thread.start()
    
    def stop_download(self):
        """停止下载"""
        if self.download_thread and self.download_thread.isRunning():
            self.download_thread.terminate()
            self.download_thread.wait()
            self.log("下载已停止")
            self.on_download_finished(False, "用户停止")
    
    def on_download_finished(self, success, message):
        """下载完成"""
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        
        if success:
            self.log(message)
            QMessageBox.information(self, "完成", message)
        else:
            self.log(f"失败: {message}")
            QMessageBox.warning(self, "失败", message)
        
        if self.downloader:
            self.downloader.cleanup()
            self.downloader = None


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
