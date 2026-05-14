#!/usr/bin/env python3
"""
单个设备连接测试脚本
专门用于测试指定设备并诊断问题
"""

import os
import sys
import time
import threading
import cv2
import serial
import socket
import subprocess
from datetime import datetime

# 添加项目路径
sys.path.append('/home/dnt/ws_ros2_rtg/src')

# 导入数据库和配置
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_dao_package.enums import DeviceTypeEnum

# 导入设备工厂和基类
from rtg_camera_package.devices.camera_factory import CameraFactory
from rtg_imu_package.devices.imu_factory import ImuFactory


class CheckSingleDevice:
    """单个设备连接测试器"""
    
    def __init__(self, config_id=1, device_name=None):
        self.config_id = config_id
        self.device_name = device_name
        
        # 获取配置
        self.alg_dao = AlgorithmServiceConfigDao()
        self.config = self.alg_dao.get_by_id(config_id)
        
        print(f"=== 单个设备连接测试 ===")
        print(f"配置ID: {config_id}")
        
        if device_name:
            print(f"指定设备: {device_name}")
            self._test_single_device()
        else:
            self._list_available_devices()

    def _list_available_devices(self):
        """列出所有可用设备"""
        print("=== 可用设备列表 ===")
        enabled_devices = [device for device in self.config.device_list if device.enabled]
        
        if not enabled_devices:
            print("没有找到启用的设备")
            return
        
        for i, device in enumerate(enabled_devices, 1):
            print(f"{i}. {device.name} ({device.type.name}) - ID: {device.id}")
        
        print("\n使用方法: python check_device_singel.py")
        print("然后按提示输入设备名称，例如: C21")

    def _test_single_device(self):
        """测试单个设备"""
        print(f"正在查找设备: {self.device_name}")
        print(f"配置中总设备数: {len(self.config.device_list)}")
        
        # 详细列出所有设备用于调试
        print("\n=== 配置中的所有设备 ===")
        for i, device in enumerate(self.config.device_list):
            status = "启用" if device.enabled else "禁用"
            print(f"{i+1:2d}. {device.name:10s} | ID:{device.id:3d} | 类型:{device.type.name:10s} | 状态:{status}")
        
        print()
        
        # 查找指定设备
        target_device = None
        exact_matches = []
        partial_matches = []
        
        for device in self.config.device_list:
            if device.name == self.device_name:
                exact_matches.append(device)
                if device.enabled:
                    target_device = device
            elif device.name and self.device_name and self.device_name.lower() in device.name.lower():
                partial_matches.append(device)
        
        # 如果没有找到启用的设备，但有禁用的同名设备，询问是否测试
        if not target_device and exact_matches:
            disabled_device = exact_matches[0]  # 取第一个匹配的禁用设备
            print(f"找到设备 {disabled_device.name}，但该设备已被禁用")
            response = input("是否要测试这个禁用的设备？(y/n): ").strip().lower()
            if response in ['y', 'yes', '是']:
                target_device = disabled_device
                print(f"⚠️  将测试禁用的设备: {target_device.name}")
            else:
                print("取消测试")
                return
        
        if not target_device:
            print(f"❌ 未找到设备: {self.device_name}")
            print()
            
            if exact_matches:
                print("找到同名设备，但未启用:")
                for device in exact_matches:
                    print(f"  - {device.name} (ID:{device.id}, 类型:{device.type.name}, 状态:禁用)")
                print("建议: 在数据库中启用该设备")
            elif partial_matches:
                print("找到相似名称的设备:")
                for device in partial_matches:
                    status = "启用" if device.enabled else "禁用"
                    print(f"  - {device.name} (ID:{device.id}, 类型:{device.type.name}, 状态:{status})")
                print("建议: 检查设备名称是否正确")
            else:
                print("未找到任何匹配的设备")
                print("可能的原因:")
                print("1. 设备名称不正确")
                print("2. 设备未启用")
                print("3. 设备不在当前配置中")
                print("4. 配置ID不正确")
            
            print()
            self._list_available_devices()
            return
        
        print(f"✓ 找到设备: {target_device.name} ({target_device.type.name})")
        print(f"设备ID: {target_device.id}")
        print(f"设备状态: 启用")
        
        # 根据设备类型进行测试
        if target_device.type == DeviceTypeEnum.CAMERA:
            self._test_camera(target_device)
        elif target_device.type == DeviceTypeEnum.IMU:
            self._test_imu(target_device)
        elif target_device.type == DeviceTypeEnum.LIDAR:
            self._test_lidar(target_device)
        elif target_device.type == DeviceTypeEnum.PLC:
            self._test_plc(target_device)
        else:
            print(f"❌ 不支持的设备类型: {target_device.type.name}")
    
    def _test_camera(self, device):
        """测试相机设备"""
        print(f"\n=== 测试相机设备: {device.name} ===")
        
        # 1. 检查设备配置
        print("1. 检查设备配置...")
        self._check_camera_config(device)
        
        # 2. 检查系统环境
        print("\n2. 检查系统环境...")
        self._check_camera_environment()
        
        # 3. 尝试连接设备
        print("\n3. 尝试连接设备...")
        self._connect_camera(device)
    
    def _check_camera_config(self, device):
        """检查相机配置"""
        print(f"  设备ID: {device.id}")
        print(f"  设备名称: {device.name}")
        print(f"  制造商: {device.maker.name if device.maker else '未设置'}")
        print(f"  驱动: {device.driver.name if device.driver else '未设置'}")
        print(f"  分辨率: {device.resolution if hasattr(device, 'resolution') else '未设置'}")
        print(f"  帧率: {device.fps if hasattr(device, 'fps') else '未设置'}")
        print(f"  是否启用: {device.enabled}")
        
        # 检查所有可能的配置属性
        config_attrs = [
            'ip_address', 'port', 'username', 'password', 'serial_port', 
            'baud_rate', 'device_path', 'camera_index', 'url', 'protocol'
        ]
        
        print("  其他配置属性:")
        for attr in config_attrs:
            if hasattr(device, attr):
                value = getattr(device, attr)
                if value is not None and value != '':
                    # 对于敏感信息（如密码），只显示部分
                    if 'password' in attr.lower():
                        display_value = '*' * len(str(value)) if value else 'None'
                    else:
                        display_value = value
                    print(f"    {attr}: {display_value}")
        
        # 检查必要配置
        issues = []
        warnings = []
        
        if not device.maker:
            issues.append("制造商未设置")
        if not device.driver:
            issues.append("驱动未设置")
        if not device.enabled:
            issues.append("设备未启用")
        
        # 根据制造商和驱动类型检查特定配置
        if device.maker and device.driver:
            maker_name = device.maker.name
            driver_name = device.driver.name
            
            if 'USB' in driver_name or 'UVC' in driver_name:
                # USB相机检查
                if not hasattr(device, 'device_path') or not device.device_path:
                    warnings.append("USB相机未设置设备路径")
                if not hasattr(device, 'camera_index') or device.camera_index is None:
                    warnings.append("USB相机未设置相机索引")
                    
            elif 'IP' in driver_name or 'RTSP' in driver_name or 'HTTP' in driver_name:
                # 网络相机检查
                if not hasattr(device, 'ip_address') or not device.ip_address:
                    issues.append("网络相机未设置IP地址")
                if not hasattr(device, 'port') or not device.port:
                    warnings.append("网络相机未设置端口")
                if not hasattr(device, 'username') or not device.username:
                    warnings.append("网络相机未设置用户名")
                if not hasattr(device, 'password') or not device.password:
                    warnings.append("网络相机未设置密码")
                    
            elif 'SERIAL' in driver_name:
                # 串口相机检查
                if not hasattr(device, 'serial_port') or not device.serial_port:
                    issues.append("串口相机未设置串口")
                if not hasattr(device, 'baud_rate') or not device.baud_rate:
                    warnings.append("串口相机未设置波特率")
        
        # 输出检查结果
        if issues:
            print("  ❌ 配置问题:")
            for issue in issues:
                print(f"    - {issue}")
        
        if warnings:
            print("  ⚠️  配置警告:")
            for warning in warnings:
                print(f"    - {warning}")
        
        if not issues and not warnings:
            print("  ✓ 配置正常")
        
        # 检查配置一致性
        self._check_config_consistency(device)
    
    def _check_config_consistency(self, device):
        """检查配置一致性"""
        print("  配置一致性检查:")
        
        # 检查制造商和驱动的匹配性
        if device.maker and device.driver:
            maker_name = device.maker.name
            driver_name = device.driver.name
            
            # 常见的制造商和驱动匹配规则
            consistency_issues = []
            
            if maker_name == 'HIKVISION' and 'HIKVISION' not in driver_name:
                consistency_issues.append("海康威视相机应使用海康威视驱动")
            elif maker_name == 'DAHUA' and 'DAHUA' not in driver_name:
                consistency_issues.append("大华相机应使用大华驱动")
            elif maker_name == 'USB_CAMERA' and 'USB' not in driver_name:
                consistency_issues.append("USB相机应使用USB驱动")
            elif maker_name == 'IP_CAMERA' and 'IP' not in driver_name and 'RTSP' not in driver_name:
                consistency_issues.append("IP相机应使用IP或RTSP驱动")
            
            if consistency_issues:
                print("    ⚠️  配置不一致:")
                for issue in consistency_issues:
                    print(f"      - {issue}")
            else:
                print("    ✓ 制造商和驱动配置一致")
        
        # 检查网络配置的合理性
        if hasattr(device, 'ip_address') and device.ip_address:
            try:
                import ipaddress
                ip = ipaddress.ip_address(device.ip_address)
                if ip.is_private:
                    print("    ✓ IP地址为私有地址（正常）")
                else:
                    print("    ⚠️  IP地址为公网地址，请确认是否正确")
            except ValueError:
                print("    ❌ IP地址格式不正确")
        
        # 检查端口配置的合理性
        if hasattr(device, 'port') and device.port:
            port = device.port
            if 1 <= port <= 65535:
                if port in [80, 443, 8080, 554, 8554]:
                    print(f"    ✓ 端口 {port} 为常用相机端口")
                else:
                    print(f"    ⚠️  端口 {port} 不是常用相机端口")
            else:
                print(f"    ❌ 端口 {port} 超出有效范围 (1-65535)")
    
    def _check_camera_environment(self):
        """检查相机环境"""
        print("  系统环境检查:")
        
        # 检查GStreamer
        print("    检查GStreamer...")
        try:
            result = subprocess.run(['gst-inspect-1.0', '--version'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                version_line = result.stdout.split('\n')[0]
                print(f"    ✓ GStreamer 已安装: {version_line}")
                
                # 检查GStreamer插件
                self._check_gstreamer_plugins()
            else:
                print("    ❌ GStreamer 未正确安装")
                print("      建议: sudo apt install gstreamer1.0-tools gstreamer1.0-plugins-*")
        except Exception as e:
            print(f"    ❌ GStreamer 检查失败: {e}")
        
        # 检查OpenCV
        print("    检查OpenCV...")
        try:
            import cv2
            print(f"    ✓ OpenCV 版本: {cv2.__version__}")
            
            # 检查OpenCV编译信息
            build_info = cv2.getBuildInformation()
            if 'GStreamer' in build_info:
                print("    ✓ OpenCV 支持GStreamer")
            else:
                print("    ⚠️  OpenCV 可能不支持GStreamer")
                
        except ImportError:
            print("    ❌ OpenCV 未安装")
            print("      建议: pip install opencv-python")
        
        # 检查USB设备
        print("    检查USB设备...")
        try:
            result = subprocess.run(['lsusb'], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                usb_devices = result.stdout
                camera_keywords = ['camera', 'webcam', 'video', 'imaging', 'usb2.0', 'usb3.0']
                camera_found = False
                
                for line in usb_devices.split('\n'):
                    if any(keyword in line.lower() for keyword in camera_keywords):
                        print(f"    ✓ 检测到可能的相机设备: {line.strip()}")
                        camera_found = True
                
                if not camera_found:
                    print("    ⚠️  未检测到明显的USB相机设备")
                    print("      请确认相机已正确连接")
            else:
                print("    ❌ 无法检查USB设备")
        except Exception as e:
            print(f"    ❌ USB设备检查失败: {e}")
        
        # 检查网络连接（对于网络相机）
        print("    检查网络连接...")
        try:
            result = subprocess.run(['ping', '-c', '1', '8.8.8.8'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                print("    ✓ 网络连接正常")
            else:
                print("    ❌ 网络连接异常")
                print("      网络相机可能无法正常工作")
        except Exception as e:
            print(f"    ❌ 网络检查失败: {e}")
        
        # 检查系统资源
        print("    检查系统资源...")
        try:
            import psutil
            memory = psutil.virtual_memory()
            cpu_percent = psutil.cpu_percent(interval=1)
            
            print(f"    ✓ 内存使用率: {memory.percent:.1f}%")
            print(f"    ✓ CPU使用率: {cpu_percent:.1f}%")
            
            if memory.percent > 90:
                print("    ⚠️  内存使用率过高，可能影响相机性能")
            if cpu_percent > 90:
                print("    ⚠️  CPU使用率过高，可能影响相机性能")
                
        except ImportError:
            print("    ⚠️  无法检查系统资源（psutil未安装）")
        except Exception as e:
            print(f"    ❌ 系统资源检查失败: {e}")
    
    def _check_gstreamer_plugins(self):
        """检查GStreamer插件"""
        try:
            # 检查常用的相机相关插件
            plugins_to_check = [
                'v4l2src',      # Video4Linux2 source
                'rtspsrc',      # RTSP source
                'udpsrc',       # UDP source
                'tcpsrc',       # TCP source
                'jpegdec',      # JPEG decoder
                'h264parse',    # H.264 parser
                'h264dec',      # H.264 decoder
                'videoconvert', # Video converter
                'videoscale',   # Video scaler
                'autovideosink' # Auto video sink
            ]
            
            available_plugins = []
            missing_plugins = []
            
            for plugin in plugins_to_check:
                result = subprocess.run(['gst-inspect-1.0', plugin], 
                                      capture_output=True, text=True, timeout=3)
                if result.returncode == 0:
                    available_plugins.append(plugin)
                else:
                    missing_plugins.append(plugin)
            
            if available_plugins:
                print(f"    ✓ 可用插件: {', '.join(available_plugins)}")
            
            if missing_plugins:
                print(f"    ⚠️  缺失插件: {', '.join(missing_plugins)}")
                print("      建议: sudo apt install gstreamer1.0-plugins-*")
                
        except Exception as e:
            print(f"    ❌ GStreamer插件检查失败: {e}")
    
    def _connect_camera(self, device):
        """连接相机设备"""
        print(f"  步骤1: 创建相机实例...")
        try:
            camera = CameraFactory.Create(device)
            
            if not camera:
                print("  ❌ 相机工厂创建失败")
                print("  可能的原因:")
                print("    - 设备配置错误")
                print("    - 驱动不支持")
                print("    - 硬件连接问题")
                print("    - 相机工厂未正确配置")
                return None
            
            print("  ✓ 相机实例创建成功")
            print(f"    相机类型: {type(camera).__name__}")
            
        except Exception as e:
            print(f"  ❌ 相机实例创建失败: {e}")
            self._diagnose_camera_error(e)
            return None
        
        print(f"  步骤2: 初始化相机...")
        try:
            import queue
            
            result_queue = queue.Queue()
            exception_queue = queue.Queue()
            init_start_time = time.time()
            
            def init_camera():
                try:
                    print("    正在调用 init_unitl_success()...")
                    camera.init_unitl_success()
                    result_queue.put(True)
                    print("    ✓ init_unitl_success() 调用成功")
                except Exception as e:
                    print(f"    ❌ init_unitl_success() 调用失败: {e}")
                    exception_queue.put(e)
            
            # 启动初始化线程
            init_thread = threading.Thread(target=init_camera, daemon=True)
            init_thread.start()
            
            # 等待初始化完成，最多等待15秒
            print("    等待初始化完成（最多15秒）...")
            init_thread.join(timeout=15)
            init_elapsed = time.time() - init_start_time
            
            if init_thread.is_alive():
                print(f"  ❌ 相机初始化超时 ({init_elapsed:.1f}秒)")
                print("  可能的原因:")
                print("    - 设备被其他程序占用")
                print("    - 硬件连接不稳定")
                print("    - 驱动问题")
                print("    - 网络连接问题（网络相机）")
                print("    - 相机需要更长的初始化时间")
                return None
            elif not exception_queue.empty():
                error = exception_queue.get()
                print(f"  ❌ 相机初始化失败: {error}")
                print(f"    初始化耗时: {init_elapsed:.1f}秒")
                self._diagnose_camera_error(error)
                return None
            elif not result_queue.empty():
                print(f"  ✓ 相机初始化成功")
                print(f"    初始化耗时: {init_elapsed:.1f}秒")
                
                # 步骤3: 测试数据接收
                print(f"  步骤3: 测试数据接收...")
                self._test_camera_data(camera, device)
                return camera
            else:
                print("  ❌ 相机初始化未知错误")
                print(f"    初始化耗时: {init_elapsed:.1f}秒")
                return None
                
        except Exception as e:
            print(f"  ❌ 相机初始化过程异常: {e}")
            self._diagnose_camera_error(e)
            return None
    
    def _diagnose_camera_error(self, error):
        """诊断相机错误"""
        error_str = str(error).lower()
        print("  诊断结果:")
        
        if 'timeout' in error_str or '超时' in error_str:
            print("    - 连接超时，检查硬件连接")
            print("    - 检查设备是否被其他程序占用")
            print("    - 尝试重新插拔USB连接")
        elif 'permission' in error_str or '权限' in error_str:
            print("    - 权限不足，尝试使用sudo运行")
            print("    - 检查设备权限设置")
        elif 'busy' in error_str or '占用' in error_str:
            print("    - 设备被其他程序占用")
            print("    - 关闭其他相机应用程序")
        elif 'not found' in error_str or '未找到' in error_str:
            print("    - 设备未连接或驱动未安装")
            print("    - 检查USB连接")
            print("    - 安装正确的驱动程序")
        else:
            print(f"    - 未知错误: {error}")
    
    def _test_camera_data(self, camera, device):
        """测试相机数据接收"""
        try:
            print("    正在测试数据接收...")
            data_count = 0
            valid_frame_count = 0
            empty_frame_count = 0
            invalid_frame_count = 0
            start_time = time.time()
            
            # 测试更多帧以获得更准确的统计
            test_frames = 30  # 增加到30帧测试
            
            for i in range(test_frames):
                try:
                    frame = camera.get_frame()
                    if frame is not None:
                        data_count += 1
                        
                        # 详细检查帧数据质量
                        frame_quality = self._check_frame_quality(frame, i+1)
                        
                        if frame_quality['is_valid']:
                            valid_frame_count += 1
                            if valid_frame_count <= 3:  # 只显示前3帧的详细信息
                                print(f"    ✓ 第 {valid_frame_count} 帧有效: {frame_quality['size']}, 格式: {frame_quality['format']}")
                        elif frame_quality['is_empty']:
                            empty_frame_count += 1
                            if empty_frame_count <= 3:  # 只显示前3个空帧
                                print(f"    ⚠️  第 {i+1} 帧为空: {frame_quality['reason']}")
                        else:
                            invalid_frame_count += 1
                            if invalid_frame_count <= 3:  # 只显示前3个无效帧
                                print(f"    ❌ 第 {i+1} 帧无效: {frame_quality['reason']}")
                    else:
                        print(f"    ❌ 第 {i+1} 次尝试返回None")
                    
                    time.sleep(0.1)  # 100ms间隔
                    
                except Exception as e:
                    print(f"    ❌ 第 {i+1} 次获取帧时异常: {e}")
                    invalid_frame_count += 1
            
            # 计算统计信息
            elapsed_time = time.time() - start_time
            fps = data_count / elapsed_time if elapsed_time > 0 else 0
            valid_rate = (valid_frame_count / test_frames * 100) if test_frames > 0 else 0
            empty_rate = (empty_frame_count / test_frames * 100) if test_frames > 0 else 0
            invalid_rate = (invalid_frame_count / test_frames * 100) if test_frames > 0 else 0
            
            print(f"\n    === 数据接收测试结果 ===")
            print(f"    测试帧数: {test_frames}")
            print(f"    总接收帧数: {data_count}")
            print(f"    有效帧数: {valid_frame_count} ({valid_rate:.1f}%)")
            print(f"    空帧数: {empty_frame_count} ({empty_rate:.1f}%)")
            print(f"    无效帧数: {invalid_frame_count} ({invalid_rate:.1f}%)")
            print(f"    实际FPS: {fps:.2f}")
            print(f"    测试耗时: {elapsed_time:.2f}秒")
            
            # 详细诊断结果
            print(f"\n    === 诊断结果 ===")
            if valid_frame_count == 0:
                print("    ❌ 未收到任何有效图像")
                print("    可能的原因:")
                print("      - 相机硬件故障")
                print("      - 驱动问题")
                print("      - 配置参数错误")
                print("      - 相机被其他程序占用")
            elif valid_rate < 50:
                print("    ⚠️  有效帧率过低")
                print("    可能的原因:")
                print("      - 相机性能不足")
                print("      - 系统资源不足")
                print("      - 网络带宽限制")
                print("      - 相机设置问题")
            elif empty_rate > 30:
                print("    ⚠️  空帧率过高")
                print("    可能的原因:")
                print("      - 相机未正确初始化")
                print("      - 曝光时间设置问题")
                print("      - 相机驱动问题")
            elif invalid_rate > 20:
                print("    ⚠️  无效帧率过高")
                print("    可能的原因:")
                print("      - 图像数据损坏")
                print("      - 内存不足")
                print("      - 数据传输问题")
            else:
                print("    ✓ 相机数据接收正常")
                print("    建议:")
                print("      - 相机可以正常使用")
                print("      - 心跳检测应该能正常工作")
            
            # 保存测试样本
            if valid_frame_count > 0:
                self._save_test_samples(camera, device)
            
            # 生成最终测试报告
            self._generate_final_report(device, valid_frame_count, test_frames, fps, valid_rate)
                
        except Exception as e:
            print(f"  ❌ 数据接收测试失败: {e}")
            import traceback
            print(f"  详细错误信息:\n{traceback.format_exc()}")
        finally:
            try:
                if hasattr(camera, 'close'):
                    camera.close()
                elif hasattr(camera, 'quit'):
                    camera.quit()
            except:
                pass
    
    def _generate_final_report(self, device, valid_frame_count, test_frames, fps, valid_rate):
        """生成最终测试报告"""
        print(f"\n    === C21相机最终测试报告 ===")
        print(f"    设备名称: {device.name}")
        print(f"    设备ID: {device.id}")
        print(f"    制造商: {device.maker.name if device.maker else '未设置'}")
        print(f"    驱动: {device.driver.name if device.driver else '未设置'}")
        print(f"    测试结果: {valid_frame_count}/{test_frames} 帧有效 ({valid_rate:.1f}%)")
        print(f"    实际FPS: {fps:.2f}")
        
        # 判断相机状态
        if valid_frame_count == 0:
            print(f"    ❌ 测试结论: 相机无法正常工作")
            print(f"    问题分析:")
            print(f"      - 相机硬件可能故障")
            print(f"      - 驱动配置可能错误")
            print(f"      - 网络连接可能有问题（网络相机）")
            print(f"      - 相机被其他程序占用")
            print(f"    建议:")
            print(f"      - 检查硬件连接")
            print(f"      - 重启相机设备")
            print(f"      - 检查网络连接（网络相机）")
            print(f"      - 关闭其他相机应用程序")
        elif valid_rate < 50:
            print(f"    ⚠️  测试结论: 相机工作不稳定")
            print(f"    问题分析:")
            print(f"      - 相机性能不足")
            print(f"      - 系统资源不足")
            print(f"      - 网络带宽限制（网络相机）")
            print(f"    建议:")
            print(f"      - 降低相机分辨率或帧率")
            print(f"      - 释放系统资源")
            print(f"      - 检查网络带宽（网络相机）")
        else:
            print(f"    ✓ 测试结论: 相机工作正常")
            print(f"    建议:")
            print(f"      - 相机可以正常使用")
            print(f"      - 心跳检测应该能正常工作")
            print(f"      - 可以集成到人员检测系统中")
        
        print(f"    === 报告结束 ===")
    
    def _check_frame_quality(self, frame, frame_num):
        """检查帧数据质量"""
        quality_info = {
            'is_valid': False,
            'is_empty': False,
            'reason': '',
            'size': '',
            'format': ''
        }
        
        try:
            # 检查帧是否为None
            if frame is None:
                quality_info['reason'] = '帧为None'
                return quality_info
            
            # 检查帧是否有frame属性
            if not hasattr(frame, 'frame'):
                quality_info['reason'] = '帧对象没有frame属性'
                return quality_info
            
            # 检查frame属性是否为None
            if frame.frame is None:
                quality_info['is_empty'] = True
                quality_info['reason'] = 'frame属性为None'
                return quality_info
            
            # 检查图像数据
            img = frame.frame
            
            # 检查图像尺寸
            if hasattr(img, 'size') and img.size == 0:
                quality_info['is_empty'] = True
                quality_info['reason'] = '图像尺寸为0'
                return quality_info
            
            # 检查图像形状（如果是numpy数组）
            if hasattr(img, 'shape'):
                if len(img.shape) < 2:
                    quality_info['reason'] = f'图像维度不足: {img.shape}'
                    return quality_info
                
                height, width = img.shape[:2]
                if height == 0 or width == 0:
                    quality_info['is_empty'] = True
                    quality_info['reason'] = f'图像尺寸为0: {width}x{height}'
                    return quality_info
                
                quality_info['size'] = f'{width}x{height}'
                quality_info['format'] = f'{len(img.shape)}D'
                
                # 检查图像是否全黑或全白（可能的异常情况）
                if len(img.shape) == 3:  # 彩色图像
                    # 计算图像统计信息
                    mean_val = img.mean()
                    std_val = img.std()
                    
                    if mean_val < 5 and std_val < 5:
                        quality_info['is_empty'] = True
                        quality_info['reason'] = f'图像全黑 (均值: {mean_val:.2f}, 标准差: {std_val:.2f})'
                        return quality_info
                    elif mean_val > 250 and std_val < 5:
                        quality_info['is_empty'] = True
                        quality_info['reason'] = f'图像全白 (均值: {mean_val:.2f}, 标准差: {std_val:.2f})'
                        return quality_info
                
                # 图像质量正常
                quality_info['is_valid'] = True
                return quality_info
            else:
                quality_info['reason'] = '图像对象没有shape属性'
                return quality_info
                
        except Exception as e:
            quality_info['reason'] = f'检查过程中异常: {e}'
            return quality_info
    
    def _save_test_samples(self, camera, device):
        """保存测试样本图像"""
        try:
            print("    正在保存测试样本...")
            
            # 创建保存目录
            save_dir = f"/tmp/camera_test_samples/{device.name}"
            os.makedirs(save_dir, exist_ok=True)
            
            # 保存3张样本图像
            for i in range(3):
                try:
                    frame = camera.get_frame()
                    if frame and frame.frame is not None:
                        img = frame.frame
                        
                        # 如果是numpy数组，直接保存
                        if hasattr(img, 'shape'):
                            timestamp = datetime.now().strftime('%H%M%S_%f')[:-3]
                            filename = f"{save_dir}/sample_{i+1}_{timestamp}.jpg"
                            
                            # 使用OpenCV保存
                            import cv2
                            cv2.imwrite(filename, img)
                            print(f"    ✓ 已保存样本图像: {filename}")
                        else:
                            print(f"    ⚠️  第{i+1}张图像格式不支持保存")
                    
                    time.sleep(0.2)  # 间隔200ms
                    
                except Exception as e:
                    print(f"    ❌ 保存第{i+1}张样本图像失败: {e}")
            
        except Exception as e:
            print(f"    ❌ 保存测试样本失败: {e}")

    def _test_imu(self, device):
        """测试IMU设备"""
        print(f"\n=== 测试IMU设备: {device.name} ===")
        
        # 1. 检查设备配置
        print("1. 检查设备配置...")
        self._check_imu_config(device)
        
        # 2. 检查系统环境
        print("\n2. 检查系统环境...")
        self._check_imu_environment()
        
        # 3. 尝试连接设备
        print("\n3. 尝试连接设备...")
        self._connect_imu(device)
    
    def _check_imu_config(self, device):
        """检查IMU配置"""
        print(f"  设备ID: {device.id}")
        print(f"  制造商: {device.maker.name if device.maker else '未设置'}")
        print(f"  驱动: {device.driver.name if device.driver else '未设置'}")
        print(f"  串口: {device.serial_port if hasattr(device, 'serial_port') else '未设置'}")
        print(f"  波特率: {device.baud_rate if hasattr(device, 'baud_rate') else '未设置'}")
        
        # 检查必要配置
        issues = []
        if not device.maker:
            issues.append("制造商未设置")
        if not device.driver:
            issues.append("驱动未设置")
        if not hasattr(device, 'serial_port') or not device.serial_port:
            issues.append("串口未设置")
        
        if issues:
            print("  ❌ 配置问题:")
            for issue in issues:
                print(f"    - {issue}")
        else:
            print("  ✓ 配置正常")
    
    def _check_imu_environment(self):
        """检查IMU环境"""
        # 检查串口设备
        try:
            result = subprocess.run(['ls', '/dev/tty*'], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                tty_devices = result.stdout
                if 'ttyUSB' in tty_devices or 'ttyACM' in tty_devices:
                    print("  ✓ 检测到串口设备")
                else:
                    print("  ⚠️  未检测到USB串口设备")
            else:
                print("  ❌ 无法检查串口设备")
        except Exception as e:
            print(f"  ❌ 串口设备检查失败: {e}")
        
        # 检查pyserial
        try:
            import serial
            print(f"  ✓ pyserial 已安装")
        except ImportError:
            print("  ❌ pyserial 未安装")
    
    def _connect_imu(self, device):
        """连接IMU设备"""
        try:
            print(f"  正在创建IMU实例...")
            imu = ImuFactory.Create(device)
            
            if not imu:
                print("  ❌ IMU工厂创建失败")
                print("  可能的原因:")
                print("    - 设备配置错误")
                print("    - 驱动不支持")
                print("    - 硬件连接问题")
                return
            
            print("  ✓ IMU实例创建成功")
            
            # 尝试连接
            print("  正在连接IMU...")
            imu.connect()
            print("  ✓ IMU连接成功")
            
            # 测试数据接收
            print("  测试数据接收...")
            self._test_imu_data(imu, device)
                
        except Exception as e:
            print(f"  ❌ IMU连接失败: {e}")
            self._diagnose_imu_error(e)
    
    def _diagnose_imu_error(self, error):
        """诊断IMU错误"""
        error_str = str(error).lower()
        print("  诊断结果:")
        
        if 'timeout' in error_str or '超时' in error_str:
            print("    - 连接超时，检查串口连接")
            print("    - 检查波特率设置")
            print("    - 检查设备是否被其他程序占用")
        elif 'permission' in error_str or '权限' in error_str:
            print("    - 权限不足，尝试使用sudo运行")
            print("    - 检查串口权限设置")
        elif 'busy' in error_str or '占用' in error_str:
            print("    - 串口被其他程序占用")
            print("    - 关闭其他串口应用程序")
        elif 'not found' in error_str or '未找到' in error_str:
            print("    - 串口设备未连接")
            print("    - 检查USB连接")
            print("    - 检查设备驱动")
        else:
            print(f"    - 未知错误: {error}")
    
    def _test_imu_data(self, imu, device):
        """测试IMU数据接收"""
        try:
            print("    正在测试数据接收...")
            data_count = 0
            
            for i in range(10):  # 测试10次
                data = imu.read_data()
                if data is not None:
                    data_count += 1
                    print(f"    收到第 {data_count} 次数据")
                else:
                    print(f"    第 {i+1} 次尝试未收到数据")
                time.sleep(0.1)
            
            if data_count > 0:
                print(f"  ✓ 数据接收正常，成功接收 {data_count}/10 次数据")
            else:
                print("  ❌ 未收到任何数据")
                print("  可能的原因:")
                print("    - 设备硬件故障")
                print("    - 通信协议问题")
                print("    - 配置参数错误")
                
        except Exception as e:
            print(f"  ❌ 数据接收测试失败: {e}")
        finally:
            try:
                if hasattr(imu, 'close'):
                    imu.close()
                elif hasattr(imu, 'disconnect'):
                    imu.disconnect()
            except:
                pass

    def _test_lidar(self, device):
        """测试激光雷达设备"""
        print(f"\n=== 测试激光雷达设备: {device.name} ===")
        
        # 1. 检查设备配置
        print("1. 检查设备配置...")
        self._check_lidar_config(device)
        
        # 2. 检查系统环境
        print("\n2. 检查系统环境...")
        self._check_lidar_environment()
        
        # 3. 尝试连接设备
        print("\n3. 尝试连接设备...")
        self._connect_lidar(device)
    
    def _check_lidar_config(self, device):
        """检查激光雷达配置"""
        print(f"  设备ID: {device.id}")
        print(f"  制造商: {device.maker.name if device.maker else '未设置'}")
        print(f"  驱动: {device.driver.name if device.driver else '未设置'}")
        print(f"  IP地址: {device.ip if hasattr(device, 'ip') else '未设置'}")
        print(f"  广播码: {device.broadcast_code if hasattr(device, 'broadcast_code') else '未设置'}")
        
        # 检查必要配置
        issues = []
        if not device.maker:
            issues.append("制造商未设置")
        if not device.driver:
            issues.append("驱动未设置")
        
        if device.maker and device.maker.name == "LIVOX":
            if device.driver and device.driver.name == "LIVOX_ROS_DRIVER2":
                if not hasattr(device, 'ip') or not device.ip:
                    issues.append("IP地址未设置")
            elif device.driver and device.driver.name == "LIVOX_ROS2_DRIVER":
                if not hasattr(device, 'broadcast_code') or not device.broadcast_code:
                    issues.append("广播码未设置")
        
        if issues:
            print("  ❌ 配置问题:")
            for issue in issues:
                print(f"    - {issue}")
        else:
            print("  ✓ 配置正常")
    
    def _check_lidar_environment(self):
        """检查激光雷达环境"""
        # 检查网络连接
        try:
            result = subprocess.run(['ping', '-c', '1', '8.8.8.8'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                print("  ✓ 网络连接正常")
            else:
                print("  ❌ 网络连接异常")
        except Exception as e:
            print(f"  ❌ 网络检查失败: {e}")
        
        # 检查ROS2环境
        try:
            result = subprocess.run(['ros2', '--version'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                print("  ✓ ROS2 已安装")
            else:
                print("  ❌ ROS2 未安装或未正确配置")
        except Exception as e:
            print(f"  ❌ ROS2 检查失败: {e}")
    
    def _connect_lidar(self, device):
        """连接激光雷达设备"""
        try:
            print(f"  正在测试激光雷达连接...")
            
            if device.maker and device.maker.name == "LIVOX":
                if device.driver and device.driver.name == "LIVOX_ROS_DRIVER2":
                    # 使用IP地址连接
                    if hasattr(device, 'ip') and device.ip:
                        # 测试网络连接
                        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                        sock.settimeout(5)
                        result = sock.connect_ex((device.ip, 56000))  # Livox默认端口
                        sock.close()
                        
                        if result == 0:
                            print(f"  ✓ 激光雷达网络连接成功 ({device.ip}:56000)")
                            print("  建议:")
                            print("    - 启动对应的ROS2驱动节点")
                            print("    - 检查话题数据是否正常")
                        else:
                            print(f"  ❌ 激光雷达网络连接失败: {device.ip}:56000")
                            print("  可能的原因:")
                            print("    - 设备未开机")
                            print("    - 网络配置错误")
                            print("    - 防火墙阻止连接")
                    else:
                        print("  ❌ IP地址未配置")
                elif device.driver and device.driver.name == "LIVOX_ROS2_DRIVER":
                    # 使用广播码连接
                    if hasattr(device, 'broadcast_code') and device.broadcast_code:
                        print(f"  ✓ 激光雷达配置正常 (广播码: {device.broadcast_code})")
                        print("  建议:")
                        print("    - 启动对应的ROS2驱动节点")
                        print("    - 检查设备是否在广播范围内")
                        print("    - 检查话题数据是否正常")
                    else:
                        print("  ❌ 广播码未配置")
                else:
                    print(f"  ❌ 不支持的驱动类型: {device.driver.name if device.driver else '未设置'}")
            else:
                print(f"  ❌ 不支持的制造商: {device.maker.name if device.maker else '未设置'}")
                
        except Exception as e:
            print(f"  ❌ 激光雷达连接测试失败: {e}")
    
    def _test_plc(self, device):
        """测试PLC设备"""
        print(f"\n=== 测试PLC设备: {device.name} ===")
        
        # 1. 检查设备配置
        print("1. 检查设备配置...")
        self._check_plc_config(device)
        
        # 2. 检查系统环境
        print("\n2. 检查系统环境...")
        self._check_plc_environment()
        
        # 3. 尝试连接设备
        print("\n3. 尝试连接设备...")
        self._connect_plc(device)
    
    def _check_plc_config(self, device):
        """检查PLC配置"""
        print(f"  设备ID: {device.id}")
        print(f"  制造商: {device.maker.name if device.maker else '未设置'}")
        print(f"  驱动: {device.driver.name if device.driver else '未设置'}")
        print(f"  串口: {device.serial_port if hasattr(device, 'serial_port') else '未设置'}")
        print(f"  波特率: {device.baud_rate if hasattr(device, 'baud_rate') else '未设置'}")
        print(f"  IP地址: {device.ip_address if hasattr(device, 'ip_address') else '未设置'}")
        print(f"  端口: {device.port if hasattr(device, 'port') else '未设置'}")
        
        # 检查必要配置
        issues = []
        if not device.maker:
            issues.append("制造商未设置")
        if not device.driver:
            issues.append("驱动未设置")
        
        # 检查连接方式配置
        has_serial = hasattr(device, 'serial_port') and device.serial_port
        has_network = hasattr(device, 'ip_address') and device.ip_address
        
        if not has_serial and not has_network:
            issues.append("未配置串口或网络连接")
        
        if issues:
            print("  ❌ 配置问题:")
            for issue in issues:
                print(f"    - {issue}")
        else:
            print("  ✓ 配置正常")
    
    def _check_plc_environment(self):
        """检查PLC环境"""
        # 检查串口设备
        try:
            result = subprocess.run(['ls', '/dev/tty*'], capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                tty_devices = result.stdout
                if 'ttyUSB' in tty_devices or 'ttyACM' in tty_devices:
                    print("  ✓ 检测到串口设备")
                else:
                    print("  ⚠️  未检测到USB串口设备")
            else:
                print("  ❌ 无法检查串口设备")
        except Exception as e:
            print(f"  ❌ 串口设备检查失败: {e}")
        
        # 检查网络连接
        try:
            result = subprocess.run(['ping', '-c', '1', '8.8.8.8'], 
                                  capture_output=True, text=True, timeout=5)
            if result.returncode == 0:
                print("  ✓ 网络连接正常")
            else:
                print("  ❌ 网络连接异常")
        except Exception as e:
            print(f"  ❌ 网络检查失败: {e}")
    
    def _connect_plc(self, device):
        """连接PLC设备"""
        try:
            print(f"  正在测试PLC连接...")
            
            # 测试串口连接
            if hasattr(device, 'serial_port') and device.serial_port:
                try:
                    ser = serial.Serial(device.serial_port, device.baud_rate or 9600, timeout=5)
                    ser.close()
                    print(f"  ✓ PLC串口连接成功 ({device.serial_port})")
                except Exception as e:
                    print(f"  ❌ PLC串口连接失败: {e}")
                    print("  可能的原因:")
                    print("    - 串口被其他程序占用")
                    print("    - 波特率设置错误")
                    print("    - 设备未连接")
            
            # 测试网络连接
            if hasattr(device, 'ip_address') and device.ip_address:
                try:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.settimeout(5)
                    result = sock.connect_ex((device.ip_address, device.port or 502))
                    sock.close()
                    
                    if result == 0:
                        print(f"  ✓ PLC网络连接成功 ({device.ip_address}:{device.port or 502})")
                    else:
                        print(f"  ❌ PLC网络连接失败: {device.ip_address}:{device.port or 502}")
                        print("  可能的原因:")
                        print("    - 设备未开机")
                        print("    - 网络配置错误")
                        print("    - 防火墙阻止连接")
                except Exception as e:
                    print(f"  ❌ PLC网络连接测试失败: {e}")
                    
        except Exception as e:
            print(f"  ❌ PLC连接测试失败: {e}")



def main():
    """主函数"""
    print("=== RTG单个设备连接测试 ===")
    print("配置ID: 1 (固定)")
    print()
    
    # 直接输入设备名称，不需要命令行参数
    device_name = input("请输入设备名称 (例如: C21, L10 等): ").strip()
    
    if not device_name:
        print("未输入设备名称，将显示可用设备列表")
        device_name = None
    
    print()
    
    try:
        # 创建测试器，配置ID固定为1
        tester = CheckSingleDevice(config_id=1, device_name=device_name)
    except KeyboardInterrupt:
        print("\n测试被用户中断")
    except Exception as e:
        print(f"测试过程中发生错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()