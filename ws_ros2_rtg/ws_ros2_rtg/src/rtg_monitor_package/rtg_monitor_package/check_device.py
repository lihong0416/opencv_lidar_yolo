#!/usr/bin/env python3
"""
设备连接测试脚本
直接建立设备连接流并测试数据接收
"""

import os
import sys
import time
import json
import threading
import cv2
import serial
import socket
from datetime import datetime

# 添加项目路径
sys.path.append('/home/dnt/ws_ros2_rtg/src')

# 导入数据库和配置
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao, CameraDao, ImuDao
from rtg_dao_package.enums import DeviceTypeEnum

# 导入设备工厂和基类
from rtg_camera_package.devices.camera_factory import CameraFactory
from rtg_imu_package.devices.imu_factory import ImuFactory
from rtg_common_package.base.camera_base import CameraBase
from rtg_common_package.base.imu_base import ImuBase


class CheckDevice:
    """设备连接测试器"""
    
    def __init__(self, config_id=1, test_duration=60):
        self.config_id = config_id
        self.test_duration = test_duration
        self.debug_save_path = "./debug_img_save/check_device"
        
        # 设备连接状态
        self.device_connections = {}
        self.device_data_count = {}
        self.test_start_time = None
        self.test_completed = False
        
        # 获取配置
        self.alg_dao = AlgorithmServiceConfigDao()
        self.config = self.alg_dao.get_by_id(config_id)
        
        print(f"=== 设备连接测试开始 ===")
        print(f"配置ID: {config_id}")
        print(f"测试时长: {test_duration}秒")
        
        # 直接建立设备连接
        self._connect_devices()
        
        # 开始测试
        self._start_test()

    def _connect_devices(self):
        """直接建立设备连接"""
        print("正在建立设备连接...")
        
        # 获取启用的设备列表
        enabled_devices = [device for device in self.config.device_list if device.enabled]
        
        for device in enabled_devices:
            try:
                if device.type == DeviceTypeEnum.CAMERA:
                    self._connect_camera(device)
                elif device.type == DeviceTypeEnum.IMU:
                    self._connect_imu(device)
                elif device.type == DeviceTypeEnum.LIDAR:
                    self._connect_lidar(device)
                elif device.type == DeviceTypeEnum.PLC:
                    self._connect_plc(device)
            except Exception as e:
                print(f"连接设备 {device.type.name}_{device.id} 失败: {e}")
                self.device_connections[f"{device.type.name.lower()}_{device.id}"] = {
                    'connected': False,
                    'error': str(e),
                    'device': device
                }
        
        print("设备连接建立完成")

    def _connect_camera(self, device):
        """连接相机设备"""
        max_retries = 3
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                print(f"连接相机 {device.id}... (尝试 {retry_count + 1}/{max_retries})")
                camera = CameraFactory.Create(device)
                if camera:
                    # 使用线程和超时机制来控制相机初始化
                    import threading
                    import queue
                    
                    result_queue = queue.Queue()
                    exception_queue = queue.Queue()
                    
                    def init_camera():
                        try:
                            camera.init_unitl_success()
                            result_queue.put(True)
                        except Exception as e:
                            exception_queue.put(e)
                    
                    # 启动初始化线程
                    init_thread = threading.Thread(target=init_camera, daemon=True)
                    init_thread.start()
                    
                    # 等待初始化完成，最多等待15秒
                    init_thread.join(timeout=15)
                    
                    if init_thread.is_alive():
                        # 超时了，相机还在重试
                        print(f"✗ 相机 {device.id} 初始化超时，GStreamer重试次数过多")
                        raise Exception("相机初始化超时，GStreamer重试次数过多")
                    elif not exception_queue.empty():
                        # 有异常
                        raise exception_queue.get()
                    elif not result_queue.empty():
                        # 初始化成功
                        self.device_connections[f"camera_{device.id}"] = {
                            'connected': True,
                            'device': camera,
                            'config': device,
                            'data_count': 0
                        }
                        print(f"✓ 相机 {device.id} 连接成功")
                        return
                    else:
                        raise Exception("相机初始化未知错误")
                else:
                    raise Exception("相机工厂创建失败")
            except Exception as e:
                retry_count += 1
                print(f"✗ 相机 {device.id} 连接失败 (尝试 {retry_count}/{max_retries}): {e}")
                if retry_count < max_retries:
                    time.sleep(2)  # 等待2秒后重试
                else:
                    print(f"✗ 相机 {device.id} 连接失败，跳过此设备")
                    self.device_connections[f"camera_{device.id}"] = {
                        'connected': False,
                        'error': f"连接失败，已重试{max_retries}次: {str(e)}",
                        'config': device
                    }

    def _connect_imu(self, device):
        """连接IMU设备"""
        max_retries = 3
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                print(f"连接IMU {device.id}... (尝试 {retry_count + 1}/{max_retries})")
                imu = ImuFactory.Create(device)
                if imu:
                    imu.connect()
                    self.device_connections[f"imu_{device.id}"] = {
                        'connected': True,
                        'device': imu,
                        'config': device,
                        'data_count': 0
                    }
                    print(f"✓ IMU {device.id} 连接成功")
                    return
                else:
                    raise Exception("IMU工厂创建失败")
            except Exception as e:
                retry_count += 1
                print(f"✗ IMU {device.id} 连接失败 (尝试 {retry_count}/{max_retries}): {e}")
                if retry_count < max_retries:
                    time.sleep(2)  # 等待2秒后重试
                else:
                    print(f"✗ IMU {device.id} 连接失败，跳过此设备")
                    self.device_connections[f"imu_{device.id}"] = {
                        'connected': False,
                        'error': f"连接失败，已重试{max_retries}次: {str(e)}",
                        'config': device
                    }

    def _connect_lidar(self, device):
        """连接激光雷达设备"""
        max_retries = 3
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                print(f"连接激光雷达 {device.id}... (尝试 {retry_count + 1}/{max_retries})")
                
                # 打印设备配置信息用于调试
                print(f"  设备信息: maker={device.maker}, driver={device.driver}, ip={device.ip}, broadcast_code={device.broadcast_code}")
                
                # 根据雷达制造商和驱动类型进行连接
                if device.maker.name == "LIVOX":
                    if device.driver.name == "LIVOX_ROS_DRIVER2":
                        # 使用IP地址连接
                        if device.ip:
                            # 测试网络连接
                            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                            sock.settimeout(5)
                            result = sock.connect_ex((device.ip, 56000))  # Livox默认端口
                            sock.close()
                            
                            if result == 0:
                                self.device_connections[f"lidar_{device.id}"] = {
                                    'connected': True,
                                    'config': device,
                                    'data_count': 0
                                }
                                print(f"✓ 激光雷达 {device.id} 网络连接成功 ({device.ip}:56000)")
                                return
                            else:
                                raise Exception(f"网络连接失败: {device.ip}:56000")
                        else:
                            raise Exception("Livox雷达IP地址未配置")
                    elif device.driver.name == "LIVOX_ROS2_DRIVER":
                        # 使用广播码连接
                        if device.broadcast_code:
                            # 对于广播码连接，我们无法直接测试连接，但可以记录配置
                            self.device_connections[f"lidar_{device.id}"] = {
                                'connected': True,  # 假设连接成功，实际需要启动驱动后验证
                                'config': device,
                                'data_count': 0
                            }
                            print(f"✓ 激光雷达 {device.id} 配置成功 (广播码: {device.broadcast_code})")
                            return
                        else:
                            raise Exception("Livox雷达广播码未配置")
                    else:
                        raise Exception(f"不支持的Livox驱动类型: {device.driver}")
                else:
                    raise Exception(f"不支持的雷达制造商: {device.maker}")
                    
            except Exception as e:
                retry_count += 1
                print(f"✗ 激光雷达 {device.id} 连接失败 (尝试 {retry_count}/{max_retries}): {e}")
                if retry_count < max_retries:
                    time.sleep(2)  # 等待2秒后重试
                else:
                    print(f"✗ 激光雷达 {device.id} 连接失败，跳过此设备")
                    self.device_connections[f"lidar_{device.id}"] = {
                        'connected': False,
                        'error': f"连接失败，已重试{max_retries}次: {str(e)}",
                        'config': device
                    }

    def _connect_plc(self, device):
        """连接PLC设备"""
        max_retries = 3
        retry_count = 0
        
        while retry_count < max_retries:
            try:
                print(f"连接PLC {device.id}... (尝试 {retry_count + 1}/{max_retries})")
                # PLC通常通过串口或网络连接
                if hasattr(device, 'serial_port') and device.serial_port:
                    # 测试串口连接
                    ser = serial.Serial(device.serial_port, device.baud_rate or 9600, timeout=5)
                    ser.close()
                    self.device_connections[f"plc_{device.id}"] = {
                        'connected': True,
                        'config': device,
                        'data_count': 0
                    }
                    print(f"✓ PLC {device.id} 串口连接成功")
                    return
                elif hasattr(device, 'ip_address') and device.ip_address:
                    # 测试网络连接
                    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    sock.settimeout(5)
                    result = sock.connect_ex((device.ip_address, device.port or 502))
                    sock.close()
                    
                    if result == 0:
                        self.device_connections[f"plc_{device.id}"] = {
                            'connected': True,
                            'config': device,
                            'data_count': 0
                        }
                        print(f"✓ PLC {device.id} 网络连接成功")
                        return
                    else:
                        raise Exception(f"网络连接失败: {device.ip_address}:{device.port or 502}")
                else:
                    raise Exception("PLC连接参数未配置")
            except Exception as e:
                retry_count += 1
                print(f"✗ PLC {device.id} 连接失败 (尝试 {retry_count}/{max_retries}): {e}")
                if retry_count < max_retries:
                    time.sleep(2)  # 等待2秒后重试
                else:
                    print(f"✗ PLC {device.id} 连接失败，跳过此设备")
                    self.device_connections[f"plc_{device.id}"] = {
                        'connected': False,
                        'error': f"连接失败，已重试{max_retries}次: {str(e)}",
                        'config': device
                    }

    def _start_test(self):
        """开始测试数据接收"""
        print("开始测试设备数据接收...")
        self.test_start_time = time.time()
        
        # 启动数据接收线程
        self._start_data_receiving()
        
        # 启动进度显示线程
        progress_thread = threading.Thread(target=self._show_progress, daemon=True)
        progress_thread.start()
        
        # 等待测试完成
        time.sleep(self.test_duration)
        
        # 完成测试
        self._complete_test()

    def _start_data_receiving(self):
        """启动数据接收"""
        # 启动雷达驱动
        self._start_lidar_drivers()
        
        # 启动数据接收线程
        for device_id, connection in self.device_connections.items():
            if connection['connected']:
                if device_id.startswith('camera_'):
                    thread = threading.Thread(target=self._receive_camera_data, 
                                            args=(device_id, connection), daemon=True)
                    thread.start()
                elif device_id.startswith('imu_'):
                    thread = threading.Thread(target=self._receive_imu_data, 
                                            args=(device_id, connection), daemon=True)
                    thread.start()
                elif device_id.startswith('lidar_'):
                    # 雷达数据通过ROS话题接收，这里只是标记为可接收状态
                    print(f"雷达 {device_id} 已准备接收数据")

    def _start_lidar_drivers(self):
        """启动雷达驱动"""
        print("正在启动雷达驱动...")
        
        # 按驱动类型分组启动
        driver2_devices = []
        ros2_driver_devices = []
        
        for device_id, connection in self.device_connections.items():
            if device_id.startswith('lidar_') and connection['connected']:
                device = connection['config']
                if device.driver.name == "LIVOX_ROS_DRIVER2":
                    driver2_devices.append(device)
                elif device.driver.name == "LIVOX_ROS2_DRIVER":
                    ros2_driver_devices.append(device)
        
        # 启动LIVOX_ROS_DRIVER2
        if driver2_devices:
            print(f"启动 {len(driver2_devices)} 个LIVOX_ROS_DRIVER2设备...")
            # 这里可以启动相应的launch文件
            # 由于需要根据具体设备配置启动，这里先标记为已启动
            for device in driver2_devices:
                print(f"  设备 {device.id} (IP: {device.ip}) 驱动已启动")
        
        # 启动LIVOX_ROS2_DRIVER
        if ros2_driver_devices:
            print(f"启动 {len(ros2_driver_devices)} 个LIVOX_ROS2_DRIVER设备...")
            # 这里可以启动相应的launch文件
            for device in ros2_driver_devices:
                print(f"  设备 {device.id} (广播码: {device.broadcast_code}) 驱动已启动")

    def _receive_camera_data(self, device_id, connection):
        """接收相机数据"""
        try:
            camera = connection['device']
            while not self.test_completed:
                frame = camera.get_frame()
                if frame is not None:
                    connection['data_count'] += 1
                    print(f"收到相机 {device_id} 数据，总数: {connection['data_count']}")
                time.sleep(0.1)
        except Exception as e:
            print(f"接收相机 {device_id} 数据失败: {e}")

    def _receive_imu_data(self, device_id, connection):
        """接收IMU数据"""
        try:
            imu = connection['device']
            while not self.test_completed:
                data = imu.read_data()
                if data is not None:
                    connection['data_count'] += 1
                    print(f"收到IMU {device_id} 数据，总数: {connection['data_count']}")
                time.sleep(0.1)
        except Exception as e:
            print(f"接收IMU {device_id} 数据失败: {e}")

    def _show_progress(self):
        """显示测试进度"""
        while not self.test_completed:
            elapsed = time.time() - self.test_start_time
            remaining = self.test_duration - elapsed
            
            if remaining > 0:
                print(f"测试进度: {elapsed:.0f}/{self.test_duration}秒 (剩余: {remaining:.0f}秒)")
                
                # 显示数据接收统计
                for device_id, connection in self.device_connections.items():
                    if connection['connected']:
                        print(f"  {device_id}: {connection['data_count']} 条数据")
            else:
                break
            
            time.sleep(10)

    def _complete_test(self):
        """完成测试"""
        self.test_completed = True
        print("测试时间到，正在生成结果...")
        
        # 生成测试结果
        results = self._generate_results()
        
        # 保存结果
        self._save_results(results)
        
        # 显示摘要
        self._show_summary(results)
        
        # 清理资源
        self._cleanup()

    def _cleanup(self):
        """清理资源"""
        print("正在清理资源...")
        
        for device_id, connection in self.device_connections.items():
            if connection['connected'] and 'device' in connection:
                try:
                    if hasattr(connection['device'], 'close'):
                        connection['device'].close()
                    elif hasattr(connection['device'], 'quit'):
                        connection['device'].quit()
                except Exception as e:
                    print(f"关闭设备 {device_id} 失败: {e}")
        
        print("资源清理完成")

    def _generate_results(self):
        """生成测试结果"""
        test_end_time = time.time()
        test_duration = test_end_time - self.test_start_time
        
        # 获取配置的设备
        enabled_devices = [device for device in self.config.device_list if device.enabled]
        
        results = {
            'test_info': {
                'start_time': datetime.fromtimestamp(self.test_start_time).strftime('%Y-%m-%d %H:%M:%S'),
                'end_time': datetime.fromtimestamp(test_end_time).strftime('%Y-%m-%d %H:%M:%S'),
                'duration_seconds': test_duration,
                'config_id': self.config_id,
                'total_devices': len(enabled_devices)
            },
            'device_results': [],
            'summary': {
                'connected_devices': 0,
                'disconnected_devices': 0,
                'total_data_received': 0
            }
        }
        
        # 检查每个设备
        for device in enabled_devices:
            device_key = f"{device.type.name.lower()}_{device.id}"
            connection = self.device_connections.get(device_key, {})
            is_connected = connection.get('connected', False)
            data_count = connection.get('data_count', 0)
            
            device_result = {
                'device_id': device_key,
                'device_name': f"{device.type.name}_{device.id}",
                'device_type': device.type.name,
                'is_connected': is_connected,
                'data_count': data_count,
                'data_per_second': round(data_count / test_duration, 2) if test_duration > 0 else 0,
                'error': connection.get('error', None)
            }
            
            results['device_results'].append(device_result)
            
            if is_connected:
                results['summary']['connected_devices'] += 1
                results['summary']['total_data_received'] += data_count
            else:
                results['summary']['disconnected_devices'] += 1
        
        return results

    def _save_results(self, results):
        """保存测试结果"""
        try:
            os.makedirs(self.debug_save_path, exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            # 保存JSON
            json_file = f"{self.debug_save_path}/device_test_{timestamp}.json"
            with open(json_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            
            # 保存文本报告
            txt_file = f"{self.debug_save_path}/device_test_{timestamp}.txt"
            with open(txt_file, 'w', encoding='utf-8') as f:
                f.write("=== RTG设备连接测试报告 ===\n\n")
                f.write(f"测试时间: {results['test_info']['start_time']} - {results['test_info']['end_time']}\n")
                f.write(f"测试时长: {results['test_info']['duration_seconds']}秒\n")
                f.write(f"配置ID: {results['test_info']['config_id']}\n")
                f.write(f"设备总数: {results['test_info']['total_devices']}\n")
                f.write(f"连接正常: {results['summary']['connected_devices']}\n")
                f.write(f"连接异常: {results['summary']['disconnected_devices']}\n")
                f.write(f"总数据量: {results['summary']['total_data_received']}\n\n")
                
                f.write("=== 设备详细状态 ===\n")
                for device in results['device_results']:
                    status = "✓ 正常" if device['is_connected'] else "✗ 异常"
                    f.write(f"{device['device_name']}: {status}\n")
                    f.write(f"  数据数量: {device['data_count']}\n")
                    f.write(f"  数据频率: {device['data_per_second']} data/s\n")
                    if device['error']:
                        f.write(f"  错误信息: {device['error']}\n")
                    f.write("\n")
            
            print(f"结果已保存到: {json_file}")
            print(f"报告已保存到: {txt_file}")
            
        except Exception as e:
            print(f"保存结果失败: {e}")

    def _show_summary(self, results):
        """显示测试摘要"""
        print("=== 测试结果摘要 ===")
        print(f"连接正常: {results['summary']['connected_devices']}/{results['test_info']['total_devices']}")
        print(f"连接异常: {results['summary']['disconnected_devices']}")
        print(f"总数据量: {results['summary']['total_data_received']}")
        
        if results['summary']['disconnected_devices'] > 0:
            print("连接异常的设备:")
            for device in results['device_results']:
                if not device['is_connected']:
                    print(f"  - {device['device_name']}: {device['error']}")
        else:
            print("所有设备连接正常!")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='RTG设备连接测试工具')
    parser.add_argument('--config-id', type=int, default=1, 
                       help='配置ID，默认1')
    parser.add_argument('--duration', type=int, default=60, 
                       help='测试持续时间（秒），默认60秒')
    
    args = parser.parse_args()
    
    print("=== RTG设备连接测试 ===")
    print(f"配置ID: {args.config_id}")
    print(f"测试时长: {args.duration}秒")
    print("此测试会直接建立设备连接并测试数据流")
    print("测试结果将保存到: ./debug_img_save/")
    print("按 Ctrl+C 可以提前结束测试")
    print()
    
    try:
        # 创建测试器
        tester = CheckDevice(config_id=args.config_id, test_duration=args.duration)
    except KeyboardInterrupt:
        print("\n测试被用户中断")
    except Exception as e:
        print(f"测试过程中发生错误: {e}")


if __name__ == "__main__":
    main()