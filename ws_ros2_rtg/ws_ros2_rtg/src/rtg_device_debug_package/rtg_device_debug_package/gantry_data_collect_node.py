#!/usr/bin/env python3
"""
大车数据采集节点
在大车移动过程中连续存储一批图片，尽量包含不同的偏移情况
采集C22和C23相机图片，并记录大车偏移量、偏移角度、AGSS1、AGSS2等信息
"""

import os
import csv
import time
import math
import threading
from datetime import datetime
from typing import Optional
from collections import deque

import cv2
import numpy as np
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_dao_package.enums import DeviceTypeEnum
from rtg_common_package.base.sub_node_base import DeviceSubNodeBase
from rtg_common_package.base.camera_base import FrameStruct
from rtg_common_package import plc_utils
from rtg_common_package.data_objects.api_msg import PlcRtgStatus
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_msgs.msg import PointCloud2, Imu
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
from sensor_msgs.msg import LaserScan, PointCloud
from rtg_algorithm_interfaces.msg import GantryPosMsg
import rclpy
from rclpy.qos import qos_profile_sensor_data


class GantryDataCollectNode(DeviceSubNodeBase):
    """大车数据采集节点"""
    
    # ==================== 采集模式配置 ====================
    # 通过注释切换采集模式：
    # 1. 一秒一采模式（测试使用）
    COLLECT_MODE_ONE_SECOND = True  # True=一秒一采, False=一帧一采
    
    # 大车定位配置（用于计算偏移角度，需要与配置一致）
    AGSS_DISTANCE = 8.4  # 单位m，AGSS1和AGSS2之间的距离
    
    # 需要采集的相机ID列表
    # C18~C21: 29-32, C22~C23: 38-39
    TARGET_CAMERA_IDS = [29, 30, 31, 32, 38, 39]  # C18, C19, C20, C21, C22, C23
    # 相机ID到名称的映射
    CAMERA_ID_TO_NAME = {
        29: "C18",
        30: "C19",
        31: "C20",
        32: "C21",
        38: "C22",
        39: "C23",
    }
    
    def __init__(self, config_id: int = 100):
        """
        初始化节点
        Args:
            config_id: 算法服务配置ID，默认25为大车定位节点配置
        """
        # 通过DAO获取配置
        alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        algorithm_service_config = alg_dao.get_by_id(config_id)
        
        if algorithm_service_config is None:
            raise ValueError(f"未找到配置ID为 {config_id} 的算法服务配置")
        
        # 获取启用的设备列表
        enabled_device_list = [
            device for device in algorithm_service_config.device_list if device.enabled
        ]
        
        # 使用DeviceSubNodeBase初始化，传入节点名和设备列表
        super().__init__(algorithm_service_config.name, enabled_device_list)
        
        # 保存配置引用
        self.config = algorithm_service_config
        
        # 保存根目录
        self.save_root = '/home/dnt/ws_ros2_rtg/debug_img_save/gantry_data_collect'
        os.makedirs(self.save_root, exist_ok=True)
        
        # PLC信息
        self.plc_info: Optional[PlcRtgStatus] = None
        self.plc_lock = threading.Lock()
        
        # 大车定位信息
        self.gantry_pos_msg: Optional[GantryPosMsg] = None
        self.gantry_pos_lock = threading.Lock()
        
        # 订阅大车定位消息
        qos_profile_sensor_data.depth = 1
        self.gantry_pos_subscriber = self.create_subscription(
            GantryPosMsg,
            '/algl/GantryPosMsg',
            self._gantry_pos_callback,
            qos_profile_sensor_data
        )
        
        # 采集状态
        self.is_collecting = False
        self.collect_session_dir: Optional[str] = None
        self.collect_count = 0
        self.last_collect_time = 0.0
        
        # 存储待保存的图像和PLC数据
        # 使用字典存储所有相机的帧，key为相机ID
        self.camera_frames: dict[int, Optional[FrameStruct]] = {cam_id: None for cam_id in self.TARGET_CAMERA_IDS}
        self.camera_locks: dict[int, threading.Lock] = {cam_id: threading.Lock() for cam_id in self.TARGET_CAMERA_IDS}
        
        # 采集间隔（秒）
        self.collect_interval = 1.0 if self.COLLECT_MODE_ONE_SECOND else 0.0
        
        # 检查配置中是否包含所有目标相机
        found_cameras = {}
        for device in self.config.device_list:
            if device.type == DeviceTypeEnum.CAMERA and device.id in self.TARGET_CAMERA_IDS:
                camera_name = self.CAMERA_ID_TO_NAME.get(device.id, f"C{device.id}")
                found_cameras[device.id] = {
                    'name': camera_name,
                    'device_name': device.name,
                    'enabled': device.enabled
                }
                self.get_logger().info(f"  - 找到{camera_name}相机: ID={device.id}, name={device.name}, enabled={device.enabled}")
        
        # 检查缺失的相机
        missing_cameras = []
        for cam_id in self.TARGET_CAMERA_IDS:
            if cam_id not in found_cameras:
                camera_name = self.CAMERA_ID_TO_NAME.get(cam_id, f"C{cam_id}")
                missing_cameras.append(f"{camera_name}(ID={cam_id})")
                self.get_logger().warn(f"  - ⚠️ 未找到{camera_name}相机 (ID={cam_id})")
        
        self.get_logger().info(f"大车数据采集节点初始化完成")
        self.get_logger().info(f"  - 保存根目录: {self.save_root}")
        self.get_logger().info(f"  - 目标相机: {[self.CAMERA_ID_TO_NAME.get(cid, f'C{cid}') for cid in self.TARGET_CAMERA_IDS]}")
        self.get_logger().info(f"  - 找到相机: {len(found_cameras)}/{len(self.TARGET_CAMERA_IDS)}")
        self.get_logger().info(f"  - 采集模式: {'一秒一采' if self.COLLECT_MODE_ONE_SECOND else '一帧一采'}")
        self.get_logger().info(f"  - 配置ID: {config_id}")
    
    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        """相机设备回调"""
        try:
            # 只处理目标相机
            if camera_id not in self.TARGET_CAMERA_IDS:
                return
            
            camera_name = self.CAMERA_ID_TO_NAME.get(camera_id, f"C{camera_id}")
            
            with self.camera_locks[camera_id]:
                self.camera_frames[camera_id] = frame
                if frame is not None and frame.frame is not None:
                    # 调试日志：每100帧输出一次
                    if not hasattr(self, '_frame_counts'):
                        self._frame_counts = {}
                    if camera_id not in self._frame_counts:
                        self._frame_counts[camera_id] = 0
                    self._frame_counts[camera_id] += 1
                    if self._frame_counts[camera_id] % 100 == 0:
                        self.get_logger().debug(f"{camera_name}相机回调: 已接收 {self._frame_counts[camera_id]} 帧")
            
            # 如果正在采集，检查是否需要保存
            if self.is_collecting:
                self._try_collect_data()
                
        except Exception as e:
            self.get_logger().error(f"处理相机回调失败: {e}")
            import traceback
            self.get_logger().error(traceback.format_exc())
    
    def _plc_callback(self, msg: PlcMsg):
        """PLC回调，获取PLC信息"""
        try:
            plc_info = plc_utils.ros_to_zmq(msg)
            with self.plc_lock:
                self.plc_info = plc_info
        except Exception as e:
            self.get_logger().error(f"处理PLC消息失败: {e}")
    
    def _gantry_pos_callback(self, msg: GantryPosMsg):
        """大车定位消息回调"""
        try:
            with self.gantry_pos_lock:
                self.gantry_pos_msg = msg
        except Exception as e:
            self.get_logger().error(f"处理大车定位消息失败: {e}")
    
    def _try_collect_data(self):
        """尝试采集数据（根据采集模式）"""
        if not self.is_collecting:
            return
        
        current_time = time.time()
        
        # 一秒一采模式：检查时间间隔
        if self.COLLECT_MODE_ONE_SECOND:
            if current_time - self.last_collect_time < self.collect_interval:
                return
            self.last_collect_time = current_time
        
        # 一帧一采模式：直接采集
        
        # 检查是否有至少一个相机有图像（不要求全部都有）
        has_any_image = False
        
        # 先获取所有锁（按顺序避免死锁）
        locks_acquired = []
        try:
            for cam_id in sorted(self.TARGET_CAMERA_IDS):
                lock = self.camera_locks[cam_id]
                lock.acquire()
                locks_acquired.append(lock)
            
            # 检查是否有至少一个相机有图像
            for cam_id in self.TARGET_CAMERA_IDS:
                frame = self.camera_frames[cam_id]
                if frame is not None and frame.frame is not None:
                    has_any_image = True
                    break
            
            if not has_any_image:
                # 如果没有图像，不采集
                return
        finally:
            # 释放所有锁
            for lock in locks_acquired:
                lock.release()
        
        # 执行采集（即使部分相机没有图像也采集）
        self._collect_one_sample()
    
    def _collect_one_sample(self):
        """采集一个样本"""
        try:
            # 获取所有相机的当前图像（允许部分相机没有图像）
            camera_images = {}
            
            # 先获取所有锁（按顺序避免死锁）
            locks_acquired = []
            try:
                for cam_id in sorted(self.TARGET_CAMERA_IDS):
                    lock = self.camera_locks[cam_id]
                    lock.acquire()
                    locks_acquired.append(lock)
                
                # 复制所有有图像的相机图像
                for cam_id in self.TARGET_CAMERA_IDS:
                    frame = self.camera_frames[cam_id]
                    if frame is not None and frame.frame is not None:
                        camera_images[cam_id] = frame.frame.copy()
                    # 如果没有图像，不添加到camera_images中，后续在CSV中留空
            finally:
                # 释放所有锁
                for lock in locks_acquired:
                    lock.release()
            
            # 获取PLC信息
            with self.plc_lock:
                plc_info = self.plc_info
            
            # 获取大车定位信息
            with self.gantry_pos_lock:
                gantry_pos_msg = self.gantry_pos_msg
            
            # 计算或获取大车偏移量和偏移角度
            gantry_deviation = None
            gantry_angle = None
            agss1 = None
            agss2 = None
            
            # 优先从大车定位消息获取数据
            if gantry_pos_msg is not None:
                if gantry_pos_msg.gantry_deviation is not None:
                    # 消息中的偏移量单位是mm，转换为m
                    gantry_deviation = gantry_pos_msg.gantry_deviation / 1000.0
                if gantry_pos_msg.gantry_angle is not None:
                    gantry_angle = gantry_pos_msg.gantry_angle
            
            # 从PLC获取AGSS1和AGSS2，并计算偏移量和偏移角度（如果消息中没有）
            if plc_info is not None:
                agss1 = plc_info.agss1  # 单位：mm
                agss2 = plc_info.agss2  # 单位：mm
                
                # 如果大车定位消息中没有偏移量，从PLC计算
                if gantry_deviation is None and agss1 is not None and agss2 is not None:
                    # 偏移量：deviation_agss = 0.9 - (agss1 + agss2)/2 (单位：m)
                    # 但PLC中的agss1和agss2单位是mm，需要转换
                    agss1_m = agss1 / 1000.0  # mm to m
                    agss2_m = agss2 / 1000.0  # mm to m
                    gantry_deviation = 0.9 - (agss1_m + agss2_m) / 2.0  # 单位：m
                
                # 如果大车定位消息中没有偏移角度，从PLC计算
                if gantry_angle is None and agss1 is not None and agss2 is not None:
                    # 偏移角度：angle_agss = asin((agss2 - agss1) / AGSS_DISTANCE)
                    if self.AGSS_DISTANCE > 0:
                        agss1_m = agss1 / 1000.0  # mm to m
                        agss2_m = agss2 / 1000.0  # mm to m
                        diff_agss = agss2_m - agss1_m
                        # 检查asin参数是否在有效范围内
                        sin_value = diff_agss / self.AGSS_DISTANCE
                        if -1.0 <= sin_value <= 1.0:
                            gantry_angle = math.asin(sin_value)  # 单位：弧度
                        else:
                            self.get_logger().warn(f"AGSS差值超出有效范围，无法计算角度: {diff_agss}m / {self.AGSS_DISTANCE}m = {sin_value}")
            
            # 确保采集目录存在
            if self.collect_session_dir is None:
                self._start_collect_session()
            
            # 保存所有有图像的相机图像
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            camera_filenames = {}
            
            for cam_id in self.TARGET_CAMERA_IDS:
                if cam_id in camera_images:
                    # 有图像，保存并记录文件名
                    camera_name = self.CAMERA_ID_TO_NAME.get(cam_id, f"C{cam_id}")
                    filename = f"{camera_name}_{timestamp}.jpg"
                    filepath = os.path.join(self.collect_session_dir, filename)
                    cv2.imwrite(filepath, camera_images[cam_id])
                    camera_filenames[cam_id] = filename
                # 如果没有图像，不添加到camera_filenames中，后续在CSV中留空
            
            # 记录到CSV
            self._append_to_csv(
                self.collect_count + 1,
                camera_filenames,
                gantry_deviation,
                gantry_angle,
                agss1,
                agss2
            )
            
            self.collect_count += 1
            
            if self.collect_count % 10 == 0:
                self.get_logger().info(f"已采集 {self.collect_count} 组数据")
                
        except Exception as e:
            self.get_logger().error(f"采集数据失败: {e}")
            import traceback
            self.get_logger().error(traceback.format_exc())
    
    def _start_collect_session(self):
        """开始新的采集会话，创建新的目录"""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.collect_session_dir = os.path.join(self.save_root, f"collect_{timestamp}")
            os.makedirs(self.collect_session_dir, exist_ok=True)
            
            # 创建CSV文件，包含所有相机的列
            csv_path = os.path.join(self.collect_session_dir, "data.csv")
            with open(csv_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                # CSV表头：序号 + 所有相机图片名 + 大车偏移量 + 大车偏移角度 + AGSS1 + AGSS2
                header = ['序号']
                # 按相机ID顺序添加列名
                for cam_id in sorted(self.TARGET_CAMERA_IDS):
                    camera_name = self.CAMERA_ID_TO_NAME.get(cam_id, f"C{cam_id}")
                    header.append(f"{camera_name}图片名")
                header.extend(['大车偏移量(m)', '大车偏移角度(rad)', 'AGSS1(mm)', 'AGSS2(mm)'])
                writer.writerow(header)
            
            self.collect_count = 0
            self.get_logger().info(f"开始新的采集会话: {self.collect_session_dir}")
            
        except Exception as e:
            self.get_logger().error(f"创建采集会话失败: {e}")
    
    def _append_to_csv(self, index: int, camera_filenames: dict[int, str],
                       gantry_deviation: Optional[float], gantry_angle: Optional[float],
                       agss1: Optional[int], agss2: Optional[int]):
        """追加数据到CSV文件"""
        try:
            if self.collect_session_dir is None:
                self.get_logger().error("采集会话目录未初始化，无法写入CSV")
                return
            
            csv_path = os.path.join(self.collect_session_dir, "data.csv")
            
            # 格式化数据
            deviation_str = f"{gantry_deviation:.6f}" if gantry_deviation is not None else "N/A"
            angle_str = f"{gantry_angle:.6f}" if gantry_angle is not None else "N/A"
            agss1_str = str(agss1) if agss1 is not None else "N/A"
            agss2_str = str(agss2) if agss2 is not None else "N/A"
            
            # 按相机ID顺序构建行数据
            row = [index]
            for cam_id in sorted(self.TARGET_CAMERA_IDS):
                filename = camera_filenames.get(cam_id, "")  # 缺失的相机留空
                row.append(filename)
            row.extend([deviation_str, angle_str, agss1_str, agss2_str])
            
            with open(csv_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow(row)
                
        except Exception as e:
            self.get_logger().error(f"写入CSV失败: {e}")
            import traceback
            self.get_logger().error(traceback.format_exc())
    
    def start_collecting(self):
        """开始采集（外部调用）"""
        if self.is_collecting:
            self.get_logger().warn("已经在采集中")
            return
        
        self.is_collecting = True
        self.collect_session_dir = None  # 重置，下次采集时创建新目录
        self.last_collect_time = time.time()
        
        # 初始化帧计数
        self._frame_counts = {}
        self._last_warn_time = 0
        
        self.get_logger().info("开始数据采集")
        
        # 检查当前是否有图像
        camera_status = []
        locks_acquired = []
        try:
            for cam_id in sorted(self.TARGET_CAMERA_IDS):
                lock = self.camera_locks[cam_id]
                lock.acquire()
                locks_acquired.append(lock)
            
            for cam_id in sorted(self.TARGET_CAMERA_IDS):
                camera_name = self.CAMERA_ID_TO_NAME.get(cam_id, f"C{cam_id}")
                frame = self.camera_frames[cam_id]
                is_ok = frame is not None and frame.frame is not None
                camera_status.append(f"{camera_name}={('✓' if is_ok else '✗')}")
        finally:
            for lock in locks_acquired:
                lock.release()
        
        self.get_logger().info(f"当前图像状态: {', '.join(camera_status)}")
    
    def stop_collecting(self):
        """停止采集（外部调用）"""
        if not self.is_collecting:
            self.get_logger().warn("未在采集")
            return
        
        self.is_collecting = False
        self.get_logger().info(f"停止数据采集，本次共采集 {self.collect_count} 组数据")
        self.get_logger().info(f"数据保存在: {self.collect_session_dir}")
    
    def _lidar_callback(self, msg: PointCloud2, lidar_id: int):
        """激光雷达回调（必须实现）"""
        pass
    
    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        """IMU回调（必须实现）"""
        pass
    
    def _rtk_callback(self, msg: RtkMsg):
        """RTK回调（必须实现）"""
        pass
    
    def _laser_callback(self, msg: PointCloud | LaserScan, id: int):
        """激光回调（必须实现）"""
        pass


def main():
    """主函数"""
    rclpy.init()
    
    node = GantryDataCollectNode(config_id=100)
    
    # 延迟启动采集，等待相机初始化完成
    # 使用定时器延迟3秒后开始采集，确保相机已经初始化
    def delayed_start_collect():
        node.get_logger().info("延迟3秒后开始采集，等待相机初始化...")
        time.sleep(3.0)
        node.start_collecting()
    
    import threading
    start_thread = threading.Thread(target=delayed_start_collect, daemon=True)
    start_thread.start()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.stop_collecting()
        node.get_logger().info(f'大车数据采集节点被用户中断，共采集了{node.collect_count}组数据')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
