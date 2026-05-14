#!/usr/bin/env python3
"""
C3相机图片保存节点
保存C3相机图片，并在图片右上角显示PLC当前高度
使用吊具定位节点的初始化方式，可以获取PLC和C3信息
"""

import os
from datetime import datetime
from typing import Optional
import threading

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
import rclpy


class C3ImageSaver(DeviceSubNodeBase):
    """C3相机图片保存节点"""
    
    def __init__(self, config_id: int = 6):
        """
        初始化节点
        Args:
            config_id: 算法服务配置ID，默认6为吊具定位节点配置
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
        
        # 保存目录
        self.save_dir = '/home/dnt/ws_ros2_rtg/debug_img_save/c3_images'
        os.makedirs(self.save_dir, exist_ok=True)
        
        # PLC信息
        self.plc_info: Optional[PlcRtgStatus] = None
        self.plc_lock = threading.Lock()
        
        # C3相机ID（根据配置，C3相机ID通常是14）
        self.c3_camera_id = None
        # 查找C3相机
        for device in self.config.device_list:
            if device.type == DeviceTypeEnum.CAMERA and device.name == 'C3':
                self.c3_camera_id = device.id
                break
        
        if self.c3_camera_id is None:
            self.get_logger().warn("未找到C3相机，将尝试使用所有相机")
        
        self.frame_count = 0
        
        self.get_logger().info(f"C3 Image Saver initialized")
        self.get_logger().info(f"  - Save directory: {self.save_dir}")
        self.get_logger().info(f"  - C3 Camera ID: {self.c3_camera_id}")
        self.get_logger().info(f"  - Config ID: {config_id}")
    
    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        """相机设备回调"""
        try:
            # 只处理C3相机
            if self.c3_camera_id is not None and camera_id != self.c3_camera_id:
                return
            
            if frame is None or frame.frame is None:
                return
            
            # 获取当前PLC高度
            with self.plc_lock:
                hoist_height = self.plc_info.hoist_height if self.plc_info is not None else None
            
            # 复制图像用于绘制
            img = frame.frame.copy()
            
            # 在图片右上角绘制PLC高度
            if hoist_height is not None:
                height_text = f"Height: {hoist_height:.2f}m"
            else:
                height_text = "Height: N/A"
            
            # 设置文字参数
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.5
            thickness = 3
            color = (0, 255, 0)  # 绿色
            
            # 获取文字大小
            (text_width, text_height), baseline = cv2.getTextSize(
                height_text, font, font_scale, thickness
            )
            
            # 计算文字位置（右上角，留出边距）
            img_height, img_width = img.shape[:2]
            margin = 20
            text_x = img_width - text_width - margin
            text_y = text_height + margin
            
            # 绘制背景矩形（半透明黑色）
            overlay = img.copy()
            cv2.rectangle(
                overlay,
                (text_x - 10, text_y - text_height - 10),
                (text_x + text_width + 10, text_y + baseline + 10),
                (0, 0, 0),
                -1
            )
            cv2.addWeighted(overlay, 0.6, img, 0.4, 0, img)
            
            # 绘制文字
            cv2.putText(
                img,
                height_text,
                (text_x, text_y),
                font,
                font_scale,
                color,
                thickness,
                cv2.LINE_AA
            )
            
            # 生成文件名
            timestamp = frame.timestamp.strftime("%Y%m%d_%H%M%S_%f")[:-3]
            filename = f"c3_{camera_id}_{timestamp}_{self.frame_count:06d}.jpg"
            filepath = os.path.join(self.save_dir, filename)
            
            # 保存图片
            cv2.imwrite(filepath, img)
            self.frame_count += 1
            
            if self.frame_count % 100 == 0:
                self.get_logger().info(f"已保存 {self.frame_count} 张图片，最新文件: {filename}")
            
        except Exception as e:
            self.get_logger().error(f"保存C3图片失败: {e}")
    
    def _plc_callback(self, msg: PlcMsg):
        """PLC回调，获取PLC信息"""
        try:
            plc_info = plc_utils.ros_to_zmq(msg)
            with self.plc_lock:
                self.plc_info = plc_info
        except Exception as e:
            self.get_logger().error(f"处理PLC消息失败: {e}")
    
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
    
    node = C3ImageSaver(config_id=6)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(f'C3 Image Saver节点被用户中断，共保存了{node.frame_count}张图片')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
