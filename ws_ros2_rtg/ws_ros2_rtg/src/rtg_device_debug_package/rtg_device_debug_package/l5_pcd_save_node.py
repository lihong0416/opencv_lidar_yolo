#!/usr/bin/env python3
"""
L5激光雷达(Livox)数据保存节点
保存为PCD格式
"""

import os
from datetime import datetime
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from sensor_device_interfaces.msg._plc_msg import PlcMsg

from rtg_device_debug_package.cached_pcd_writer import CachedPCDWriter
from rtg_common_package.lidar_utils import pc2_to_ndarray
from rtg_dao_package.entity_manager import LidarDao
from rtg_dao_package.entity import LidarConfig


class L5PCDSaver(Node):
    """L5激光雷达(Livox)数据保存节点"""
    
    def __init__(self, device_id: int = 5):
        super().__init__('l5_pcd_saver')
        
        # 配置参数
        self.device_id = device_id
        
        # 通过 DAO 获取激光雷达配置和话题
        lidar_dao: LidarDao = LidarDao()
        lidar_config: Optional[LidarConfig] = lidar_dao.get_by_id(device_id)
        
        if lidar_config is None:
            raise ValueError(f"未找到设备ID为 {device_id} 的激光雷达配置")
        
        if not lidar_config.enabled:
            self.get_logger().warn(f"设备ID {device_id} 的激光雷达配置已禁用")
        
        # 获取话题名称
        topic_name = lidar_config.get_topic_str()
        if topic_name is None:
            raise ValueError(f"设备ID为 {device_id} 的激光雷达配置无法获取话题名称")
        
        self.laser_topic = topic_name
        self.save_dir = f'/home/dnt/ws_ros2_rtg/debug_img_save/l5_data/device_{device_id}'
        
        # 创建保存目录
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 订阅话题
        self.pointcloud_sub = self.create_subscription(
            PointCloud2,
            self.laser_topic,
            self.laser_pcd_callback,
            qos_profile_sensor_data
        )

        self.latest_sec = 0
        self.latest_frame_id = 0
        
        # 对于设备6-9，需要订阅PLC话题获取高度信息
        self.plc_hoist_height: Optional[float] = None
        if device_id in [6, 7, 8, 9]:
            self.plc_subscriber = self.create_subscription(
                PlcMsg,
                "/rtg/plc_topic_35",
                self._plc_callback,
                qos_profile_sensor_data
            )
            self.get_logger().info(f"设备 {device_id} 已订阅PLC话题以获取高度信息")
        
        # 使用 PCD 缓存写入器
        self.cached_pcd_writer = CachedPCDWriter(
            self.save_dir, 
            file_prefix=f"l5_{device_id}",
            cache_size_limit=100,      # 缓存100帧后保存
            auto_save_interval=60,     # 60秒自动保存
            save_format="binary"       # 二进制格式，更小更快
        )

        self.get_logger().info(f"L5 PCD Saver initialized")
        self.get_logger().info(f"  - Save directory: {self.save_dir}")
        self.get_logger().info(f"  - Subscribe topic: {self.laser_topic}")
        self.get_logger().info(f"  - Device ID: {self.device_id}")

    def destroy_node(self):
        try:
            self.cached_pcd_writer.close()
            return super().destroy_node()
        except Exception as e:
            self.get_logger().error(f"Error during node destruction: {e}")
    
    def _plc_callback(self, msg: PlcMsg):
        """PLC消息回调，获取吊具高度"""
        try:
            if msg is None:
                return
            self.plc_hoist_height = msg.hoist_height
        except Exception as e:
            self.get_logger().error(f"处理PLC消息失败: {e}")
        
    def laser_pcd_callback(self, msg: PointCloud2):
        """点云数据回调"""
        try:
            # 转换为numpy数组
            np_points = pc2_to_ndarray(msg)
            
            # 检查是否是新的一秒
            if msg.header.stamp.sec != self.latest_sec:
                self.latest_sec = msg.header.stamp.sec
                self.latest_frame_id = 0

            # # 每秒只保存一帧数据，避免数据量过大
            # if self.latest_frame_id > 0:
            #     return

            # 计算时间戳
            total_seconds = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
            timestamp = datetime.fromtimestamp(total_seconds)
            
            # 对于设备6-9，传入高度信息
            height = None
            if self.device_id in [6, 7, 8, 9]:
                height = self.plc_hoist_height
            
            # 追加到缓存
            self.cached_pcd_writer.append(np_points, timestamp, height=height)
            
        except Exception as e:
            self.get_logger().error(f"保存点云数据失败: {e}")
        finally:
            self.latest_frame_id += 1


def main():
    """主函数 - 默认配置"""
    rclpy.init()
    
    node = L5PCDSaver(device_id=5)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('L5 PCD Saver节点被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main_5():
    """设备5的入口函数"""
    rclpy.init()
    
    node = L5PCDSaver(device_id=5)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('L5 PCD Saver (device 5) 节点被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()

def main_6():
    """设备6的入口函数"""
    rclpy.init()
    
    node = L5PCDSaver(device_id=6)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('L5 PCD Saver (device 6) 节点被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()

def main_7():
    """设备7的入口函数"""
    rclpy.init()
    
    node = L5PCDSaver(device_id=7)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('L5 PCD Saver (device 7) 节点被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()

def main_8():
    """设备8的入口函数"""
    rclpy.init()
    
    node = L5PCDSaver(device_id=8)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('L5 PCD Saver (device 8) 节点被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()

def main_9():
    """设备9的入口函数"""
    rclpy.init()
    
    node = L5PCDSaver(device_id=9)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('L5 PCD Saver (device 9) 节点被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()

