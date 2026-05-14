#!/usr/bin/env python3
"""
PAVO2激光雷达数据保存节点
"""

import os
import time
import json
import struct
import numpy as np
from datetime import datetime
from typing import Optional, List, Dict, Any

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rtg_device_debug_package.cached_npz_writer import CachedNPZWriter
from rtg_common_package.lidar_utils import pc2_to_ndarray
from sensor_msgs.msg import PointCloud, PointCloud2
import sensor_msgs_py.point_cloud2 as pc2


class PAVO2NPYSaver(Node):
    """PAVO2激光雷达数据保存节点"""
    
    def __init__(self, id: int):
        super().__init__('pavo2_data_saver')
        
        # 固定参数
        self.save_dir = '/home/dnt/ws_ros2_rtg/debug_img_save/pavo2_data/device_' + str(id)
        self.laser_topic = '/rtg/lidar_topic_' + str(id)
        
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
        self.cached_npz_writer = CachedNPZWriter(self.save_dir, file_prefix=f"laser_{id}")

        print("node initialized, saving to:", self.save_dir, "sub topic:", self.laser_topic)

    def destroy_node(self):
        try:
            self.cached_npz_writer.close()
            return super().destroy_node()
        except Exception as e:
            pass
        
    def laser_pcd_callback(self, msg: PointCloud2):
        """点云数据回调"""
        try:
            # np_array = np.asarray([[p.x, p.y, p.z] for p in msg.points], dtype=np.float32)
            np_points = pc2_to_ndarray(msg)
            if (msg.header.stamp.sec != self.latest_sec):
                self.latest_sec = msg.header.stamp.sec
                self.latest_frame_id = 0

            # 每秒只保存一帧数据，供防打保龄球时开启使用
            if self.latest_frame_id > 0:
                return  # 每秒只保存一帧数据

            total_seconds = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
            timestamp = datetime.fromtimestamp(total_seconds)
            arr_name = str(msg.header.stamp.sec) + f"_{self.latest_frame_id}" 
            # file_path = self.append_np_array(self.save_dir, np_array, arr_name=arr_name)
            self.cached_npz_writer.append(np_points, arr_name, timestamp)
        except Exception as e:
            self.get_logger().error(f"保存点云数据失败: {e}")
        finally:
            self.latest_frame_id += 1

    def append_np_array(self, file_dir, arr, arr_name="arr"):
        """
        按小时将数组保存到不同的文件（每个小时一个文件）
        :param file_dir: 保存目录
        :param arr: 要存储的NumPy数组
        :param arr_name: 数组名称前缀
        """
        # 创建保存目录（如果不存在）
        os.makedirs(file_dir, exist_ok=True)
        
        # 获取当前时间并计算所属的10分钟组
        now = datetime.now()
        # 将分钟数向下取整到最近的10分钟（0,10,20,30,40,50）
        minute_group = (now.minute // 10) * 10
        time_key = now.strftime(f"%Y%m%d_%H{minute_group:02d}")
            
        # 构建当前小时的文件名
        file_path = os.path.join(file_dir, f"{time_key}.npz")
        
        # 读取当前小时文件中的已有数据（如果存在）
        existing_arrays = {}
        if os.path.exists(file_path):
            try:
                existing_data = np.load(file_path, allow_pickle=True)
                existing_arrays = {k: existing_data[k] for k in existing_data}
            except:
                existing_arrays = {}
        
        # 追加新数组（在当前小时文件中自动命名）
        idx = 0
        while f"{arr_name}_{idx}" in existing_arrays:
            idx += 1
        existing_arrays[f"{arr_name}_{idx}"] = arr
        
        # 保存到当前小时的文件
        np.savez_compressed(file_path,** existing_arrays)
        
        return file_path  # 返回当前保存的文件路径

def main_40():
    rclpy.init()
    
    node = PAVO2NPYSaver(id=40)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(f'40节点被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main_41():
    rclpy.init()
    
    node = PAVO2NPYSaver(id=41)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(f'41节点被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()

def main_42():
    rclpy.init()
    
    node = PAVO2NPYSaver(id=42)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(f'42节点被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main_43():
    rclpy.init()
    
    node = PAVO2NPYSaver(id=43)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(f'43节点被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main_44():
    rclpy.init()
    
    node = PAVO2NPYSaver(id=44)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(f'44节点被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main_45():
    rclpy.init()
    
    node = PAVO2NPYSaver(id=45)
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(f'45节点被用户中断')
    finally:
        node.destroy_node()
        rclpy.shutdown()
