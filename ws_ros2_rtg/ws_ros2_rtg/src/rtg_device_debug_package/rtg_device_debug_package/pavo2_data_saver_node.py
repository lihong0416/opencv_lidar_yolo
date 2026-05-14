#!/usr/bin/env python3
"""
PAVO2激光雷达数据保存节点
直接启动就开始保存PointCloud2数据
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
from sensor_msgs.msg import PointCloud2
import sensor_msgs_py.point_cloud2 as pc2


class PAVO2DataSaver(Node):
    """PAVO2激光雷达数据保存节点"""
    
    def __init__(self):
        super().__init__('pavo2_data_saver')
        
        # 固定参数
        self.save_dir = '/home/dnt/ws_ros2_rtg/debug_img_save/pavo2_data'
        self.pointcloud_topic = '/rtg/laser_topic_40'
        self.save_interval = 1.0  # 保存间隔（秒）
        self.save_format = 'pc2'  # 保存格式: pc2, pcd, ply, json
        self.enable_data_repair = True  # 启用数据修复功能
        
        # 创建保存目录
        os.makedirs(self.save_dir, exist_ok=True)
        
        # 订阅话题
        self.pointcloud_sub = self.create_subscription(
            PointCloud2,
            self.pointcloud_topic,
            self.pointcloud_callback,
            qos_profile_sensor_data
        )
        
        # 状态变量
        self.frame_count = 0
        self.last_save_time = 0
        self.recording = True  # 直接开始录制
        
        self.get_logger().info(f'PAVO2数据保存节点已启动')
        self.get_logger().info(f'保存目录: {self.save_dir}')
        self.get_logger().info(f'点云话题: {self.pointcloud_topic}')
        self.get_logger().info(f'保存格式: {self.save_format}')
        self.get_logger().info(f'开始自动保存数据...')
        
    def pointcloud_callback(self, msg: PointCloud2):
        """点云数据回调"""
        if self.recording:
            current_time = time.time()
            if current_time - self.last_save_time >= self.save_interval:
                self.save_pointcloud(msg)
                self.last_save_time = current_time
    
    def save_pointcloud(self, msg: PointCloud2):
        """保存点云数据"""
        try:
            # 基本数据检查
            if msg.width == 0 or msg.height == 0:
                self.get_logger().warn(f'跳过第{self.frame_count}帧数据 - 数据为空')
                return
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            
            if self.save_format == 'pcd':
                filename = f"pavo2_pc_{self.frame_count:06d}_{timestamp}.pcd"
                filepath = os.path.join(self.save_dir, filename)
                self.save_pcd_file(filepath, msg)
                
            elif self.save_format == 'ply':
                filename = f"pavo2_pc_{self.frame_count:06d}_{timestamp}.ply"
                filepath = os.path.join(self.save_dir, filename)
                self.save_ply_file(filepath, msg)
                
            elif self.save_format == 'json':
                filename = f"pavo2_pc_{self.frame_count:06d}_{timestamp}.json"
                filepath = os.path.join(self.save_dir, filename)
                self.save_json_file(filepath, msg)
            
            elif self.save_format == 'pc2':
                filename = f"pavo2_pc_{self.frame_count:06d}_{timestamp}.pc2"
                filepath = os.path.join(self.save_dir, filename)
                self.save_pc2_file(filepath, msg)
            
            # 统计有效点数
            valid_points = len(list(pc2.read_points(msg, skip_nans=True)))
            self.get_logger().info(f'保存点云数据: {filename} ({valid_points}个有效点)')
            self.frame_count += 1
            
        except Exception as e:
            self.get_logger().error(f'保存点云数据失败: {str(e)}')
    
    def validate_pointcloud_data(self, msg: PointCloud2) -> bool:
        """验证点云数据质量"""
        try:
            # 检查消息基本属性
            if msg.width == 0 or msg.height == 0:
                self.get_logger().warn("点云数据为空")
                return False
            
            # 检查字段
            if len(msg.fields) < 3:
                self.get_logger().warn("点云字段数量不足")
                return False
            
            # 尝试读取点云数据并检查异常值
            points = list(pc2.read_points(msg, skip_nans=True))
            if len(points) == 0:
                self.get_logger().warn("没有有效的点云数据")
                return False
            
            # 检查数据范围
            x_values = [p[0] for p in points if len(p) > 0]
            y_values = [p[1] for p in points if len(p) > 1]
            z_values = [p[2] for p in points if len(p) > 2]
            
            if not x_values or not y_values or not z_values:
                self.get_logger().warn("点云坐标数据不完整")
                return False
            
            # 检查异常大的数值
            max_x, max_y, max_z = max(x_values), max(y_values), max(z_values)
            min_x, min_y, min_z = min(x_values), min(y_values), min(z_values)
            
            if (abs(max_x) > 1000 or abs(max_y) > 1000 or abs(max_z) > 1000 or
                abs(min_x) > 1000 or abs(min_y) > 1000 or abs(min_z) > 1000):
                self.get_logger().warn(f"点云数据范围异常: X[{min_x:.2f}, {max_x:.2f}], Y[{min_y:.2f}, {max_y:.2f}], Z[{min_z:.2f}, {max_z:.2f}]")
                return False
            
            # 检查数据密度
            if len(points) < 100:
                self.get_logger().warn(f"点云数据点数量过少: {len(points)}")
                return False
            
            return True
            
        except Exception as e:
            self.get_logger().error(f"数据验证失败: {str(e)}")
            return False
    
    def repair_pointcloud_data(self, msg: PointCloud2) -> PointCloud2:
        """修复点云数据中的异常值"""
        try:
            # 读取原始点云数据
            points = list(pc2.read_points(msg, skip_nans=False))
            
            # 过滤异常数据
            valid_points = []
            for point in points:
                if len(point) >= 3:
                    x, y, z = point[0], point[1], point[2]
                    intensity = point[3] if len(point) > 3 else 0.0
                    
                    # 检查是否为有效数值
                    if (not np.isnan(x) and not np.isnan(y) and not np.isnan(z) and
                        not np.isinf(x) and not np.isinf(y) and not np.isinf(z) and
                        abs(x) < 1000 and abs(y) < 1000 and abs(z) < 1000):
                        valid_points.append((x, y, z, intensity))
            
            if len(valid_points) == 0:
                self.get_logger().warn("修复后没有有效数据点")
                return msg
            
            # 创建修复后的PointCloud2消息
            repaired_msg = PointCloud2()
            repaired_msg.header = msg.header
            repaired_msg.height = 1
            repaired_msg.width = len(valid_points)
            repaired_msg.fields = msg.fields
            repaired_msg.is_bigendian = msg.is_bigendian
            repaired_msg.point_step = msg.point_step
            repaired_msg.row_step = repaired_msg.point_step * repaired_msg.width
            repaired_msg.is_dense = True
            
            # 重新构建数据
            data = bytearray()
            for point in valid_points:
                x_bytes = struct.pack('<f', point[0])
                y_bytes = struct.pack('<f', point[1])
                z_bytes = struct.pack('<f', point[2])
                intensity_bytes = struct.pack('<H', int(point[3]))
                
                data.extend(x_bytes)
                data.extend(y_bytes)
                data.extend(z_bytes)
                data.extend(intensity_bytes)
            
            repaired_msg.data = bytes(data)
            
            self.get_logger().info(f"数据修复完成: {len(points)} -> {len(valid_points)} 个点")
            return repaired_msg
            
        except Exception as e:
            self.get_logger().error(f"数据修复失败: {str(e)}")
            return msg
    
    def save_pc2_file(self, filepath: str, msg: PointCloud2):
        """保存为PC2格式（PointCloud2消息的二进制格式）"""
        try:
            import pickle
            
            # 将PointCloud2消息序列化保存
            pc2_data = {
                'header': {
                    'stamp': {
                        'sec': msg.header.stamp.sec,
                        'nanosec': msg.header.stamp.nanosec
                    },
                    'frame_id': msg.header.frame_id
                },
                'height': msg.height,
                'width': msg.width,
                'fields': [
                    {
                        'name': field.name,
                        'offset': field.offset,
                        'datatype': field.datatype,
                        'count': field.count
                    } for field in msg.fields
                ],
                'is_bigendian': msg.is_bigendian,
                'point_step': msg.point_step,
                'row_step': msg.row_step,
                'data': msg.data,
                'is_dense': msg.is_dense
            }
            
            with open(filepath, 'wb') as f:
                pickle.dump(pc2_data, f)
                
        except Exception as e:
            self.get_logger().error(f"保存PC2文件失败: {str(e)}")
    
    def save_pcd_file(self, filepath: str, msg: PointCloud2):
        """保存为PCD格式"""
        # 先检查点云数据的字段
        try:
            points = list(pc2.read_points(msg, field_names=("x", "y", "z", "intensity"), skip_nans=True))
        except:
            # 如果标准字段名失败，尝试不指定字段名
            try:
                points = list(pc2.read_points(msg, skip_nans=True))
            except:
                self.get_logger().error("无法读取点云数据")
                return
        
        with open(filepath, 'w') as f:
            # PCD文件头
            f.write("# .PCD v0.7 - Point Cloud Data file format\n")
            f.write("VERSION 0.7\n")
            f.write("FIELDS x y z intensity\n")
            f.write("SIZE 4 4 4 4\n")
            f.write("TYPE F F F F\n")
            f.write("COUNT 1 1 1 1\n")
            f.write(f"WIDTH {len(points)}\n")
            f.write("HEIGHT 1\n")
            f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
            f.write(f"POINTS {len(points)}\n")
            f.write("DATA ascii\n")
            
            # 写入点云数据
            for point in points:
                if len(point) >= 4:
                    f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} {point[3]:.6f}\n")
                elif len(point) >= 3:
                    f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} 0.0\n")
                else:
                    self.get_logger().warn(f"点云数据格式异常: {len(point)}个字段")
    
    def save_ply_file(self, filepath: str, msg: PointCloud2):
        """保存为PLY格式"""
        # 先检查点云数据的字段
        try:
            points = list(pc2.read_points(msg, field_names=("x", "y", "z", "intensity"), skip_nans=True))
        except:
            # 如果标准字段名失败，尝试不指定字段名
            try:
                points = list(pc2.read_points(msg, skip_nans=True))
            except:
                self.get_logger().error("无法读取点云数据")
                return
        
        with open(filepath, 'w') as f:
            # PLY文件头
            f.write("ply\n")
            f.write("format ascii 1.0\n")
            f.write(f"element vertex {len(points)}\n")
            f.write("property float x\n")
            f.write("property float y\n")
            f.write("property float z\n")
            f.write("property float intensity\n")
            f.write("end_header\n")
            
            # 写入点云数据
            for point in points:
                if len(point) >= 4:
                    f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} {point[3]:.6f}\n")
                elif len(point) >= 3:
                    f.write(f"{point[0]:.6f} {point[1]:.6f} {point[2]:.6f} 0.0\n")
                else:
                    self.get_logger().warn(f"点云数据格式异常: {len(point)}个字段")
    
    def save_json_file(self, filepath: str, msg: PointCloud2):
        """保存为JSON格式"""
        # 先检查点云数据的字段
        try:
            points = list(pc2.read_points(msg, field_names=("x", "y", "z", "intensity"), skip_nans=True))
        except:
            # 如果标准字段名失败，尝试不指定字段名
            try:
                points = list(pc2.read_points(msg, skip_nans=True))
            except:
                self.get_logger().error("无法读取点云数据")
                return
        
        data = {
            'header': {
                'stamp': {
                    'sec': msg.header.stamp.sec,
                    'nanosec': msg.header.stamp.nanosec
                },
                'frame_id': msg.header.frame_id
            },
            'height': msg.height,
            'width': msg.width,
            'is_dense': msg.is_dense,
            'points': [
                {
                    'x': float(point[0]) if len(point) > 0 else 0.0,
                    'y': float(point[1]) if len(point) > 1 else 0.0,
                    'z': float(point[2]) if len(point) > 2 else 0.0,
                    'intensity': float(point[3]) if len(point) > 3 else 0.0
                }
                for point in points
            ]
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)
    


def main(args=None):
    rclpy.init(args=args)
    
    node = PAVO2DataSaver()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info(f'节点被用户中断，共保存了{node.frame_count}帧数据')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
