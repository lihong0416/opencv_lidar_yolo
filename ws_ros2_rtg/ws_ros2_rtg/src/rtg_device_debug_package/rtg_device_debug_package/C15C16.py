#!/usr/bin/env python3
"""
简单的相机抓取/保存节点

功能：
- 使用算法服务配置ID=21初始化（复用DeviceSubNodeBase初始化流程）
- 将相机回调拿到的图像保存到 debug_img_save/<camera_id>/ 目录
- 文件名直接使用 FrameStruct.timestamp（格式化后）作为名字
- 使用log记录回调延迟：当前时间戳 - 帧时间戳
"""

import os
from datetime import datetime

import cv2

from rtg_common_package.base.camera_base import FrameStruct
from rtg_common_package.base.sub_node_base import DeviceSubNodeBase
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_msgs.msg import Imu, LaserScan, PointCloud, PointCloud2

import rclpy


class CameraGrabSaver(DeviceSubNodeBase):
    """简单的相机抓取/保存节点"""

    def __init__(self, config_id: int = 21):
        # 通过DAO获取配置
        alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()
        algorithm_service_config = alg_dao.get_by_id(config_id)

        if algorithm_service_config is None:
            raise ValueError(f"未找到配置ID为 {config_id} 的算法服务配置")

        enabled_device_list = [
            device for device in algorithm_service_config.device_list if device.enabled
        ]

        super().__init__(algorithm_service_config.name, enabled_device_list)

        self.config = algorithm_service_config

        # 保存根目录：debug_img_save/<camera_id>/
        self.save_root_dir = "/home/dnt/ws_ros2_rtg/debug_img_save"
        os.makedirs(self.save_root_dir, exist_ok=True)

        self.get_logger().info("Camera Grab Saver initialized")
        self.get_logger().info(f"  - Save root directory: {self.save_root_dir}")
        self.get_logger().info(f"  - Config ID: {config_id}")

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        """相机设备回调（由DeviceSubNodeBase定时抓帧触发）"""
        try:
            if frame is None or frame.frame is None:
                return

            now = datetime.now()
            latency_ms = (now - frame.timestamp).total_seconds() * 1000.0

            # debug_img_save/<camera_id>/
            camera_dir = os.path.join(self.save_root_dir, str(camera_id))
            os.makedirs(camera_dir, exist_ok=True)

            # 文件名使用帧时间戳（毫秒精度）
            ts_ms = int(frame.timestamp.timestamp() * 1000)
            filename = f"{ts_ms}.jpg"
            filepath = os.path.join(camera_dir, filename)

            cv2.imwrite(filepath, frame.frame)

            self.get_logger().info(
                f"[camera_id={camera_id}] callback_latency={latency_ms:.2f}ms, saved={filepath}"
            )
        except Exception as e:
            self.get_logger().error(f"[camera_id={camera_id}] 保存相机图片失败: {e}")

    def _lidar_callback(self, msg: PointCloud2, lidar_id: int):
        """激光雷达回调（必须实现）"""
        pass

    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        """IMU回调（必须实现）"""
        pass

    def _rtk_callback(self, msg: RtkMsg):
        """RTK回调（必须实现）"""
        pass

    def _plc_callback(self, msg: PlcMsg):
        """PLC回调（必须实现）"""
        pass

    def _laser_callback(self, msg: PointCloud | LaserScan, id: int):
        """激光回调"""
        pass


def main():
    """主函数"""
    rclpy.init()
    node = CameraGrabSaver(config_id=21)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Camera Grab Saver节点被用户中断")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

