import time
import traceback
from algorithms_package.algl_utils.config_util import get_algl_config
from algorithms_package.configs.algl_config_base import AlglGantryCollisionDetectConfig
from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_device_interfaces.msg._rtk_msg import RtkMsg
from algorithms_package.algorithms.yolov5.predictor.det_predictor import YOLOv5Detector
from algorithms_package.configs import config_det_gantry_collision
import rclpy
from sensor_msgs.msg import PointCloud2
from sensor_device_interfaces.msg import CameraMsg
from rtg_algorithm_interfaces.msg import SafetyDetectMsg, SafetyResObj
from rclpy.publisher import Publisher
from sensor_msgs.msg import Imu
from rtg_common_package.lidar_utils import pc2_to_pcd
import open3d as o3d
from std_msgs.msg import Header
from sensor_device_interfaces.msg._imu_msg import ImuMsg
from rtg_common_package.base.sub_node_base import AlgorithmServiceNodeBase
from rtg_dao_package.entity_manager import AlgorithmServiceConfigDao
from rtg_common_package.exception_utils import create_exception_reporter
from rtg_common_package.data_objects.enums.except_enum import ExceptionCodeEnum
import numpy as np
from collections import deque
from typing import Optional
from loguru import logger
from loguru._logger import Logger as _Logger
from rtg_common_package.base.camera_base import FrameStruct
from rclpy.qos import qos_profile_sensor_data
import os
from .collision_det_info import obj_info
from algorithms_package.algl_utils.ImageProcess import ImageProcess
import copy

ALGL_CONFIG: AlglGantryCollisionDetectConfig = get_algl_config()

import cv2

class GantryCollisionDetectNode(AlgorithmServiceNodeBase):
    def __init__(self, area_code: int):
        self.area_code = area_code  # 保存area_code供后续使用
        map_area_service = {1:15, 2:16, 3:17, 4:18}
        self.alg_dao: AlgorithmServiceConfigDao = AlgorithmServiceConfigDao()        
        AlgorithmServiceNodeBase.__init__(self, self.alg_dao.get_by_id(map_area_service[area_code]))
        self.DEBUG = ALGL_CONFIG.DEBUG
        self.save_dir = ALGL_CONFIG.LOG_SAVE_DIR
        
        # 图像保存配置
        self.save_root = '/data/rtg_pic'  # 图像保存根目录
        self.logger:_Logger = logger # type: ignore
        self.logger.add(
                sink=ALGL_CONFIG.LOG_SINK,
                format=ALGL_CONFIG.LOG_FORMAT,
                rotation="00:00", 
                retention=ALGL_CONFIG.LOG_RETENTION,
                level=ALGL_CONFIG.LOG_LEVEL,
                enqueue=True,  # 启用队列，避免多进程写入冲突
                serialize=False,  # 不序列化，保持可读性
                backtrace=True,  # 启用错误回溯
                diagnose=True,   # 启用诊断信息
            )
        # 临时屏蔽初始化日志
        # self.logger.info(f"GantryCollisionDetectNode device (name, id) list: {[(self.config.device_list[i].name, self.config.device_list[i].id ) for i in range(len(self.config.device_list))]}")

        qos_profile_sensor_data.depth=1
        self.gantry_col_det_publisher: Publisher = self.create_publisher(
            msg_type=SafetyDetectMsg,
            topic="/algl/GantryColDetMsg",
            qos_profile=qos_profile_sensor_data
        )

        # 初始化异常上报器
        self.exception_reporter = create_exception_reporter(
            node=self,
            topic="/algl/RtgExceptionMsg",
            qos_profile=qos_profile_sensor_data,
            heartbeat_check_interval=1.0,  # 1秒检查一次
            heartbeat_timeout_threshold=5.0  # 5秒超时
        )

        # 初始化
        self.gantry_col_detector = YOLOv5Detector.from_config(config_det_gantry_collision)
        self.k = ALGL_CONFIG.DIS_K
        self.device_2_area = ALGL_CONFIG.DEVICE_2_AREA

        self.image_process = ImageProcess()

        self.match_obj_info = {}
        for item in self.device_2_area.keys():
            self.match_obj_info.update({item: obj_info(area_code = self.device_2_area[item])})
            # 初始化时不发送消息，避免重复日志
            time.sleep(0.1)
        # 临时屏蔽初始化日志
        # self.logger.info(f" match keys {self.match_obj_info.keys()}")
        # self.logger.info(f" device_2_area keys types: {[type(k) for k in self.device_2_area.keys()]}")
        # self.logger.info(f" device_2_area: {self.device_2_area}")
        
        # 初始化融合结果对象 - 按区域代码组织
        self.fused_obj_info = {}
        for area_code in set(self.device_2_area.values()):
            self.fused_obj_info[area_code] = obj_info(area_code=area_code)
            # 临时屏蔽初始化日志
            # self.logger.info(f"初始化融合结果对象，区域代码: {area_code}")
            # 初始化时发送融合结果，清空防撞信息
            self._send_fused_det_msg(area_code)
            time.sleep(0.1)
        
        
        # 存图逻辑核心变量
        self.device_image_cache = {}  # 按设备存储最后检测到物体的图像
        self.device_pcd_cache = {}  # 按设备存储最后检测到物体的点云
        
        # 雷达zone状态管理 - 新的时间戳机制
        self.device_zone1_last_time = {}  # 记录每个设备zone1的最后时间戳
        self.device_zone2_last_time = {}  # 记录每个设备zone2的最后时间戳
        self.device_has_object_last_time = {}  # 记录每个设备has_object的最后时间戳（粘滞机制）
        self.radar_last_detection_time = {}  # 记录每个雷达设备最后检测到物体的时间
        
        # 复位消息连续发送控制
        self.reset_message_count = {}  # 记录每个区域复位消息的连续发送计数
        
        # 点云转换性能监控阈值
        self.pcd_conversion_slow_threshold = 0.3  # 300ms阈值
        
        self.detect_area = ALGL_CONFIG.DETECT_AREA

        # point cloud
        self.window_size = 4
        self.pcd_queue_dict = {
            10: deque(maxlen=self.window_size),
            11: deque(maxlen=self.window_size),
            36: deque(maxlen=self.window_size),
            37: deque(maxlen=self.window_size),
        }

        self.TRANSFORM_MATRICES = ALGL_CONFIG.TRANSFORM_MATRICES
        
        # 注册设备到心跳检测系统
        self._register_devices_to_heartbeat()
        
        self.logger.info(f"大车防撞检测节点初始化完成，区域代码: {self.area_code}")
    
    def _register_devices_to_heartbeat(self):
        """注册设备到心跳检测系统"""
        # 首先打印设备列表信息用于调试
        self.logger.info(f"设备列表长度: {len(self.config.device_list)}")
        for i, device in enumerate(self.config.device_list):
            self.logger.info(f"设备{i}: type={device.type}, id={device.id}, name={device.name}")
        
        # 注册相机设备 - 从config.device_list中获取实际设备信息
        for device in self.config.device_list:
            # 检查设备类型，支持字符串和枚举类型
            is_camera = (device.type == "camera" or 
                        str(device.type) == "DeviceTypeEnum.CAMERA" or
                        "CAMERA" in str(device.type))
            
            if is_camera:
                camera_key = f'camera_{device.id}'
                self.exception_reporter.register_device(
                    device_id=camera_key,
                    exception_code=ExceptionCodeEnum.E201,  # 定位/安全传感器断联
                    device_name=device.name,  # 使用config中的实际设备名称
                )
                # 临时屏蔽设备注册日志
                # self.logger.info(f"已注册相机设备: {camera_key} ({device.name})")
        
        # 注册激光雷达设备
        for device in self.config.device_list:
            # 检查设备类型，支持字符串和枚举类型
            is_lidar = (device.type == "lidar" or 
                       str(device.type) == "DeviceTypeEnum.LIDAR" or
                       "LIDAR" in str(device.type))
            
            if is_lidar:
                lidar_key = f'lidar_{device.id}'
                self.exception_reporter.register_device(
                    device_id=lidar_key,
                    exception_code=ExceptionCodeEnum.E202,  # 激光雷达状态异常
                    device_name=device.name,  # 使用config中的实际设备名称
                )
                # 临时屏蔽设备注册日志
                # self.logger.info(f"已注册激光雷达设备: {lidar_key} ({device.name})")
        
        # 如果没有从config中找到设备，使用硬编码的映射作为备用
        has_camera = any((device.type == "camera" or 
                         str(device.type) == "DeviceTypeEnum.CAMERA" or
                         "CAMERA" in str(device.type)) for device in self.config.device_list)
        
        has_lidar = any((device.type == "lidar" or 
                        str(device.type) == "DeviceTypeEnum.LIDAR" or
                        "LIDAR" in str(device.type)) for device in self.config.device_list)
        
        if not has_camera:
            self.logger.warning("config.device_list中没有找到相机设备，使用硬编码映射")
            # 根据area_code确定相机ID范围
            camera_config = {
                1: [10, 11],  # area 1 对应相机 10, 11
                2: [10, 11],  # area 2 对应相机 10, 11  
                3: [36, 37],  # area 3 对应相机 36, 37
                4: [36, 37]   # area 4 对应相机 36, 37
            }
            
            camera_ids = camera_config.get(self.area_code, [])
            for camera_id in camera_ids:
                camera_key = f'camera_{camera_id}'
                self.exception_reporter.register_device(
                    device_id=camera_key,
                    exception_code=ExceptionCodeEnum.E201,  # 定位/安全传感器断联
                    device_name=f"C{camera_id}",  # 使用硬编码的相机名称
                )
                # 临时屏蔽设备注册日志
                # self.logger.info(f"已注册相机设备(备用): {camera_key} (C{camera_id})")
        
        if not has_lidar:
            self.logger.warning("config.device_list中没有找到激光雷达设备，使用硬编码映射")
            # 根据area_code确定激光雷达ID范围
            lidar_config = {
                1: [10, 11],  # area 1 对应激光雷达 10, 11
                2: [10, 11],  # area 2 对应激光雷达 10, 11
                3: [36, 37],  # area 3 对应激光雷达 36, 37
                4: [36, 37]   # area 4 对应激光雷达 36, 37
            }
            
            lidar_ids = lidar_config.get(self.area_code, [])
            for lidar_id in lidar_ids:
                lidar_key = f'lidar_{lidar_id}'
                self.exception_reporter.register_device(
                    device_id=lidar_key,
                    exception_code=ExceptionCodeEnum.E202,  # 激光雷达状态异常
                    device_name=f"L{lidar_id}",  # 使用硬编码的激光雷达名称
                )
                # 临时屏蔽设备注册日志
                # self.logger.info(f"已注册激光雷达设备(备用): {lidar_key} (L{lidar_id})")
        
        # 临时屏蔽设备注册日志
        # self.logger.info("所有设备已注册到自动心跳检测系统")
    
    
    def _update_pcd_performance_from_timestamps(self, lidar_id, timestamps):
        """基于时间戳更新点云转换性能统计"""
        try:
            # 计算各阶段耗时
            add_duration = timestamps['after_add'] - timestamps['start']
            merge_duration = timestamps['after_merge'] - timestamps['after_add']
            transform_duration = timestamps['after_transform'] - timestamps['after_merge']
            roi_filter_duration = timestamps['after_roi_filter'] - timestamps['after_transform']
            outlier_filter_duration = timestamps['after_outlier_filter'] - timestamps['after_roi_filter']
            bbox_calc_duration = timestamps['after_bbox_calc'] - timestamps['after_outlier_filter']
            total_duration = timestamps['end'] - timestamps['start']

            # 验证时间一致性
            calculated_total = add_duration + merge_duration + transform_duration + roi_filter_duration + outlier_filter_duration + bbox_calc_duration

            # 检查是否超时并输出详细分解
            if total_duration >= self.pcd_conversion_slow_threshold:
                self.logger.warning(f"🚨 雷达{lidar_id}点云处理慢: {total_duration*1000:.1f}ms")
                self.logger.warning(f"   详细分解:")
                self.logger.warning(f"   - 添加队列: {add_duration*1000:.1f}ms")
                self.logger.warning(f"   - 合并点云: {merge_duration*1000:.1f}ms")
                self.logger.warning(f"   - 坐标变换: {transform_duration*1000:.1f}ms")
                self.logger.warning(f"   - ROI过滤: {roi_filter_duration*1000:.1f}ms")
                self.logger.warning(f"   - 离群点过滤: {outlier_filter_duration*1000:.1f}ms")
                self.logger.warning(f"   - 边界框计算: {bbox_calc_duration*1000:.1f}ms")
                self.logger.warning(f"   - 小计: {calculated_total*1000:.1f}ms (误差: {(total_duration-calculated_total)*1000:.1f}ms)")

                # 找出最慢的步骤
                steps = [
                    ("添加队列", add_duration),
                    ("合并点云", merge_duration),
                    ("坐标变换", transform_duration),
                    ("ROI过滤", roi_filter_duration), 
                    ("离群点过滤", outlier_filter_duration),
                    ("边界框计算", bbox_calc_duration)
                ]
                slowest_step = max(steps, key=lambda x: x[1])
                self.logger.warning(f"   - 最慢步骤: {slowest_step[0]} ({slowest_step[1]*1000:.1f}ms)")
        except Exception as e:
            self.logger.error(f"更新点云转换性能统计失败: {e}")
    
    def save_collision_detect_data(self, img, pcd, device_id, area_code, enter_timestamp, is_enter_data=False, zone_name=None):
        """
        保存检测到物体的图像和点云数据
        新的目录结构: /data/rtg_pic/DATE/algl_gantry_collision_detect_package/DEVICEID/ZONE/
        Args:
            img: 处理后的图像（相机数据，可能为None）
            pcd: 点云数据（雷达数据，可能为None）
            device_id: 设备ID
            area_code: 区域代码
            enter_timestamp: 进入事件的时间戳（进入图和离开图都使用这个时间戳）
            is_enter_data: 是否为进入数据（True=进入图，False=离开图）
            zone_name: 区域名称（zone1或zone2）
        Returns:
            saved_files: 保存的文件路径列表
            timestamp: 时间戳
        """
        try:
            from datetime import datetime
            
            # 获取当前日期作为目录名
            current_date = datetime.now().strftime('%Y-%m-%d')
            
            # 创建保存目录，按zone1和zone2分别保存
            save_dir = f"{self.save_root}/{current_date}/algl_gantry_collision_detect_package/{zone_name}/{device_id}"

            os.makedirs(save_dir, exist_ok=True)
            
            # 将时间戳转换为可读的时间格式（精确到秒）
            enter_datetime = datetime.fromtimestamp(enter_timestamp / 1000)
            time_str = enter_datetime.strftime('%Y%m%d_%H%M%S')
            
            saved_files = []
            data_type = "进入" if is_enter_data else "离开"
            
            # 保存图像（相机数据）
            if img is not None:
                if is_enter_data:
                    img_path = os.path.join(save_dir, f"{time_str}.jpg")
                else:
                    img_path = os.path.join(save_dir, f"{time_str}_leave.jpg")
                
                cv2.imwrite(img_path, img)
                relative_img_path = img_path.replace(self.save_root, "")
                saved_files.append(relative_img_path)
                # 临时屏蔽保存数据日志
                # self.logger.info(f"保存防撞检测{data_type}图像: {relative_img_path}")
            else:
                self.logger.debug(f"设备{device_id}没有图像数据，跳过图像保存")
            
            # 保存点云（雷达数据）
            if pcd is not None:
                if is_enter_data:
                    pcd_path = os.path.join(save_dir, f"{time_str}.pcd")
                else:
                    pcd_path = os.path.join(save_dir, f"{time_str}_leave.pcd")
                
                try:
                    o3d.io.write_point_cloud(pcd_path, pcd)
                except Exception as e:
                    self.logger.error(f"写入PCD文件失败: {pcd_path}, 错误: {e}")
                    return
                relative_pcd_path = pcd_path.replace(self.save_root, "")
                saved_files.append(relative_pcd_path)
                # 临时屏蔽保存数据日志
                # self.logger.info(f"保存防撞检测{data_type}点云: {relative_pcd_path}")
            else:
                self.logger.debug(f"设备{device_id}没有点云数据，跳过点云保存")
            
            return saved_files, enter_timestamp
            
        except Exception as e:
            self.logger.error(f"保存防撞检测数据失败: {e}")
            return [], enter_timestamp
    
    def _fuse_sensor_results(self, area_code):
        """融合逻辑：找到区域内最近距离的设备并发送消息"""
        # 获取该区域内所有设备的信息
        area_devices = [device_id for device_id, device_area in self.device_2_area.items() 
                       if device_area == area_code]
        
        if not area_devices:
            return
        
        # 找到最近距离的设备
        min_distance = 9999.0
        best_device = None
        
        for device_id in area_devices:
            device_info = self.match_obj_info[device_id]
            if device_info.has_object and device_info.object_distance < min_distance:
                min_distance = device_info.object_distance
                best_device = device_id
        
        # 更新融合结果
        fused_info = self.fused_obj_info[area_code]
        old_has_object = fused_info.has_object
        old_in_zone1 = fused_info.in_zone1
        old_in_zone2 = fused_info.in_zone2
        old_object_distance = fused_info.object_distance
        
        if best_device is not None:
            best_info = self.match_obj_info[best_device]
            # 复制最佳设备的信息到融合结果
            fused_info.has_object = best_info.has_object
            fused_info.has_person = best_info.has_person
            fused_info.object_distance = best_info.object_distance
            fused_info.object_type = best_info.object_type
            fused_info.position_x = best_info.position_x
            fused_info.position_y = best_info.position_y
            fused_info.confidence = best_info.confidence
            fused_info.in_zone1 = best_info.in_zone1
            fused_info.in_zone2 = best_info.in_zone2
            fused_info.device_code_lst = best_info.device_code_lst.copy()
            fused_info.device_id = best_device
        else:
            # 没有设备检测到物体，清空状态
            fused_info.has_object = False
            fused_info.has_person = False
            fused_info.object_distance = 9999.0
            fused_info.in_zone1 = False
            fused_info.in_zone2 = False
            fused_info.device_code_lst = []
        
        # 消息密度控制逻辑
        should_send = False
        
        # 1. 状态变化时立即发送消息
        if (old_in_zone1 != fused_info.in_zone1 or 
            old_in_zone2 != fused_info.in_zone2):
            should_send = True
        if (old_has_object != fused_info.has_object):
            self.reset_message_count[area_code] = 3    
        # 2. 距离变化超过0.01m时发送消息
        elif fused_info.has_object and abs(old_object_distance - fused_info.object_distance) >= 0.01:
            should_send = True
        
        # 3. 复位消息连续发送控制
        if area_code in self.reset_message_count and self.reset_message_count[area_code] > 0:
            should_send = True
            self.reset_message_count[area_code] -= 1
        
        if should_send:
            self._send_fused_det_msg(area_code)

    def _send_fused_det_msg(self, area_code):
        """发送融合后的检测结果"""
        fused_info = self.fused_obj_info[area_code]
        
        info_msg = SafetyResObj()
        info_msg.confidence = fused_info.confidence
        info_msg.in_zone1 = fused_info.in_zone1
        info_msg.in_zone2 = fused_info.in_zone2
        info_msg.object_type = fused_info.object_type
        info_msg.position_x = fused_info.position_x
        info_msg.position_y = fused_info.position_y
        
        msg = SafetyDetectMsg()
        msg.area_code = area_code
        msg.cam_code_list = fused_info.device_code_lst
        msg.has_object = fused_info.has_object
        msg.has_person = fused_info.has_person
        msg.object_distance = fused_info.object_distance
        msg.object_list = [info_msg]
        
        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = 'gantry_collision_detect_frame'
        msg.header = msg_header

        self.gantry_col_det_publisher.publish(msg)
        # 临时屏蔽融合消息日志
        # self.logger.info(f"area{msg.area_code} device {msg.cam_code_list} distance={msg.object_distance} has_object={msg.has_object} zone1={info_msg.in_zone1} zone2={info_msg.in_zone2}")
        


    def _send_det_msg(self, device_id):
        """发送单个设备的检测结果"""
        if self.DEBUG:
            self._save_debug_data(device_id)
        
        self.tik = time.time()
        # if self.area_code != -1:
        info_msg = SafetyResObj()
        info_msg.confidence = self.match_obj_info[device_id].confidence
        info_msg.in_zone1 = self.match_obj_info[device_id].in_zone1
        info_msg.in_zone2 = self.match_obj_info[device_id].in_zone2
        info_msg.object_type = self.match_obj_info[device_id].object_type
        info_msg.position_x = self.match_obj_info[device_id].position_x
        info_msg.position_y = self.match_obj_info[device_id].position_y
        
        msg = SafetyDetectMsg()
        msg.area_code = self.match_obj_info[device_id].area_code
        msg.cam_code_list = self.match_obj_info[device_id].device_code_lst
        msg.has_object = self.match_obj_info[device_id].has_object
        msg.has_person = self.match_obj_info[device_id].has_person

        msg.object_distance = self.match_obj_info[device_id].object_distance
        msg.object_list = [info_msg]
        msg_header = Header()
        msg_header.stamp = self.get_clock().now().to_msg()
        msg_header.frame_id = 'gantry_collision_detect_frame'
        msg.header = msg_header

        self.gantry_col_det_publisher.publish(msg)
        
        # 临时屏蔽检测消息日志
        # self.logger.info(f"area code {msg.area_code} device {msg.cam_code_list} find obj distace={msg.object_distance}")

        self.match_obj_info[device_id].refresh()

    def _save_debug_data(self, device_id):
        # TODO 数据收集模式，保留每次识别到的原图     
        save_dir = './debug_img_save/gantry_collsion'
        device_id = str(device_id)
        os.makedirs(save_dir, exist_ok=True)
        # TODO add save data mode
        if self.match_obj_info[device_id].img is not None:
            save_path = os.path.join(save_dir, 'cam_{}_org.jpg'.format(device_id))
            cv2.imwrite(save_path, self.match_obj_info[device_id].img) #type:ignore
        if self.match_obj_info[device_id].img_res is not None:
            save_path = os.path.join(save_dir, 'cam_{}_res.jpg'.format(device_id))
            cv2.imwrite(save_path, self.match_obj_info[device_id].img_res) #type:ignore
        
        if self.match_obj_info[device_id].pcd is not None:
            try:
                o3d.io.write_point_cloud(os.path.join(save_dir, f"lidar_{device_id}.pcd"), 
                                         self.match_obj_info[device_id].pcd)
            except Exception as e:
                self.logger.error(f"写入debug PCD文件失败: lidar_{device_id}.pcd, 错误: {e}")
        if self.match_obj_info[device_id].pcd_res is not None:
            try:
                o3d.io.write_point_cloud(os.path.join(save_dir, f"lidar_{device_id}_res.pcd"), 
                                         self.match_obj_info[device_id].pcd_res)
            except Exception as e:
                self.logger.error(f"写入debug PCD结果文件失败: lidar_{device_id}_res.pcd, 错误: {e}")


    def get_distance(self, y, camera_id):
        k = self.k[camera_id]
        return float(k[0]) * y**2 + float(k[1]) * y + float(k[2])

    
    def _camera_callback(self, msg: CameraMsg):
        ''' 已弃用 '''
        pass

    def _camera_device_callback(self, frame: FrameStruct | None, camera_id: int):
        try:
            # 更新自动心跳检测，同时进行数据质量检查
            camera_key = f'camera_{camera_id}'
            data_valid = self.exception_reporter.update_callback_heartbeat(camera_key, frame)
            
            # 如果数据无效，跳过处理等下一次callback
            if not data_valid:
                return

            if frame is None:
                return
            img = frame.frame 
            imgs, cam_ids = [img], [str(camera_id)  ]

            obj_lsts = self.gantry_col_detector.infer(imgs)
            for obj_lst, cam_id, img in zip(obj_lsts, cam_ids, imgs):
                self.match_obj_info[cam_id].area_code = self.device_2_area[cam_id]
                
                # 保存原始图像到match_obj_info
                self.match_obj_info[cam_id].img = img
                self.match_obj_info[cam_id].img_res = copy.deepcopy(img)
                self.match_obj_info[cam_id].device_id = str(cam_id)
                
                # 处理物体检测逻辑
                max_y = -1
                obj_in_area = False
                
                # 清理设备列表，避免无限增长
                self.match_obj_info[cam_id].device_code_lst = [cam_id]
                
                if len(obj_lst) > 0:
                    # 检测到物体，处理每个检测到的物体
                    for class_id, class_name, score, p1p2, oxywh in obj_lst:
                        x1, y1, x2, y2 = p1p2
                        xo, yo, w, h = oxywh
                        # 判断是否在范围内
                        is_obj = self.image_process.is_point_in_mask((xo, yo), np.array(self.detect_area[cam_id]).reshape(-1, 2))
                        if is_obj:
                            obj_in_area = True
                            
                            # 判断是否比当前记录的目标更近（y2更大）
                            if y2 > max_y:
                                max_y = y2
                                
                                # 更新匹配信息为最近的目标
                                self.match_obj_info[cam_id].has_object = True
                                self.match_obj_info[cam_id].object_type = ''
                                distance = self.get_distance(y2, cam_id)
                                self.match_obj_info[cam_id].position_y = distance
                                self.match_obj_info[cam_id].object_distance = distance
                                self.match_obj_info[cam_id].position_x = 0.5
                                self.match_obj_info[cam_id].confidence = score
                                
                                # 已知物体类别
                                if class_name == 'person':
                                    self.match_obj_info[cam_id].has_person = True
                                    self.match_obj_info[cam_id].object_type = class_name
                                elif class_name in ['rtg', 'truck', 'container']:
                                    self.match_obj_info[cam_id].object_type = class_name
                                else:
                                    self.match_obj_info[cam_id].object_type = 'other'
                                
                                if self.DEBUG:
                                    self.match_obj_info[cam_id].img_res = cv2.rectangle(self.match_obj_info[cam_id].img_res, (x1, y1), (x2, y2), 
                                        color=(255, 0, 0), thickness=3)
                
                # 直接在callback中处理zone状态和粘滞逻辑
                current_time = time.time()
                distance = self.match_obj_info[cam_id].object_distance
                
                # 处理zone1状态
                if distance <= 16 and obj_in_area:
                    # 在zone1内，刷新时间戳
                    if cam_id not in self.device_zone1_last_time:
                        # 首次进入zone1，保存进入数据
                        current_timestamp = int(current_time * 1000)
                        area_code = self.device_2_area[str(cam_id)]
                        self.save_collision_detect_data(
                            self.match_obj_info[cam_id].img_res, 
                            self.match_obj_info[cam_id].pcd_res, 
                            cam_id, area_code, current_timestamp, True, "zone1"
                        )
                        # 临时屏蔽进入区域日志
                        # self.logger.info(f"设备{cam_id}进入区域{area_code}的zone1，保存进入数据")
                        # 更新缓存
                        self.device_image_cache[cam_id] = self.match_obj_info[cam_id].img_res
                    self.device_zone1_last_time[cam_id] = current_time
                    self.match_obj_info[cam_id].in_zone1 = True
                else:
                    # 不在zone1内，检查是否超过1秒
                    if cam_id in self.device_zone1_last_time:
                        if current_time - self.device_zone1_last_time[cam_id] >= 3.0:
                            # 确认离开zone1，清除时间戳并保存离开数据
                            self.match_obj_info[cam_id].in_zone1 = False
                            area_code = self.device_2_area[str(cam_id)]
                            enter_timestamp = int(self.device_zone1_last_time[cam_id] * 1000)
                            self.save_collision_detect_data(
                                self.device_image_cache.get(cam_id), 
                                self.device_pcd_cache.get(cam_id), 
                                cam_id, area_code, enter_timestamp, False, "zone1"
                            )
                            # self.logger.info(f"设备{cam_id}离开区域{area_code}的zone1，保存离开数据")
                            del self.device_zone1_last_time[cam_id]
                    else:
                        self.match_obj_info[cam_id].in_zone1 = False
                
                # 处理zone2状态
                if distance <= 5.5 and obj_in_area:
                    # 在zone2内，刷新时间戳
                    if cam_id not in self.device_zone2_last_time:
                        # 首次进入zone2，保存进入数据
                        current_timestamp = int(current_time * 1000)
                        area_code = self.device_2_area[str(cam_id)]
                        self.save_collision_detect_data(
                            self.match_obj_info[cam_id].img_res, 
                            self.match_obj_info[cam_id].pcd_res, 
                            cam_id, area_code, current_timestamp, True, "zone2"
                        )
                        # self.logger.info(f"设备{cam_id}进入区域{area_code}的zone2，保存进入数据")
                        # 更新缓存
                        self.device_image_cache[cam_id] = self.match_obj_info[cam_id].img_res
                    self.device_zone2_last_time[cam_id] = current_time
                    self.match_obj_info[cam_id].in_zone2 = True
                else:
                    # 不在zone2内，检查是否超过1秒
                    if cam_id in self.device_zone2_last_time:
                        if current_time - self.device_zone2_last_time[cam_id] >= 3.0:
                            # 确认离开zone2，清除时间戳并保存离开数据
                            self.match_obj_info[cam_id].in_zone2 = False
                            area_code = self.device_2_area[str(cam_id)]
                            enter_timestamp = int(self.device_zone2_last_time[cam_id] * 1000)
                            self.save_collision_detect_data(
                                self.device_image_cache.get(cam_id), 
                                self.device_pcd_cache.get(cam_id), 
                                cam_id, area_code, enter_timestamp, False, "zone2"
                            )
                            # self.logger.info(f"设备{cam_id}离开区域{area_code}的zone2，保存离开数据")
                            del self.device_zone2_last_time[cam_id]
                    else:
                        self.match_obj_info[cam_id].in_zone2 = False
                
                
                # 处理has_object的粘滞机制（在zone处理之后）
                if obj_in_area:
                    # 有物体时，更新时间戳
                    self.device_has_object_last_time[cam_id] = current_time
                else:
                    # 没有物体时，检查粘滞时间
                    if cam_id in self.device_has_object_last_time:
                        if current_time - self.device_has_object_last_time[cam_id] >= 3.0:
                            # 超过1秒，重置状态
                            self.match_obj_info[cam_id].has_object = False
                            self.match_obj_info[cam_id].object_distance = 9999.0
                            self.match_obj_info[cam_id].has_person = False
                            self.match_obj_info[cam_id].object_type = ''
                            self.match_obj_info[cam_id].in_zone1 = False
                            self.match_obj_info[cam_id].in_zone2 = False
                            del self.device_has_object_last_time[cam_id]

                # 在区域内，更新识别结果
                if obj_in_area:
                    # self.logger.warning(f"camera {camera_id} det distance {distance} area {self.device_2_area[str(camera_id)]}")
                    if self.DEBUG:
                        # 绘制检测区域多边形
                        detect_points = np.array(self.detect_area[cam_id]).reshape(-1, 2).astype(np.int32)
                        cv2.polylines(self.match_obj_info[cam_id].img_res, [detect_points], True, (0, 255, 0), 2)
                        
                        # 在检测区域顶点添加小圆圈标记
                        for point in detect_points:
                            cv2.circle(self.match_obj_info[cam_id].img_res, tuple(point), 5, (0, 255, 0), -1)
                        self._save_debug_data(str(cam_id))
                
                # 无论是否在区域内，都触发融合逻辑
                area_code = self.device_2_area[str(cam_id)]
                self._fuse_sensor_results(area_code)
        
        except Exception as e:
            self.logger.error(f"Failed to process camera{camera_id} message: {e}, excep: {traceback.print_exc()}")
    
    def _imu_callback(self, msg: ImuMsg | Imu, id: int):
        raise NotImplementedError
    
    def _lidar_callback(self, msg: PointCloud2, id: int):
        callback_start_time = time.time()
        try:

            
            lidar_key = f'lidar_{id}'
            
            # 1. 心跳检测阶段
            heartbeat_start = time.time()
            self.exception_reporter.update_callback_heartbeat(lidar_key, msg)
            heartbeat_duration = time.time() - heartbeat_start
           
            
            # 2. 点云转换阶段
            pcd = pc2_to_pcd(msg)
            
            if pcd is not None:

                # 3. 连续处理阶段
                continuous_process_start = time.time()
                nearest_distance: float = self._lidar_continuous_process(pcd, id)
                continuous_process_duration = time.time() - continuous_process_start
                
                
                # TODO 排除近处异常识别结果 ？！！！
                if nearest_distance < 1.5:
                    nearest_distance = 16.1
                
                device_id = str(id)
                current_time = time.time()
                
                # 更新最后检测时间
                self.radar_last_detection_time[device_id] = current_time
                
                self.match_obj_info[device_id].object_distance = nearest_distance

                # 临时屏蔽其他日志，只保留性能监控
                # if nearest_distance<30:
                #     self.logger.warning(f"lidar {id} det distance {nearest_distance} area {self.device_2_area[str(id)]}")
                
                # 4. 距离处理阶段
                distance_processing_start = time.time()
                
                if nearest_distance < 16:
                    # 清理设备列表，避免无限增长
                    self.match_obj_info[device_id].device_code_lst = [str(id)]
                    self.match_obj_info[device_id].area_code = self.device_2_area[str(id)]
                    self.match_obj_info[device_id].has_object = True
                    self.match_obj_info[device_id].object_type = 'other'
                    self.match_obj_info[device_id].position_y = nearest_distance
                    self.match_obj_info[device_id].confidence = 0.8
                    self.match_obj_info[device_id].device_id = device_id
                    
                    # 更新has_object时间戳（粘滞机制）
                    self.device_has_object_last_time[device_id] = current_time
                    
                    
                    # 5. 区域处理阶段
                    zone_processing_start = time.time()
                    
                    # 处理zone1状态
                    if nearest_distance <= 16:
                        # 在zone1内，刷新时间戳
                        if device_id not in self.device_zone1_last_time:
                            # 首次进入zone1，保存进入数据
                            current_timestamp = int(current_time * 1000)
                            area_code = self.device_2_area[str(id)]
                            self.save_collision_detect_data(
                                self.match_obj_info[device_id].img_res, 
                                self.match_obj_info[device_id].pcd_res, 
                                device_id, area_code, current_timestamp, True, "zone1"
                            )
                            # self.logger.info(f"设备{device_id}进入区域{area_code}的zone1，保存进入数据")
                            self.device_pcd_cache[device_id] = self.match_obj_info[device_id].pcd_res
                        self.device_zone1_last_time[device_id] = current_time
                        self.match_obj_info[device_id].in_zone1 = True
                    else:
                        # 不在zone1内，检查是否超过1秒
                        if device_id in self.device_zone1_last_time:
                            if current_time - self.device_zone1_last_time[device_id] >= 3.0:
                                # 确认离开zone1，清除时间戳并保存离开数据
                                self.match_obj_info[device_id].in_zone1 = False
                                area_code = self.device_2_area[str(id)]
                                enter_timestamp = int(self.device_zone1_last_time[device_id] * 1000)
                                self.save_collision_detect_data(
                                    self.device_image_cache.get(device_id), 
                                    self.device_pcd_cache.get(device_id), 
                                    device_id, area_code, enter_timestamp, False, "zone1"
                                )
                                # self.logger.info(f"设备{device_id}离开区域{area_code}的zone1，保存离开数据")
                                del self.device_zone1_last_time[device_id]
                        else:
                            self.match_obj_info[device_id].in_zone1 = False
                    
                    # 处理zone2状态
                    if nearest_distance <= 5.5:
                        # 在zone2内，刷新时间戳
                        if device_id not in self.device_zone2_last_time:
                            # 首次进入zone2，保存进入数据
                            current_timestamp = int(current_time * 1000)
                            area_code = self.device_2_area[str(id)]
                            self.save_collision_detect_data(
                                self.match_obj_info[device_id].img_res, 
                                self.match_obj_info[device_id].pcd_res, 
                                device_id, area_code, current_timestamp, True, "zone2"
                            )
                            # self.logger.info(f"设备{device_id}进入区域{area_code}的zone2，保存进入数据")
                            self.device_pcd_cache[device_id] = self.match_obj_info[device_id].pcd_res
                        self.device_zone2_last_time[device_id] = current_time
                        self.match_obj_info[device_id].in_zone2 = True
                    else:
                        # 不在zone2内，检查是否超过1秒
                        if device_id in self.device_zone2_last_time:
                            if current_time - self.device_zone2_last_time[device_id] >= 3.0:
                                # 确认离开zone2，清除时间戳并保存离开数据
                                self.match_obj_info[device_id].in_zone2 = False
                                area_code = self.device_2_area[str(id)]
                                enter_timestamp = int(self.device_zone2_last_time[device_id] * 1000)
                                self.save_collision_detect_data(
                                    self.device_image_cache.get(device_id), 
                                    self.device_pcd_cache.get(device_id), 
                                    device_id, area_code, enter_timestamp, False, "zone2"
                                )
                                # self.logger.info(f"设备{device_id}离开区域{area_code}的zone2，保存离开数据")
                                del self.device_zone2_last_time[device_id]
                        else:
                            self.match_obj_info[device_id].in_zone2 = False
                    
                    # 检测到物体时保存debug数据
                    if self.DEBUG:
                        self._save_debug_data(device_id)
                    
                    # 区域处理结束，记录时间
                    zone_processing_duration = time.time() - zone_processing_start
                   
                                 
                    # 6. 融合逻辑阶段
                    fusion_start = time.time()
                    area_code = self.device_2_area[str(id)] 
                    self._fuse_sensor_results(area_code)
                    fusion_duration = time.time() - fusion_start
                   

                elif 16 < nearest_distance < 30: # 识别到但不在区域内
                    # self.logger.warning(f'Lidar callback id: {id}, nearest_distance: {nearest_distance}')
                    # 清理设备列表，避免无限增长
                    self.match_obj_info[device_id].device_code_lst = [str(id)]
                    self.match_obj_info[device_id].area_code = self.device_2_area[str(id)]
                    self.match_obj_info[device_id].has_object = True
                    # self.match_obj_info[device_id].object_distance = nearest_distance
                    self.match_obj_info[device_id].object_type = 'other'
                    self.match_obj_info[device_id].position_y = nearest_distance
                    self.match_obj_info[device_id].confidence = 0.8
                    self.match_obj_info[device_id].device_id = device_id
                    self.match_obj_info[device_id].in_zone1 = False
                    self.match_obj_info[device_id].in_zone2 = False
                    
                    # 距离处理结束，记录时间
                    distance_processing_duration = time.time() - distance_processing_start
                    
                    # 融合逻辑阶段
                    fusion_start = time.time()
                    area_code = self.device_2_area[str(id)]
                    self._fuse_sensor_results(area_code)
                    fusion_duration = time.time() - fusion_start
                    
                else: # 未能识别到物体, 更新一次识别结果
                    # 处理has_object的粘滞机制
                    if device_id in self.device_has_object_last_time:
                        if current_time - self.device_has_object_last_time[device_id] >= 3.0:
                            # 超过1秒，重置状态
                            self.match_obj_info[device_id].has_object = False
                            self.match_obj_info[device_id].object_distance = 9999.0
                            self.match_obj_info[device_id].has_person = False
                            self.match_obj_info[device_id].object_type = ''
                            self.match_obj_info[device_id].in_zone1 = False
                            self.match_obj_info[device_id].in_zone2 = False
                            del self.device_has_object_last_time[device_id]
                    
                    # 距离处理结束，记录时间
                    distance_processing_duration = time.time() - distance_processing_start

                    
                    # 融合逻辑阶段
                    fusion_start = time.time()
                    area_code = self.device_2_area[str(id)]
                    self._fuse_sensor_results(area_code)
                    fusion_duration = time.time() - fusion_start
                
                # if self.DEBUG:
                #     self._save_debug_data(device_id)    
                # self.match_obj_info[device_id].refresh()
            else:
                # 激光雷达数据无效，由exception_reporter自动处理连续无效数据检测
                pass
            

        except Exception as e:
            self.logger.error(f"Failed to Process Lidar{id} : {traceback.format_exc()}")
    
    def _lidar_continuous_process(self, pcd: o3d.geometry.PointCloud, id: int) -> float:
        # 记录各个阶段的时间戳
        timestamps = {}
        timestamps['start'] = time.time()
        
        # 添加点云到队列
        self._add_point_cloud(pcd, id)
        timestamps['after_add'] = time.time()
        
        if len(self.pcd_queue_dict[id]) < self.window_size:
            return 9999.0
        
        # 合并点云
        merged_pcd = self._get_merged_cloud(id)
        timestamps['after_merge'] = time.time()
        
        # 处理点云
        result = self._lidar_process(merged_pcd, id, timestamps)
        
        # 记录结束时间
        timestamps['end'] = time.time()
        
        # 计算各阶段耗时并更新统计
        self._update_pcd_performance_from_timestamps(id, timestamps)
        
        return result

    def _add_point_cloud(self, pcd: o3d.geometry.PointCloud, id: int) -> None:
        """add point cloud to the stack"""
        self.pcd_queue_dict[id].append(pcd)

    def _get_merged_cloud(self, id: int) -> Optional[o3d.geometry.PointCloud]:
        """combine point clouds in the stack"""
        if not self.pcd_queue_dict[id]:
            return None

        all_points = np.vstack(
            [np.asarray(pcd.points) for pcd in self.pcd_queue_dict[id]]
        )
        merged = o3d.geometry.PointCloud()
        merged.points = o3d.utility.Vector3dVector(all_points)
        return merged

    def _lidar_process(self, pcd: o3d.geometry.PointCloud, id: int, timestamps: dict) -> float:
        # Step 1: Read and transform the point cloud
        trans_matrix, y1, y2 = self.TRANSFORM_MATRICES[id]
        pcd.transform(trans_matrix)
        timestamps['after_transform'] = time.time()

        # Step 2: Filter the point cloud in ROI
        pcd_rotated_array = np.asarray(pcd.points)
        pcd_rotated_array = pcd_rotated_array[pcd_rotated_array[:, 0] < ALGL_CONFIG.LIDAR_X_MAX]
        pcd_rotated_array = pcd_rotated_array[pcd_rotated_array[:, 0] > ALGL_CONFIG.LIDAR_X_MIN]
        pcd_rotated_array = pcd_rotated_array[pcd_rotated_array[:, 1] < y2]
        pcd_rotated_array = pcd_rotated_array[pcd_rotated_array[:, 1] > y1]
        pcd_rotated_array = pcd_rotated_array[pcd_rotated_array[:, 2] > ALGL_CONFIG.LIDAR_Z_MIN]
        pcd_rotated_array = pcd_rotated_array[(pcd_rotated_array[:, 0] >= ALGL_CONFIG.LIDAR_X_THRESHOLD) | (pcd_rotated_array[:, 2] <= ALGL_CONFIG.LIDAR_Z_THRESHOLD)]
        timestamps['after_roi_filter'] = time.time()
        
        pcd_rotated = o3d.geometry.PointCloud()
        pcd_rotated.points = o3d.utility.Vector3dVector(pcd_rotated_array)

        # Step 3: Filter the point cloud using radius outlier removal
        pcd_filtered_left_array = pcd_rotated_array[pcd_rotated_array[:, 0] < ALGL_CONFIG.LIDAR_SPLIT_X]
        pcd_filtered_right_array = pcd_rotated_array[pcd_rotated_array[:, 0] > ALGL_CONFIG.LIDAR_SPLIT_X]
        filtered_pcd_left = self._create_filtered_pcd(pcd_filtered_left_array, ALGL_CONFIG.LIDAR_LEFT_NB_POINTS, ALGL_CONFIG.LIDAR_LEFT_RADIUS)
        filtered_pcd_right = self._create_filtered_pcd(pcd_filtered_right_array, ALGL_CONFIG.LIDAR_RIGHT_NB_POINTS, ALGL_CONFIG.LIDAR_RIGHT_RADIUS)
        filtered_pcd = filtered_pcd_left + filtered_pcd_right
        timestamps['after_outlier_filter'] = time.time()

        # Step 4: Calculate bounding box
        if len(filtered_pcd.points) <= 5:
            x_min = 9999.0
        else:
            x_min = filtered_pcd.get_axis_aligned_bounding_box().get_min_bound()[0]
        timestamps['after_bbox_calc'] = time.time()
        
        if self.DEBUG == True:
            self.match_obj_info[str(id)].pcd = pcd 
            # TODO pcd res -> img
            self.match_obj_info[str(id)].pcd_res = filtered_pcd
                    
        return x_min
    def _create_filtered_pcd(
        self, points: np.ndarray, nb_points: int, radius: float
    ) -> o3d.geometry.PointCloud:
        pcd_filtered = o3d.geometry.PointCloud()
        pcd_filtered.points = o3d.utility.Vector3dVector(points)

        if len(points) > 0:
            _, ind = pcd_filtered.remove_radius_outlier(
                nb_points=nb_points, radius=radius
            )
            return pcd_filtered.select_by_index(ind)

        return pcd_filtered

    def _plc_callback(self, msg: PlcMsg):
        raise NotImplementedError

    def _sync_callback(self, *msgs):
        pass
    
    def _rtk_callback(self, msg: RtkMsg):
        raise NotImplementedError
    
    def _laser_callback(self, msg):
        raise NotImplementedError
    
    def _timer_callback(self):
       pass
    
    def destroy_node(self):
        """节点销毁时清理资源"""
        # 清理异常上报器
        if hasattr(self, 'exception_reporter'):
            self.exception_reporter.destroy()
        
        super().destroy_node()
        

def run_single_node(args=None, area_code=1):
    from rclpy.executors import MultiThreadedExecutor, ExternalShutdownException
    from rclpy import node
    import os 
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    rclpy.init(args=args)
    logger = node.get_logger("gantry_collision_detect_node")
    # executor = MultiThreadedExecutor(num_threads=64)
    # for area_code in [1, 2, 3, 4]:
    #     gantry_collision_detect_node = GantryCollisionDetectNode(area_code=area_code)
    #     executor.add_node(gantry_collision_detect_node)

    gantry_collision_detect_node = GantryCollisionDetectNode(area_code)
    # executor.add_node(gantry_collision_detect_node)
    try:
        from rtg_common_package.ros_custom_loop import run_ros_custom_loop
        run_ros_custom_loop(gantry_collision_detect_node, freq=0.04, spin_interval=0)
        # executor.spin()
        # rclpy.spin(gantry_collision_detect_node)
    except KeyboardInterrupt:
        logger.warning("Caught KeyboardInterrupt, shutting down gantry_collision_detect_node...")
        # 异常上报由exception_utils.py自动处理，无需手动上报
    except ExternalShutdownException:
        logger.warning("外部请求节点关闭，gantry_collision_detect_node 正常退出")
        # 异常上报由exception_utils.py自动处理，无需手动上报
    except Exception as e:
        logger.error(f"gantry_collision_detect_node启动失败: {e} \n StackTrace: {traceback.format_exc()}")
        # 启动失败异常由exception_utils.py自动处理，无需手动上报
    finally:
        # 确保节点销毁时上报异常
        try:
            gantry_collision_detect_node.destroy_node()
        except Exception as e:
            logger.error(f"销毁节点时发生异常: {e}")
        
        if rclpy.ok():
            rclpy.shutdown()

import multiprocessing
import signal
import sys
import time
from loguru import logger

def run_all(args=None):
    """启动所有大车防撞节点子进程，包含异常处理和监控"""
    multiprocessing.set_start_method("spawn", force=True)  # 确保使用 spawn 方法启动子进程
    
    # 配置日志
    logger.add(
        sink="./node_logs/gantry_collision_main/gantry_collision_main.log",
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level:<8} | {name}:{function}:{line} - {message}",
        rotation="1 minute",  # 临时设置为每分钟轮转，用于测试日志功能
        retention="30 days",
        level="INFO",
    )
    
    processes: list[multiprocessing.Process] = []
    process_info = {}  # 存储进程信息，包括area_code和启动时间
    
    def signal_handler(signum, frame):
        """信号处理器，用于优雅关闭所有子进程"""
        logger.warning(f"收到信号 {signum}，正在关闭所有大车防撞子进程...")
        
        # 终止所有子进程
        for p in processes:
            if p.is_alive():
                logger.info(f"终止子进程 {p.pid} (area_code: {process_info.get(p.pid, {}).get('area_code', 'unknown')})")
                p.terminate()
        
        # 等待所有进程结束
        for p in processes:
            try:
                p.join(timeout=5)  # 等待5秒
                if p.is_alive():
                    logger.warning(f"强制杀死子进程 {p.pid}")
                    p.kill()
                    p.join()
            except Exception as e:
                logger.error(f"关闭子进程时发生异常: {e}")
        
        logger.info("所有大车防撞子进程已关闭")
        sys.exit(0)
    
    # 注册信号处理器
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    try:
        # 启动所有子进程
        for item in [4, 3, 2, 1]:
            p = multiprocessing.Process(target=run_single_node, args=(args, item))
            p.start()
            processes.append(p)
            process_info[p.pid] = {
                'area_code': item,
                'start_time': time.time(),
                'restart_count': 0
            }
            logger.info(f"启动大车防撞子进程: PID={p.pid}, area_code={item}")
            time.sleep(0.5)  # 避免同时启动造成资源竞争
        
        logger.info(f"已启动 {len(processes)} 个大车防撞子进程")
        
        # 监控子进程状态
        while True:
            time.sleep(5)  # 每5秒检查一次
            
            for i, p in enumerate(processes):
                if not p.is_alive():
                    # 进程已退出，检查退出码
                    exit_code = p.exitcode
                    area_code = process_info.get(p.pid, {}).get('area_code', 'unknown')
                    restart_count = process_info.get(p.pid, {}).get('restart_count', 0)
                    
                    if exit_code == 0:
                        logger.info(f"子进程正常退出: area_code={area_code}, PID={p.pid}")
                    else:
                        logger.error(f"子进程异常退出: area_code={area_code}, PID={p.pid}, exit_code={exit_code}")
                        
                        # 限制重启次数，避免无限重启
                        if restart_count < 3:
                            logger.warning(f"重启子进程: area_code={area_code}, 重启次数={restart_count + 1}")
                            
                            # 创建新进程
                            new_p = multiprocessing.Process(target=run_single_node, args=(args, area_code))
                            new_p.start()
                            
                            # 更新进程列表和信息
                            processes[i] = new_p
                            process_info[new_p.pid] = {
                                'area_code': area_code,
                                'start_time': time.time(),
                                'restart_count': restart_count + 1
                            }
                            
                            logger.info(f"子进程重启成功: area_code={area_code}, 新PID={new_p.pid}")
                        else:
                            logger.error(f"子进程重启次数超限，停止重启: area_code={area_code}")
            
            # 检查是否所有进程都已退出
            alive_processes = [p for p in processes if p.is_alive()]
            if not alive_processes:
                logger.warning("所有子进程都已退出")
                break
                
    except KeyboardInterrupt:
        logger.warning("收到键盘中断信号")
    except Exception as e:
        logger.error(f"主进程异常: {e}")
        import traceback
        logger.error(f"异常详情: {traceback.format_exc()}")
    finally:
        # 清理所有进程
        logger.info("开始清理所有子进程...")
        for p in processes:
            if p.is_alive():
                try:
                    p.terminate()
                    p.join(timeout=3)
                    if p.is_alive():
                        p.kill()
                        p.join()
                except Exception as e:
                    logger.error(f"清理进程时发生异常: {e}")
        
        logger.info("大车防撞节点已完全停止运行")
                