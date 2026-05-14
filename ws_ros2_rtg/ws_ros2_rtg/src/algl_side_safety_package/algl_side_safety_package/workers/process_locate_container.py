from ast import Not
import time
import math
import copy
import numpy as np
import traceback
from typing import Union, Dict

from queue import Empty, Full
from multiprocessing import Queue, Process

from algorithms_package.configs.algl_config_base import AlglSideSafetyConfig
from algorithms_package.algl_utils.config_util import get_algl_config
from loguru import logger
from loguru._logger import Logger as _Logger

from sensor_device_interfaces.msg._plc_msg import PlcMsg
from sensor_msgs.msg import PointCloud2
from open3d import open3d as o3d

import algl_side_safety_package.services.truck_topcenter_service as ttcs
import algl_side_safety_package.services.side_container_service as lscs
import algl_side_safety_package.process_utils.pointcloud_accumulator as pcac
    
from py_common_package.system.freq_controller import FreqController
from rtg_common_package.data_objects.enums.rtg_enum import SpreaderSizeEnum


config = get_algl_config("_pointcloud")
lidarChannel = config.TRANSFORM_CONFIG
trolleyYParams = config.TROLLEY_CONFIG

POSITION_DELTA = trolleyYParams["position_delta"] # 坐标系偏移分量
TROLLEY_POSITION_RANGE = trolleyYParams["position_range"] # 分量差值比例范围
TROLLEY_POSITION_OFFSET = trolleyYParams["position_offset"] # 小车位置偏移

x_limit_range = [0.1, 4.455] # X轴检测范围
container_width = 2.438  # 集装箱宽度
plane_threshold = 0.03 # 平面厚度限制

detect_20ft_container_range = [-9.05, -3.60] # 40ft 检测区域
detect_40ft_container_range = [-14, -0.5] # 20ft 检测区域
LiDAR_coordinates_y = [0, -3.5152101, -9.50237303, -13.051514558]


class PointcloudLocateContainerProcess(Process):
    def __init__(self, input_queue:Queue, output_queue:Queue):
        super().__init__(daemon=True)
        self.input_queue = input_queue
        self.output_queue = output_queue
        self.start_pc = pcac.PointCloudAccumulator(window_size=10)
        self.end_pc = pcac.PointCloudAccumulator(window_size=10)
        self.debugId = 0
        
        # 导板估计器
        self.estimator = lscs.SideContainer({
            # 法向估计
            "normal_radius": 0.1,
            "normal_max_nn": 25,
            # 法向角度阈值
            "theta_deg": 12,
            # X 方向筛选
            # "x_max": 4.45,
            # 连通分支
            "connect_radius": 0.07,
            "min_yz_area": 0.2,
            # 底部高度
            "bottom_height": 0.03,
            "max_yz_proportion": 10.0
        })
        # self.ALGL_CONFIG: AlglSideSafetyConfig = get_algl_config()
        self.req_id = 0
        self.target_pos = None
        self.container_center = None
        
    def run(self):
        self.logger: _Logger = logger.bind(module='PointcloudLocateContainerProcess') # type: ignore
        log_format = "{time:HH:mm:ss.SSS} | {level:<6} | {function}:{line} - {message}"
        self.logger.add(
                sink=f"./node_logs/PointcloudLocateContainerProcess/PointcloudLocateContainerProcess.log",
                format=log_format,
                rotation="1 day",
                retention="30 days",
                level="INFO",
                filter=lambda record: record["extra"].get("module")=="PointcloudLocateContainerProcess"
            )
        
        self.logger.info("init process")

        fc = FreqController(0.1)
        
        while True:
                  
            try:
                
                if self.input_queue.qsize() == 0:
                    fc.update()
                    continue     

                (data, req_id, tag, spreader_size_type, hoist_height, hoist_velocity, trolley_pos, trolley_velocity) = self.input_queue.get()
                
                # res_list = self.fya_daoban_detector.infer([img])[0]
                is_complete = self._detect_frame_loop(data, req_id, spreader_size_type, hoist_height, hoist_velocity, trolley_pos, trolley_velocity)
                
                target_pos = self.target_pos
                
                if is_complete and target_pos is not None:
                    self.output_queue.put({
                        "req_id": req_id,
                        "is_complete": is_complete,
                        "target_pos": target_pos,
                    })

            except Empty:
                self.logger.error(traceback.format_exc())
            except Full:
                
                target_pos = self.target_pos
                
                if is_complete and target_pos is not None:
                    self.output_queue.get(timeout=0.05)
                    self.output_queue.put({
                        "req_id": req_id,
                        "is_complete": is_complete,
                        "target_pos": target_pos,
                    })
            except:
                self.logger.error(traceback.format_exc())
                continue
            finally:
                continue
            
    def _reset(self):
        self.start_pc.clear()
        self.end_pc.clear()
        self.target_pos = None
        self.container_center = None
        
    def _detect_frame_loop(self, data: Dict[str, np.ndarray], req_id: int, spreader_size_type: SpreaderSizeEnum, hoist_height: float, hoist_velocity: float, trolley_pos: float, trolley_velocity: float):
        """集卡检测逻辑（使用Worker检测结果）"""
        
        try:
            self.logger.info(f"side container process h_pos: {hoist_height} t_pos: {trolley_pos} hv: {hoist_velocity} tv: {trolley_velocity}")
            
            if self.req_id != req_id:
                self._reset()
                self.req_id = req_id
            

            if self.container_center is not None and self.target_pos is not None:
                return 1

            match spreader_size_type:
                case SpreaderSizeEnum.SIZE_40:
                    keys = ["6", "9"]

                case SpreaderSizeEnum.SIZE_20:
                    keys = ["7", "8"]

                case _:
                    keys = ["7", "8"]
                     
            
            cloudpoints = {}
            for key in keys:
                if key in data and key in lidarChannel:
                    channel = lidarChannel[key]
                    points: np.ndarray  = data[key]
                    
                    # 过滤远处点云
                    mask1 = points[:, 0] <= 10
                    raw_pcd = o3d.geometry.PointCloud()
                    raw_pcd.points = o3d.utility.Vector3dVector(points[mask1])
                    raw_pcd.transform(channel.transform)

                    # 第二次过滤
                    points_transformed = np.asarray(raw_pcd.points)
                    x_coords = points_transformed[:, 0]
                    mask2 = (points_transformed[:, 2] > -1.2) & (x_coords > x_limit_range[0]) & (x_coords < x_limit_range[1])
            
                    pcd_final = raw_pcd.select_by_index(np.where(mask2)[0])
                    if len(pcd_final.points) > 10: 
                        pcd_final, _ = pcd_final.remove_radius_outlier(nb_points=5, radius=0.1)
                        cloudpoints[key] = pcd_final
            

            
            start_pcd = cloudpoints.get(keys[0])
            if start_pcd is not None:
                self.start_pc.add_frame(start_pcd)
                
            end_pcd = cloudpoints.get(keys[1])
            if end_pcd is not None:
                self.end_pc.add_frame(end_pcd)
            
            
            if self.start_pc.isReady() and self.end_pc.isReady():
                self.debugId = self.debugId + 1
                
                pcd1 = self.start_pc.get_accumulated()
                pcd2 = self.end_pc.get_accumulated()
                
                if pcd1 is not None and pcd2 is not None:
                    
                
                    start = time.perf_counter()
                    
                    try:
                        dist_1, xyz1, final_pts = self.estimator.estimate(pcd1)
                        dist_2, xyz2, final_pts = self.estimator.estimate(pcd2)
                        
                        if xyz1 is not None and xyz2 is not None:

                            dx = xyz2[0] - xyz1[0]
                            dy = xyz2[1] - xyz1[1]

                            theta = np.arctan2(dy, dx)
                            # 左转90°
                            v = np.array([-dy, dx], dtype=float)

                            # 单位化
                            norm = np.linalg.norm(v)
                            if norm < 1e-8:
                                theta = 0
                                unit_v = np.array([0.0, 0.0])  # 或者 raise error
                            else:
                                unit_v = v / norm
                            theta_deg = np.degrees(theta)
                            
                            end = time.perf_counter()
                            cost_ms = (end - start) * 1000
                            
                            self.logger.warning(f"计算完成")
                            center_position = (xyz1 + xyz2) * 0.5
                        
                            self.logger.info(f"箱面中心距雷达坐标: {center_position}, 耗时: {cost_ms:.3f}")
                            
                            container_center = [center_position[0], -6.509] + 1.219 * unit_v
                            
                            
                            target_pos = (container_center[0] - TROLLEY_POSITION_OFFSET) * (TROLLEY_POSITION_RANGE[1] - TROLLEY_POSITION_RANGE[0]) / POSITION_DELTA[0] + TROLLEY_POSITION_RANGE[1]
                            self.logger.info(f"集装箱中心 {container_center}, {theta_deg}  -> 目标小车中心 {target_pos:.3f}")
                            self.target_pos = target_pos
                            self.container_center = container_center

                            return 1
                    except:
                        self.logger.error(traceback.format_exc())
                        return 0
                    finally:
                        pass             
                   
                return 0

        except Exception as e:
            self.logger.error(f"集装箱中心检测错误: {traceback.format_exc()}")